// SPDX-License-Identifier: MIT OR Apache-2.0
//! `BertGguf`'s and `NomicBertGguf`'s graphs realized on Vulkan and on CUDA against the same reference
//! vectors as the CPU tests `bert_gguf_parity.rs` and `nomic_gguf_parity.rs`
//! (ROADMAP row 173).
//!
//! Each test realizes the model's `forward_batch` graph on the device and pools
//! here, then checks `embed_batch_on` on the same device. Controls: MatMul launches on the device and none on the
//! CPU arm; the wrong pooling falls below the threshold.
//!
//! Needs `ollama pull all-minilm` and `ollama pull nomic-embed-text` (or
//! `FUEL_MINILM_GGUF`, `FUEL_NOMIC_GGUF`); without a file its test is a declared
//! `Hub` skip. A missing device is a FAILURE. Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-transformers
//! --features vulkan --test bert_gguf_device_live -- --nocapture`
//! (CUDA: `--features cuda`, built through `scripts/cuda-build.ps1`).
#![cfg(any(feature = "vulkan", feature = "cuda"))]

use std::path::PathBuf;

use fuel_dispatch::compiled::op_profile;
use fuel_test_support::hardware::{Hardware, Missing, skip};
use fuel_transformers::models::lazy_bert::{BertGguf, Pooling};
use fuel_transformers::models::lazy_nomic_bert::NomicBertGguf;

const MIN_COS: f64 = 0.9999;
const MINILM_BLOB: &str = "sha256-797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662";
const NOMIC_BLOB: &str = "sha256-f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb";

/// A GGUF from `env`, else from Ollama's blob store, else a declared `Hub` skip.
fn gguf(env: &str, blob: &str, absent: &'static str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env) {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    let found = home.map(|h| PathBuf::from(h).join(".ollama/models/blobs").join(blob));
    if let Some(found) = found.filter(|b| b.exists()) {
        return Some(found);
    }
    skip(Hardware::Hub, Missing::device(absent));
    None
}

fn minilm() -> Option<PathBuf> {
    gguf(
        "FUEL_MINILM_GGUF",
        MINILM_BLOB,
        "all-MiniLM GGUF absent: set FUEL_MINILM_GGUF or `ollama pull all-minilm`",
    )
}

fn nomic() -> Option<PathBuf> {
    gguf(
        "FUEL_NOMIC_GGUF",
        NOMIC_BLOB,
        "nomic GGUF absent: set FUEL_NOMIC_GGUF or `ollama pull nomic-embed-text`",
    )
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| -> f64 {
        x.iter()
            .zip(y)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

/// Mean of the `[len, h]` states, or the first row. `cos` ignores the scale.
fn pool(pooling: Pooling, states: &[f32], h: usize) -> Vec<f32> {
    match pooling {
        Pooling::Cls => states[..h].to_vec(),
        Pooling::Mean => (0..h)
            .map(|i| states.iter().skip(i).step_by(h).sum::<f32>())
            .collect(),
        other => panic!("pooling {other:?} not used by this test"),
    }
}

type EmbedOn = dyn Fn(&[&[u32]], &fuel_tensor::Device) -> fuel_ir::Result<Vec<Vec<f32>>>;

#[derive(Clone, Copy)]
enum Model {
    Minilm,
    Nomic,
}

/// Realize the padded batch on `dev` and compare; `backend` is the name the
/// launch profile gives that device's rows. Every launch row is printed.
fn assert_parity_on(which: Model, path: PathBuf, dev: &fuel_tensor::Device, backend: &str) {
    let fixture = match which {
        Model::Minilm => include_str!("fixtures/all_minilm_f16_ollama.json"),
        Model::Nomic => include_str!("fixtures/nomic_v15_f16_ollama.json"),
    };
    let fixture: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    let ids: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
    let seq = rows.iter().map(|r| r.len()).max().unwrap();

    let (embed, fwd, pooling, h): (Box<EmbedOn>, _, _, _) = match which {
        Model::Minilm => {
            let model = BertGguf::from_gguf(path).expect("load GGUF");
            let fwd = model.model.forward_batch(&rows).expect("forward");
            let (pooling, h) = (model.pooling, model.model.config.hidden_size);
            (
                Box::new(move |rows, dev| {
                    let one = model.embed_on(rows[0], dev)?;
                    let all = model.embed_batch_on(rows, dev)?;
                    assert!(cos(&one, &all[0]) >= MIN_COS, "embed_on differs");
                    Ok(all)
                }),
                fwd,
                pooling,
                h,
            )
        }
        Model::Nomic => {
            let model = NomicBertGguf::from_gguf(path).expect("load GGUF");
            let fwd = model.model.forward_batch(&rows).expect("forward");
            let (pooling, h) = (model.pooling, model.model.config.n_embd);
            (
                Box::new(move |rows, dev| {
                    let one = model.embed_on(rows[0], dev)?;
                    let all = model.embed_batch_on(rows, dev)?;
                    assert!(cos(&one, &all[0]) >= MIN_COS, "embed_on differs");
                    Ok(all)
                }),
                fwd,
                pooling,
                h,
            )
        }
    };
    assert_eq!(pooling, Pooling::Mean, "pooling comes from the file");

    let g = fwd.graph_tensor();
    let graph = g.graph().clone();
    op_profile::set_enabled(true);
    let _ = op_profile::take();
    let out = fuel_tensor::pipelined_bridge::realize_one_as::<f32>(&graph, g.id(), dev);
    let launches = op_profile::take();
    op_profile::set_enabled(false);
    let hidden = out.expect("realize on the device");
    assert_eq!(hidden.len(), rows.len() * seq * h);

    let matmuls = |on: &str| -> u64 {
        launches
            .iter()
            .filter(|r| r.1.contains(on) && r.0.contains("MatMul"))
            .map(|r| r.2)
            .sum()
    };
    println!(
        "MatMul launches: {backend}={} cpu={}",
        matmuls(backend),
        matmuls("Cpu")
    );
    for (op, on, n, _) in &launches {
        println!("launch {op} {on} {n}");
    }
    assert!(
        matmuls(backend) > 0,
        "no MatMul ran on {backend}: {launches:?}"
    );
    // GAP(GAP-424): norms stay on the device.
    let norms_on_cpu = launches
        .iter()
        .any(|r| r.1.contains("Cpu") && r.0.contains("LayerNorm"));
    assert!(!norms_on_cpu, "LayerNorm ran on the CPU: {launches:?}");
    // MatMul must not run on the CPU either.
    assert_eq!(
        matmuls("Cpu"),
        0,
        "MatMul launches on the CPU: {launches:?}"
    );

    // Uploads and the download are the only launches the CPU may run
    // (the padding mask's Equal included).
    let cpu_ops: Vec<_> = launches
        .iter()
        .filter(|r| r.1.contains("Cpu") && r.0 != "Copy")
        .collect();
    assert!(cpu_ops.is_empty(), "ran on the CPU: {cpu_ops:?}");

    // `embed_batch_on` runs the same graph on `dev` and applies the file's
    // pooling and normalisation itself.
    op_profile::set_enabled(true);
    let _ = op_profile::take();
    let got = embed(&rows, dev);
    let launches = op_profile::take();
    op_profile::set_enabled(false);
    let got = got.expect("embed on the device");
    assert!(
        launches
            .iter()
            .any(|r| r.1.contains(backend) && r.0.contains("MatMul")),
        "embed_batch_on ran no MatMul on {backend}: {launches:?}"
    );
    assert_eq!(got.len(), cases.len());
    for (case, v) in cases.iter().zip(&got) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let c = cos(v, &want);
        assert!(c >= MIN_COS, "{}: embed_batch_on cos {c}", case["text"]);
    }

    for ((case, row), states) in cases.iter().zip(&rows).zip(hidden.chunks_exact(seq * h)) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let states = &states[..row.len() * h];
        let c = cos(&pool(Pooling::Mean, states, h), &want);
        let wrong = cos(&pool(Pooling::Cls, states, h), &want);
        println!("{} cos={c:.7} cls={wrong:.7}", case["text"]);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
        assert!(wrong < MIN_COS, "CLS pooling passes: {wrong}");
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn all_minilm_f16_gguf_on_vulkan_matches_reference_embeddings() {
    let Some(path) = minilm() else { return };
    fuel_test_support::require_gpu_run_lock();
    let dev = fuel_tensor::vulkan_backend::new_device_from_env()
        .expect("a Vulkan device (a missing adapter is a failure, GAP-157)");
    assert_parity_on(Model::Minilm, path, &dev, "Vulkan");
}

#[cfg(feature = "cuda")]
#[test]
fn all_minilm_f16_gguf_on_cuda_matches_reference_embeddings() {
    let Some(path) = minilm() else { return };
    fuel_test_support::require_gpu_run_lock();
    let dev = fuel_tensor::cuda_backend::CudaDevice::new(0).expect("cuda device 0");
    assert_parity_on(Model::Minilm, path, &dev.into(), "Cuda");
}

#[cfg(feature = "vulkan")]
#[test]
fn nomic_v15_f16_gguf_on_vulkan_matches_reference_embeddings() {
    let Some(path) = nomic() else { return };
    fuel_test_support::require_gpu_run_lock();
    let dev = fuel_tensor::vulkan_backend::new_device_from_env()
        .expect("a Vulkan device (a missing adapter is a failure, GAP-157)");
    assert_parity_on(Model::Nomic, path, &dev, "Vulkan");
}

#[cfg(feature = "cuda")]
#[test]
fn nomic_v15_f16_gguf_on_cuda_matches_reference_embeddings() {
    let Some(path) = nomic() else { return };
    fuel_test_support::require_gpu_run_lock();
    let dev = fuel_tensor::cuda_backend::CudaDevice::new(0).expect("cuda device 0");
    assert_parity_on(Model::Nomic, path, &dev.into(), "Cuda");
}
