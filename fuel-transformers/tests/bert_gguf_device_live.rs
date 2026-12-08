// SPDX-License-Identifier: MIT OR Apache-2.0
//! `BertGguf`'s graph realized on Vulkan and on CUDA against the same reference
//! vectors as the CPU test `bert_gguf_parity.rs` (ROADMAP row 173).
//!
//! `BertGguf::embed` realizes on the CPU only, so this builds the same graph
//! with `BertModel::forward_batch`, realizes it on the device and applies the
//! file's pooling here. Controls: MatMul launches on the device and none on the
//! CPU arm; the wrong pooling falls below the threshold.
//!
//! Needs `ollama pull all-minilm` (or `FUEL_MINILM_GGUF`); without the file it is
//! a declared `Hub` skip. A missing device is a FAILURE. Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-transformers
//! --features vulkan --test bert_gguf_device_live -- --nocapture`
//! (CUDA: `--features cuda`, built through `scripts/cuda-build.ps1`).
#![cfg(any(feature = "vulkan", feature = "cuda"))]

use std::path::PathBuf;

use fuel_dispatch::compiled::op_profile;
use fuel_test_support::hardware::{Hardware, Missing, skip};
use fuel_transformers::models::lazy_bert::{BertGguf, Pooling};

const MIN_COS: f64 = 0.9999;
const MINILM_BLOB: &str = "sha256-797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662";

fn minilm() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FUEL_MINILM_GGUF") {
        return Some(PathBuf::from(p));
    }
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    let found = home.map(|h| {
        PathBuf::from(h)
            .join(".ollama/models/blobs")
            .join(MINILM_BLOB)
    });
    if let Some(found) = found.filter(|b| b.exists()) {
        return Some(found);
    }
    skip(
        Hardware::Hub,
        Missing::device("all-MiniLM GGUF absent: set FUEL_MINILM_GGUF or `ollama pull all-minilm`"),
    );
    None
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

/// Realize the padded batch on `dev` and compare; `backend` is the name the
/// launch profile gives that device's rows.
fn assert_parity_on(path: PathBuf, dev: &fuel_tensor::Device, backend: &str) {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/all_minilm_f16_ollama.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    let ids: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
    let seq = rows.iter().map(|r| r.len()).max().unwrap();

    let model = BertGguf::from_gguf(path).expect("load GGUF");
    assert_eq!(model.pooling, Pooling::Mean, "pooling comes from the file");
    let h = model.model.config.hidden_size;

    let fwd = model.model.forward_batch(&rows).expect("forward");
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
    assert!(
        matmuls(backend) > 0,
        "no MatMul ran on {backend}: {launches:?}"
    );
    assert_eq!(matmuls("Cpu"), 0, "MatMul fell to the CPU: {launches:?}");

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
    assert_parity_on(path, &dev, "Vulkan");
}

#[cfg(feature = "cuda")]
#[test]
fn all_minilm_f16_gguf_on_cuda_matches_reference_embeddings() {
    let Some(path) = minilm() else { return };
    fuel_test_support::require_gpu_run_lock();
    let dev = fuel_tensor::cuda_backend::CudaDevice::new(0).expect("cuda device 0");
    assert_parity_on(path, &dev.into(), "Cuda");
}
