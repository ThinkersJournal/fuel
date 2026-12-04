// SPDX-License-Identifier: MIT OR Apache-2.0
//! `NomicBertGguf::embed` against reference vectors from another engine on the
//! SAME GGUF file (ROADMAP row 173, slice 3).
//!
//! Needs the real nomic-embed-text-v1.5 f16 GGUF (274 MB):
//! `FUEL_NOMIC_GGUF=<path>`, or the file already in the Hugging Face cache.
//! Without it the test is a declared `Hub` skip.

use std::path::PathBuf;

use fuel_tensor::lazy::WeightStorage;
use fuel_transformers::models::embedding_model::{EmbeddingModel, Pooling};
use fuel_transformers::models::lazy_nomic_bert::NomicBertGguf;

const REPO: &str = "nomic-ai/nomic-embed-text-v1.5-GGUF";
const FILE: &str = "nomic-embed-text-v1.5.f16.gguf";
const MIN_COS: f64 = 0.9999;

fn gguf_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FUEL_NOMIC_GGUF") {
        return Some(PathBuf::from(p));
    }
    if !fuel_test_support::hub::require_cached(
        fuel_test_support::hub::RepoKind::Model,
        REPO,
        &[FILE],
    ) {
        return None;
    }
    let api = fuel_hub::api::sync::Api::new().expect("hf-hub api");
    Some(api.model(REPO.to_string()).get(FILE).expect("cached GGUF"))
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

#[test]
fn nomic_v15_f16_gguf_matches_reference_embeddings() {
    let Some(path) = gguf_path() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/nomic_v15_f16_ollama.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);

    let mut model = NomicBertGguf::from_gguf(path).expect("load GGUF");
    assert_eq!(
        model.pooling(),
        Pooling::Mean,
        "pooling comes from the file"
    );

    // All cases in ONE padded batch meet the same threshold.
    let rows: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
    let batched = model.embed_batch(&rows).unwrap();
    assert_eq!(batched.len(), cases.len());
    for (case, got) in cases.iter().zip(&batched) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let c = cos(got, &want);
        println!("batched {}: cos {c}", case["text"]);
        assert!(c >= MIN_COS, "batched {}: cos {c}", case["text"]);
    }

    for case in cases {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let got = model.embed(&ids).unwrap();
        let c = cos(&got, &want);
        println!("{}: cos {c}", case["text"]);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
        let norm: f64 = got.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((norm - 1.0).abs() < 1e-5, "not L2-normalised: {norm}");

        // Retained sabotages: each must fall below the threshold.
        model.pooling = Pooling::Cls;
        let first = cos(&model.embed(&ids).unwrap(), &want);
        model.pooling = Pooling::Mean;
        let shifted = cos(&model.embed(&ids[1..]).unwrap(), &want);
        model.model.config.rotary_emb_interleaved = true;
        let rope = cos(&model.embed(&ids).unwrap(), &want);
        model.model.config.rotary_emb_interleaved = false;
        println!("  sabotage: cls {first} shifted {shifted} interleaved {rope}");
        assert!(first < MIN_COS, "CLS pooling passes: {first}");
        assert!(shifted < MIN_COS, "dropped first token passes: {shifted}");
        assert!(rope < MIN_COS, "interleaved RoPE passes: {rope}");
    }
}

/// The file's F16 linear weights held as F16 give the same embeddings.
#[test]
fn nomic_v15_f16_weights_kept_as_f16_match_reference_embeddings() {
    let Some(path) = gguf_path() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/nomic_v15_f16_ollama.json")).unwrap();
    let mut model = NomicBertGguf::from_gguf_keep_f16(path).expect("load GGUF");
    for layer in &model.model.weights.layers {
        for w in [
            &layer.wqkv,
            &layer.out_proj,
            &layer.fc11,
            &layer.fc12,
            &layer.fc2,
        ] {
            assert!(
                matches!(w, WeightStorage::F16(_)),
                "a linear weight widened"
            );
        }
    }
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let c = cos(&model.embed(&ids).unwrap(), &want);
        println!("f16 {}: cos {c}", case["text"]);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
    }

    // Retained sabotage: the F16 matrices are what the forward pass reads.
    for layer in &mut model.model.weights.layers {
        let WeightStorage::F16(w) = &mut layer.fc2 else {
            panic!("f16 weights")
        };
        *w = vec![Default::default(); w.len()].into();
    }
    let ids: Vec<u32> = serde_json::from_value(cases[0]["ids"].clone()).unwrap();
    let want: Vec<f32> = serde_json::from_value(cases[0]["embedding"].clone()).unwrap();
    let c = cos(&model.embed(&ids).unwrap(), &want);
    assert!(c < MIN_COS, "zeroed F16 weights pass: {c}");
}
