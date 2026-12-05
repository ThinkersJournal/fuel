// SPDX-License-Identifier: MIT OR Apache-2.0
//! `BertGguf::embed` against reference vectors from another engine on the SAME
//! GGUF file (ROADMAP row 173, slice 1).
//!
//! Needs the real bge-small-en-v1.5 f16 GGUF (67 MB): `FUEL_BERT_GGUF=<path>`,
//! or the file already in the Hugging Face cache. Without it the test is a
//! declared `Hub` skip.
//!
//! Threshold (measured over 32 sentences, CPU f32, 2026-12-02): agreement with
//! the reference is cos >= 0.999999 on every sentence and the reference repeats
//! itself exactly; the nearest sabotages are dropping the first token (cos max
//! 0.9949) and mean pooling in place of CLS (cos max 0.9667). 0.9999 sits
//! between. Last-token pooling is NOT a usable sabotage for this model: its
//! [CLS] and [SEP] outputs coincide.

use std::path::PathBuf;

use fuel_tensor::lazy::WeightStorage;
use fuel_transformers::models::lazy_bert::{BertGguf, Pooling};

const REPO: &str = "CompendiumLabs/bge-small-en-v1.5-gguf";
const FILE: &str = "bge-small-en-v1.5-f16.gguf";
const MIN_COS: f64 = 0.9999;

fn gguf_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FUEL_BERT_GGUF") {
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
fn bge_small_f16_gguf_matches_reference_embeddings() {
    let Some(path) = gguf_path() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bge_small_f16_ollama.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);

    let mut model = BertGguf::from_gguf(path).expect("load GGUF");
    assert_eq!(model.pooling, Pooling::Cls, "pooling comes from the file");

    for case in cases {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let got = model.embed(&ids).unwrap();
        let c = cos(&got, &want);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
        let norm: f64 = got.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((norm - 1.0).abs() < 1e-5, "not L2-normalised: {norm}");

        // Retained sabotages: each must fall below the threshold.
        model.pooling = Pooling::Mean;
        let mean = cos(&model.embed(&ids).unwrap(), &want);
        model.pooling = Pooling::Cls;
        assert!(mean < MIN_COS, "mean pooling passes: {mean}");
        let shifted = cos(&model.embed(&ids[1..]).unwrap(), &want);
        assert!(shifted < MIN_COS, "dropped first token passes: {shifted}");
    }
}

#[test]
fn bge_small_f16_gguf_padded_batch_matches_reference_embeddings() {
    let Some(path) = gguf_path() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bge_small_f16_ollama.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    let ids: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
    let longest = rows.iter().map(|r| r.len()).max().unwrap();
    assert!(
        rows.iter().any(|r| r.len() < longest),
        "no padding exercised"
    );

    let model = BertGguf::from_gguf(path).expect("load GGUF");
    let got = model.embed_batch(&rows).unwrap();
    assert_eq!(got.len(), cases.len());
    for (case, got) in cases.iter().zip(&got) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let c = cos(got, &want);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
    }
}

/// The file's F16 linear weights held as F16 give the same embeddings.
#[test]
fn bge_small_f16_weights_kept_as_f16_match_reference_embeddings() {
    let Some(path) = gguf_path() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bge_small_f16_ollama.json")).unwrap();
    let mut model = BertGguf::from_gguf_keep_f16(path).expect("load GGUF");
    for layer in &model.model.weights.layers {
        for w in [
            &layer.attn_q_w,
            &layer.attn_k_w,
            &layer.attn_v_w,
            &layer.attn_out_w,
            &layer.ffn_in_w,
            &layer.ffn_out_w,
        ] {
            assert!(
                matches!(w, WeightStorage::F16(_)),
                "a linear weight widened"
            );
        }
    }
    let cases = fixture["cases"].as_array().unwrap();
    for case in cases {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let c = cos(&model.embed(&ids).unwrap(), &want);
        assert!(c >= MIN_COS, "{}: cos {c}", case["text"]);
    }

    // Retained sabotage: the F16 matrices are what the forward pass reads.
    for layer in &mut model.model.weights.layers {
        let WeightStorage::F16(w) = &mut layer.ffn_out_w else {
            panic!("f16 weights")
        };
        *w = vec![Default::default(); w.len()].into();
    }
    let ids: Vec<u32> = serde_json::from_value(cases[0]["ids"].clone()).unwrap();
    let want: Vec<f32> = serde_json::from_value(cases[0]["embedding"].clone()).unwrap();
    let c = cos(&model.embed(&ids).unwrap(), &want);
    assert!(c < MIN_COS, "zeroed F16 weights pass: {c}");
}
