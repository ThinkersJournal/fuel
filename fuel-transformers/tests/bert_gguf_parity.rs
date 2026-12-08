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
//!
//! all-MiniLM-L6-v2 F16 (`FUEL_MINILM_GGUF=<path>` or `ollama pull all-minilm`,
//! 6 cases, CPU, 2026-12-08): lowest agreement 0.999999; highest sabotage
//! 0.9764 (first token dropped), CLS for mean at most 0.649.
//!
//! mxbai-embed-large-v1 F16 (`FUEL_MXBAI_GGUF=<path>` or `ollama pull
//! mxbai-embed-large`, 6 cases, CPU, 2026-12-08): lowest agreement 0.999999;
//! highest sabotage 0.9901 (first token dropped), mean for CLS at most 0.9735.
//! bge-large-en-v1.5 F16 (`FUEL_BGE_LARGE_GGUF=<path>` or `ollama pull
//! bge-large`, same cases): lowest agreement 0.999999; highest sabotage
//! 0.9892 (first token dropped), mean for CLS at most 0.9789.
//! snowflake-arctic-embed-l F16 (`FUEL_ARCTIC_GGUF=<path>` or `ollama pull
//! snowflake-arctic-embed`, same cases): lowest agreement 0.999999; highest
//! sabotage 0.9883 (first token dropped), mean for CLS at most 0.9966.
//! bge-m3 F16 (`FUEL_BGE_M3_GGUF=<path>` or `ollama pull bge-m3`, same
//! sentences, its own ids): lowest agreement 0.999999; highest sabotage
//! 0.9892 (first token dropped), mean for CLS at most 0.8825.
//! The large tests are slow unoptimized: about 19 minutes for two here.

use std::path::PathBuf;

use fuel_tensor::lazy::WeightStorage;
use fuel_test_support::hardware::{Hardware, Missing, skip};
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

/// all-MiniLM-L6-v2 F16 as Ollama ships it (`ollama pull all-minilm`).
const MINILM_BLOB: &str = "sha256-797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662";

/// A GGUF from `env`, else from Ollama's blob store, else a declared `Hub` skip.
fn ollama_gguf(env: &str, blob: &str, absent: &'static str) -> Option<PathBuf> {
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

/// A second `bert` file, with MEAN pooling declared by the file and 6 blocks.
#[test]
fn all_minilm_f16_gguf_mean_pooling_matches_reference_embeddings() {
    let Some(path) = ollama_gguf(
        "FUEL_MINILM_GGUF",
        MINILM_BLOB,
        "all-MiniLM GGUF absent: set FUEL_MINILM_GGUF or `ollama pull all-minilm`",
    ) else {
        return;
    };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/all_minilm_f16_ollama.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    let ids: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();

    let mut model = BertGguf::from_gguf(path).expect("load GGUF");
    assert_eq!(model.pooling, Pooling::Mean, "pooling comes from the file");
    let batch = model.embed_batch(&rows).unwrap();

    for ((case, ids), batched) in cases.iter().zip(&ids).zip(&batch) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let single = cos(&model.embed(ids).unwrap(), &want);
        let padded = cos(batched, &want);

        // Retained sabotages: each must fall below the threshold.
        model.pooling = Pooling::Cls;
        let first = cos(&model.embed(ids).unwrap(), &want);
        model.pooling = Pooling::Mean;
        let shifted = cos(&model.embed(&ids[1..]).unwrap(), &want);

        println!(
            "{} single={single:.7} padded={padded:.7} cls={first:.7} shifted={shifted:.7}",
            case["text"]
        );
        assert!(single >= MIN_COS, "{}: cos {single}", case["text"]);
        assert!(padded >= MIN_COS, "{}: padded cos {padded}", case["text"]);
        assert!(first < MIN_COS, "CLS pooling passes: {first}");
        assert!(shifted < MIN_COS, "dropped first token passes: {shifted}");
    }
}

/// mxbai-embed-large-v1 F16 as Ollama ships it (`ollama pull mxbai-embed-large`).
const MXBAI_BLOB: &str = "sha256-819c2adf5ce6df2b6bd2ae4ca90d2a69f060afeb438d0c171db57daa02e39c3d";

/// A CLS-pooled file: single and padded agreement, with the retained sabotages.
fn assert_cls_parity(path: PathBuf, fixture: &str) {
    let fixture: serde_json::Value = serde_json::from_str(fixture).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    let ids: Vec<Vec<u32>> = cases
        .iter()
        .map(|c| serde_json::from_value(c["ids"].clone()).unwrap())
        .collect();
    let rows: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();

    let mut model = BertGguf::from_gguf(path).expect("load GGUF");
    assert_eq!(model.pooling, Pooling::Cls, "pooling comes from the file");
    let batch = model.embed_batch(&rows).unwrap();

    for ((case, ids), batched) in cases.iter().zip(&ids).zip(&batch) {
        let want: Vec<f32> = serde_json::from_value(case["embedding"].clone()).unwrap();
        let single = cos(&model.embed(ids).unwrap(), &want);
        let padded = cos(batched, &want);

        // Retained sabotages: each must fall below the threshold.
        model.pooling = Pooling::Mean;
        let mean = cos(&model.embed(ids).unwrap(), &want);
        model.pooling = Pooling::Cls;
        let shifted = cos(&model.embed(&ids[1..]).unwrap(), &want);

        println!(
            "{} single={single:.7} padded={padded:.7} mean={mean:.7} shifted={shifted:.7}",
            case["text"]
        );
        assert!(single >= MIN_COS, "{}: cos {single}", case["text"]);
        assert!(padded >= MIN_COS, "{}: padded cos {padded}", case["text"]);
        assert!(mean < MIN_COS, "mean pooling passes: {mean}");
        assert!(shifted < MIN_COS, "dropped first token passes: {shifted}");
    }
}

/// A third `bert` file: 24 blocks of width 1024, CLS pooling declared by the file.
#[test]
fn mxbai_large_f16_gguf_cls_pooling_matches_reference_embeddings() {
    let Some(path) = ollama_gguf(
        "FUEL_MXBAI_GGUF",
        MXBAI_BLOB,
        "mxbai GGUF absent: set FUEL_MXBAI_GGUF or `ollama pull mxbai-embed-large`",
    ) else {
        return;
    };
    assert_cls_parity(path, include_str!("fixtures/mxbai_large_f16_ollama.json"));
}

/// bge-large-en-v1.5 F16 as Ollama ships it (`ollama pull bge-large`).
const BGE_LARGE_BLOB: &str =
    "sha256-92b37e50807d951e27ead73c059cf9c3b14941498e37dfde57271e19e6d411df";

#[test]
fn bge_large_f16_gguf_cls_pooling_matches_reference_embeddings() {
    let Some(path) = ollama_gguf(
        "FUEL_BGE_LARGE_GGUF",
        BGE_LARGE_BLOB,
        "bge-large GGUF absent: set FUEL_BGE_LARGE_GGUF or `ollama pull bge-large`",
    ) else {
        return;
    };
    assert_cls_parity(path, include_str!("fixtures/bge_large_f16_ollama.json"));
}

/// snowflake-arctic-embed-l F16 as Ollama ships it (`ollama pull snowflake-arctic-embed`).
const ARCTIC_L_BLOB: &str =
    "sha256-fb3b66c7bdf6dabbb2edbc22627f4cb2df021c9e9545b54feafd8a7c09fe8ec5";

#[test]
fn arctic_l_f16_gguf_cls_pooling_matches_reference_embeddings() {
    let Some(path) = ollama_gguf(
        "FUEL_ARCTIC_GGUF",
        ARCTIC_L_BLOB,
        "arctic GGUF absent: set FUEL_ARCTIC_GGUF or `ollama pull snowflake-arctic-embed`",
    ) else {
        return;
    };
    assert_cls_parity(
        path,
        include_str!("fixtures/snowflake_arctic_l_f16_ollama.json"),
    );
}

/// bge-m3 F16 as Ollama ships it (`ollama pull bge-m3`).
const BGE_M3_BLOB: &str = "sha256-daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c";

/// An XLM-RoBERTa checkpoint under arch `bert`: one token type, 8192 positions.
#[test]
fn bge_m3_f16_gguf_cls_pooling_matches_reference_embeddings() {
    let Some(path) = ollama_gguf(
        "FUEL_BGE_M3_GGUF",
        BGE_M3_BLOB,
        "bge-m3 GGUF absent: set FUEL_BGE_M3_GGUF or `ollama pull bge-m3`",
    ) else {
        return;
    };
    assert_cls_parity(path, include_str!("fixtures/bge_m3_f16_ollama.json"));
}
