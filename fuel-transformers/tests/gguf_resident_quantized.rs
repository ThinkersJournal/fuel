// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 124: a Q8_0, Q4_K or Q6_K tensor in a GGUF stays quantized from load to the
//! matmul instead of being expanded to f32.
//!
//! The file is built by hand (tensor infos only: `from_gguf` takes its configuration from the
//! caller), so no real checkpoint is needed. Two files carry the same weights: one stores the
//! projections in the quantized format, the other stores their dequantized values as F32.
//! Loading the second is the old policy's outcome, so equal logits mean the quantized path
//! computes the same function while holding a fraction of the bytes.

use fuel_graph::QuantType;
use fuel_quantized::{BlockQ4K, BlockQ6K, BlockQ8_0, GgmlType};
use fuel_tensor::lazy::WeightStorage;

#[path = "common/gguf_synth.rs"]
mod synth;
use synth::{files, load, projection_weights, projections};

/// Largest logit difference between the quantized-resident model and the f32 model holding the
/// dequantized values times `plain_gain`, as a fraction of the largest f32 logit. Asserts the
/// residency of the quantized model on the way.
fn run<B: GgmlType>(code: u32, qtype: QuantType, plain_gain: f32) -> f32 {
    let (qfile, pfile, qbytes) = files::<B>(code, plain_gain);
    let q = load(&qfile, "quant");
    let p = load(&pfile, "plain");

    for (i, w) in projection_weights(&q).into_iter().enumerate() {
        assert!(
            matches!(w, WeightStorage::Ggml { qtype: t, .. } if *t == qtype),
            "projection {i} of the {qtype:?} file is not resident as Ggml({qtype:?})"
        );
    }
    let resident: usize = projection_weights(&q)
        .iter()
        .map(|w| w.resident_bytes())
        .sum();
    let f32_bytes: usize = projections().iter().map(|(_, o, i)| o * i * 4).sum();
    assert_eq!(
        resident, qbytes,
        "{qtype:?}: resident bytes must equal the block bytes in the file"
    );
    assert!(
        resident * 3 < f32_bytes,
        "{qtype:?}: {resident} resident bytes is not under a third of the {f32_bytes} f32 bytes"
    );
    // The control: the same weights stored as F32 are resident at 4 bytes per element, so the
    // instrument can read a dequantized model as one.
    let plain_resident: usize = projection_weights(&p)
        .iter()
        .map(|w| w.resident_bytes())
        .sum();
    assert_eq!(plain_resident, f32_bytes);

    let toks = [1_u32, 5, 9];
    let lq = q.forward(&toks, 0).unwrap().realize_f32();
    let lp = p.forward(&toks, 0).unwrap().realize_f32();
    assert_eq!(lq.len(), lp.len());
    let mut worst = 0.0_f32;
    let mut scale = 0.0_f32;
    for (a, b) in lq.iter().zip(&lp) {
        assert!(a.is_finite() && b.is_finite());
        worst = worst.max((a - b).abs());
        scale = scale.max(b.abs());
    }
    eprintln!("{qtype:?} gain {plain_gain}: worst |dlogit| {worst:e} vs max |logit| {scale:e}");
    worst / scale.max(1e-3)
}

/// Measured on this box 2026-10-30 at gain 1.0: Q8_0 0.75%, Q4_K 1.1%, Q6_K 1.7% of the largest
/// logit (the CPU kernel quantizes activations to 8 bits, ROADMAP row 115, so it is not exact).
/// The bound sits above that and below what a 10% weight-scale error produces
/// (`a_wrong_weight_scale_is_caught`).
const LOGIT_TOL: f32 = 0.04;

fn check<B: GgmlType>(code: u32, qtype: QuantType) {
    let rel = run::<B>(code, qtype, 1.0);
    assert!(
        rel <= LOGIT_TOL,
        "{qtype:?}: logits differ from the dequantized-f32 model by {rel:e} of the largest logit"
    );
}

/// Sabotage sibling: the reference holds weights 10% too large, which the comparison must see.
fn catches<B: GgmlType>(code: u32, qtype: QuantType) {
    let rel = run::<B>(code, qtype, 1.10);
    assert!(
        rel > LOGIT_TOL,
        "{qtype:?}: a 10% weight-scale error moved the logits by only {rel:e}; LOGIT_TOL is too loose"
    );
}

#[test]
fn q8_0_stays_resident() {
    check::<BlockQ8_0>(8, QuantType::Q8_0);
}

#[test]
fn q4_k_stays_resident() {
    check::<BlockQ4K>(12, QuantType::Q4_K_M);
}

#[test]
fn q6_k_stays_resident() {
    check::<BlockQ6K>(14, QuantType::Q6K);
}

#[test]
fn a_wrong_weight_scale_is_caught() {
    catches::<BlockQ8_0>(8, QuantType::Q8_0);
    catches::<BlockQ4K>(12, QuantType::Q4_K_M);
    catches::<BlockQ6K>(14, QuantType::Q6K);
}

/// The loader keeps a tensor quantized only when it can: the refusals must be `None` (the
/// caller then dequantizes), never a half-formed storage.
#[test]
fn from_ggml_bytes_refuses_what_it_cannot_keep() {
    use fuel_ir::quantized::GgmlDType;
    let q8 = vec![0_u8; 34 * (256 / 32) * 4]; // 4 rows of 256 in Q8_0
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::Q8_0, &q8, 256, 4).is_some());
    // In_features not a whole number of 256-blocks for a K-quant.
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::Q4K, &[0; 144 * 3], 96, 8).is_none());
    // Byte count that does not match out * in / block * bytes_per_block.
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::Q8_0, &q8[..q8.len() - 1], 256, 4).is_none());
    // The formats admitted with the float route (board 307) stay quantized: block bytes in, the same
    // bytes resident.
    for (dt, bytes_per_block, block) in [
        (GgmlDType::Q3K, 110, 256),
        (GgmlDType::Q5K, 176, 256),
        (GgmlDType::Iq4Nl, 18, 32),
        (GgmlDType::Iq4Xs, 136, 256),
        (GgmlDType::Iq3S, 110, 256),
    ] {
        let bytes = vec![0_u8; bytes_per_block * (512 / block) * 3];
        let w = WeightStorage::from_ggml_bytes(dt, &bytes, 512, 3);
        let w = w.unwrap_or_else(|| panic!("{dt:?} must stay quantized"));
        assert_eq!(w.resident_bytes(), bytes.len(), "{dt:?}");
    }
    // A format with no QMatMul kernel here (Q2_K, IQ2_XXS), and f32.
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::Q2K, &[0; 84 * 4], 256, 4).is_none());
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::Iq2Xxs, &[0; 66 * 4], 256, 4).is_none());
    assert!(WeightStorage::from_ggml_bytes(GgmlDType::F32, &[0; 4 * 4], 4, 1).is_none());
    // Resident bytes of what it kept: the block bytes, not 4 bytes per element.
    let w = WeightStorage::from_ggml_bytes(GgmlDType::Q8_0, &q8, 256, 4).unwrap();
    assert_eq!(w.resident_bytes(), q8.len());
    assert_eq!(w.elem_count(), 256 * 4);
}

/// A GGUF that declares `general.architecture = llama` stores the `attn_q` / `attn_k` output rows in
/// llama.cpp's order: within each head, file row `2i + j` is Hugging Face row `j * head_dim/2 + i`.
/// `QuantizedLlama3Model::from_gguf` must hand the model Hugging Face order. Files that declare
/// another architecture, and `attn_v`, keep file order.
mod llama_row_order {
    use super::synth::{
        H, LAYERS, Lcg, T, build_gguf_arch, cfg, f32_tensor, projections, quantize,
    };
    use fuel_quantized::BlockQ8_0;
    use fuel_tensor::lazy::WeightStorage;
    use fuel_transformers::models::lazy_quantized_llama::QuantizedLlama3Model;

    const HEAD_DIM: usize = 64;

    /// The converter's direction: Hugging Face order to file order.
    fn to_file_order<V: Copy>(hf: &[V], row: usize) -> Vec<V> {
        let rows = hf.len() / row;
        let mut file = hf.to_vec();
        for r in 0..rows {
            let (head, within) = (r / HEAD_DIM, r % HEAD_DIM);
            let (j, i) = (within / (HEAD_DIM / 2), within % (HEAD_DIM / 2));
            let f = head * HEAD_DIM + 2 * i + j;
            file[f * row..(f + 1) * row].copy_from_slice(&hf[r * row..(r + 1) * row]);
        }
        file
    }

    /// Loads a one-layer model whose projections hold `weight(name)` (`[out, in]`, as written).
    fn load(arch: &str, q8: bool, weights: &[(String, Vec<f32>)]) -> QuantizedLlama3Model {
        let mut rng = Lcg(7);
        let mut t: Vec<T> = vec![
            f32_tensor(
                "token_embd.weight",
                &[H as u64, super::synth::VOCAB as u64],
                &rng.vec(H * super::synth::VOCAB),
            ),
            f32_tensor("output_norm.weight", &[H as u64], &vec![1.0; H]),
        ];
        for l in 0..LAYERS {
            for n in ["attn_norm", "ffn_norm"] {
                t.push(f32_tensor(
                    &format!("blk.{l}.{n}.weight"),
                    &[H as u64],
                    &vec![1.0; H],
                ));
            }
            for n in ["attn_q", "attn_k"] {
                let bias: Vec<f32> = (0..H).map(|x| x as f32).collect();
                t.push(f32_tensor(
                    &format!("blk.{l}.{n}.bias"),
                    &[H as u64],
                    &to_file_order(&bias, 1),
                ));
            }
        }
        for ((name, o, i), (_, w)) in projections().into_iter().zip(weights) {
            let dims = [i as u64, o as u64];
            t.push(if q8 {
                T {
                    name,
                    dims: dims.to_vec(),
                    code: 8,
                    data: quantize::<BlockQ8_0>(w).0,
                }
            } else {
                f32_tensor(&name, &dims, w)
            });
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, build_gguf_arch(&t, Some(arch))).unwrap();
        QuantizedLlama3Model::from_gguf(&path, &cfg()).unwrap()
    }

    fn hf_weights() -> Vec<(String, Vec<f32>)> {
        let mut rng = Lcg(0x749);
        projections()
            .into_iter()
            .map(|(n, o, i)| (n, rng.vec(o * i)))
            .collect()
    }

    /// The same weights with `attn_q` / `attn_k` rows in file order.
    fn file_weights(hf: &[(String, Vec<f32>)]) -> Vec<(String, Vec<f32>)> {
        hf.iter()
            .map(|(n, w)| {
                let permuted = n.ends_with("attn_q.weight") || n.ends_with("attn_k.weight");
                let w = if permuted {
                    to_file_order(w, H)
                } else {
                    w.clone()
                };
                (n.clone(), w)
            })
            .collect()
    }

    /// `[attn_q, attn_k, attn_v]` of layer 0 in a comparable form.
    fn qkv(m: &QuantizedLlama3Model) -> Vec<String> {
        let l = &m.inner().inner.weights.layers[0];
        [&l.attn_q, &l.attn_k, &l.attn_v]
            .into_iter()
            .map(|w: &WeightStorage| format!("{w:?}"))
            .collect()
    }

    #[test]
    fn llama_arch_f32_and_q8_load_in_hugging_face_order() {
        let hf = hf_weights();
        let file = file_weights(&hf);
        for q8 in [false, true] {
            // Oracle: the same loader on Hugging Face order rows under an architecture it does not reorder.
            let want = load("phi3", q8, &hf);
            let got = load("llama", q8, &file);
            // `Debug` of a long slice must not be elided, or the comparison is vacuous.
            assert_ne!(
                qkv(&want)[0],
                qkv(&load("phi3", q8, &file))[0],
                "q8={q8}: control"
            );
            assert_eq!(qkv(&got), qkv(&want), "q8={q8}");
            let l = &got.inner().inner.weights.layers[0];
            let straight: Vec<f32> = (0..H).map(|x| x as f32).collect();
            assert_eq!(l.attn_q_bias.as_deref(), Some(&straight[..]));
            assert_eq!(l.attn_k_bias.as_deref(), Some(&straight[..]));
        }
    }

    #[test]
    fn another_arch_keeps_file_order() {
        let hf = hf_weights();
        let m = load("phi3", false, &file_weights(&hf));
        let l = &m.inner().inner.weights.layers[0];
        let straight: Vec<f32> = (0..H).map(|x| x as f32).collect();
        assert_eq!(
            l.attn_q_bias.as_deref(),
            Some(&to_file_order(&straight, 1)[..])
        );
    }
}
