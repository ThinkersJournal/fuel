// SPDX-License-Identifier: MIT OR Apache-2.0
//! PEFT adapter loading (ROADMAP row 152). The reference is the base model with
//! `W + (alpha / r) * (B @ A)` merged by hand from the PEFT-layout matrices.

use std::path::Path;
use std::sync::Arc;

use fuel_model_llama::{LlamaConfig, LlamaModel, LlamaWeights, PeftError};
use fuel_tensor::decode_shape::ModelInstanceId;
use fuel_tensor::lazy::{LayerWeights, WeightStorage};
use safetensors::Dtype;
use safetensors::tensor::TensorView;

const R: usize = 2;
const ALPHA: f32 = 6.0;
const DIM: usize = 8;
const KV: usize = 4;
const FFN: usize = 16;
const VOCAB: usize = 12;
const PROMPT: [u32; 4] = [1, 5, 3, 7];

fn values(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) as u16 as f32 / 65535.0 - 0.5) * scale
        })
        .collect()
}

fn base_model() -> LlamaModel {
    let w = |seed, n| -> Arc<[f32]> { values(seed, n, 0.4).into() };
    LlamaModel {
        config: LlamaConfig {
            vocab_size: VOCAB,
            dim: DIM,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            ffn_dim: FFN,
            norm_eps: 1e-5,
            rope_base: 10000.0,
        },
        weights: LlamaWeights {
            instance: ModelInstanceId::next(),
            token_embedding: w(1, VOCAB * DIM),
            layers: (0..2)
                .map(|l| LayerWeights {
                    attn_q: w(10 + l, DIM * DIM).into(),
                    attn_q_bias: None,
                    attn_k: w(20 + l, DIM * KV).into(),
                    attn_k_bias: None,
                    attn_v: w(30 + l, DIM * KV).into(),
                    attn_v_bias: None,
                    attn_o: w(40 + l, DIM * DIM).into(),
                    ffn_gate: w(50 + l, DIM * FFN).into(),
                    ffn_up: w(60 + l, DIM * FFN).into(),
                    ffn_down: w(70 + l, FFN * DIM).into(),
                    attn_norm_gain: vec![1.0; DIM].into(),
                    ffn_norm_gain: vec![1.0; DIM].into(),
                })
                .collect(),
            final_norm_gain: vec![1.0; DIM].into(),
            output: w(2, DIM * VOCAB).into(),
        },
    }
}

/// One module's matrices in PEFT layout: `a` is `[R, n_in]`, `b` is `[n_out, R]`.
struct Pair {
    module: &'static str,
    n_in: usize,
    n_out: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

fn pair(module: &'static str, n_in: usize, n_out: usize, seed: u32) -> Pair {
    Pair {
        module,
        n_in,
        n_out,
        a: values(seed, R * n_in, 1.0),
        b: values(seed + 1, n_out * R, 1.0),
    }
}

/// One non-square module of each direction, and the head.
fn pairs() -> Vec<Pair> {
    vec![
        pair("model.layers.0.self_attn.k_proj", DIM, KV, 100),
        pair("model.layers.0.mlp.up_proj", DIM, FFN, 102),
        pair("model.layers.1.mlp.down_proj", FFN, DIM, 104),
        pair("lm_head", DIM, VOCAB, 106),
    ]
}

fn write_adapter(dir: &Path, config: &str, tensors: &[(String, [usize; 2], Vec<f32>)]) {
    std::fs::write(dir.join("adapter_config.json"), config).unwrap();
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views = tensors.iter().zip(&bytes).map(|((name, shape, _), data)| {
        let view = TensorView::new(Dtype::F32, shape.to_vec(), data).unwrap();
        (name.clone(), view)
    });
    let file = safetensors::serialize(views, None).unwrap();
    std::fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
}

fn config(extra: &str) -> String {
    format!(r#"{{"peft_type":"LORA","r":{R},"lora_alpha":{ALPHA},"bias":"none"{extra}}}"#)
}

fn tensors(pairs: &[Pair]) -> Vec<(String, [usize; 2], Vec<f32>)> {
    pairs
        .iter()
        .flat_map(|p| {
            let name = |m| format!("base_model.model.{}.lora_{m}.weight", p.module);
            [
                (name("A"), [R, p.n_in], p.a.clone()),
                (name("B"), [p.n_out, R], p.b.clone()),
            ]
        })
        .collect()
}

fn merged(base: &LlamaModel, pairs: &[Pair]) -> LlamaModel {
    let mut m = base.clone();
    m.weights.instance = ModelInstanceId::next();
    for p in pairs {
        let w = &mut m.weights;
        let slot = match p.module {
            "model.layers.0.self_attn.k_proj" => &mut w.layers[0].attn_k,
            "model.layers.0.mlp.up_proj" => &mut w.layers[0].ffn_up,
            "model.layers.1.mlp.down_proj" => &mut w.layers[1].ffn_down,
            "lm_head" => &mut w.output,
            other => panic!("{other}"),
        };
        let WeightStorage::F32(old) = slot else {
            panic!("f32 base")
        };
        let mut new = old.to_vec();
        for i in 0..p.n_in {
            for o in 0..p.n_out {
                let d: f32 = (0..R).map(|k| p.b[o * R + k] * p.a[k * p.n_in + i]).sum();
                new[i * p.n_out + o] += ALPHA / R as f32 * d;
            }
        }
        *slot = WeightStorage::F32(new.into());
    }
    m
}

fn logits(m: &LlamaModel) -> Vec<f32> {
    m.forward(&PROMPT, 0).unwrap().realize_f32()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn load(config: &str, t: &[(String, [usize; 2], Vec<f32>)]) -> Result<LlamaModel, PeftError> {
    let dir = tempfile::tempdir().unwrap();
    write_adapter(dir.path(), config, t);
    base_model().with_peft_adapter(dir.path())
}

#[test]
fn the_adapted_view_matches_the_hand_merged_weights() {
    let base = base_model();
    let dir = tempfile::tempdir().unwrap();
    write_adapter(dir.path(), &config(""), &tensors(&pairs()));
    let view = base.with_peft_adapter(dir.path()).unwrap();

    let want = logits(&merged(&base, &pairs()));
    // The adapter must move the logits by far more than the tolerance.
    assert!(max_diff(&logits(&base), &want) > 1e-2);
    let got = logits(&view);
    assert!(max_diff(&got, &want) < 1e-5, "{}", max_diff(&got, &want));

    assert_ne!(view.weights.instance, base.weights.instance);
    let (WeightStorage::F32(x), WeightStorage::F32(y)) = (
        &base.weights.layers[0].attn_q,
        &view.weights.layers[0].attn_q,
    ) else {
        panic!("unadapted weights stay f32")
    };
    assert!(Arc::ptr_eq(x, y), "the view shares the base weights");
}

#[test]
fn unimplemented_config_features_are_refused() {
    for (extra, key) in [
        (r#","use_dora":true"#, "use_dora"),
        (r#","use_rslora":true"#, "use_rslora"),
        (r#","rank_pattern":{"q_proj":4}"#, "rank_pattern"),
        (r#","alpha_pattern":{"q_proj":4}"#, "alpha_pattern"),
        (r#","modules_to_save":["score"]"#, "modules_to_save"),
        (r#","fan_in_fan_out":true"#, "fan_in_fan_out"),
    ] {
        let got = load(&config(extra), &tensors(&pairs()));
        assert!(
            matches!(got, Err(PeftError::Unsupported(k)) if k == key),
            "{key}: {got:?}"
        );
    }
    let bias = config("").replace(r#""bias":"none""#, r#""bias":"all""#);
    assert!(matches!(
        load(&bias, &tensors(&pairs())),
        Err(PeftError::Unsupported("bias"))
    ));
    // Unset forms of the same keys load.
    let unset = r#","use_dora":false,"rank_pattern":{},"modules_to_save":null"#;
    load(&config(unset), &tensors(&pairs())).unwrap();
}

#[test]
fn tensors_the_model_cannot_take_are_refused() {
    let mut extra = tensors(&pairs());
    extra.push((
        "base_model.model.model.layers.9.mlp.up_proj.lora_A.weight".into(),
        [R, DIM],
        vec![0.0; R * DIM],
    ));
    assert!(matches!(
        load(&config(""), &extra),
        Err(PeftError::UnknownTensor(_))
    ));

    let mut half = tensors(&pairs());
    half.remove(1);
    assert!(matches!(
        load(&config(""), &half),
        Err(PeftError::Unpaired(_))
    ));

    // Fuel's own layout in the file is a shape error, not a silent reinterpretation.
    let mut swapped = tensors(&pairs());
    swapped[0].1 = [DIM, R];
    assert!(matches!(
        load(&config(""), &swapped),
        Err(PeftError::Shape { .. })
    ));

    assert!(matches!(load(&config(""), &[]), Err(PeftError::Empty)));
}

#[test]
fn a_second_adapter_on_the_same_module_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_adapter(dir.path(), &config(""), &tensors(&pairs()));
    let view = base_model().with_peft_adapter(dir.path()).unwrap();
    assert!(matches!(
        view.with_peft_adapter(dir.path()),
        Err(PeftError::AlreadyAdapted(_))
    ));
}
