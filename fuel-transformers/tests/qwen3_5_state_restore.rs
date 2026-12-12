// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 132, the hybrid case: a Qwen3.5 cache (one Gated DeltaNet layer's fixed state,
//! one attention layer's growing keys and values) saved to bytes and restored continues like the
//! uninterrupted one. Synthetic weights; no download.

use std::sync::Arc;

use fuel_tensor::decode_state_bytes::{DecodeState, StateLayer};
use fuel_tensor::lazy::WeightStorage;
use fuel_transformers::models::lazy_qwen3_5::{
    FullAttentionWeights, GatedDeltaNetWeights, Qwen3_5Config, Qwen3_5Layer, Qwen3_5LayerKind,
    Qwen3_5Mixer, Qwen3_5Model, Qwen3_5Weights,
};

const H: usize = 8;

fn model() -> Qwen3_5Model {
    let config = Qwen3_5Config {
        vocab_size: 16,
        hidden_size: H,
        intermediate_size: 16,
        num_hidden_layers: 2,
        layer_types: vec![
            Qwen3_5LayerKind::LinearAttention,
            Qwen3_5LayerKind::FullAttention,
        ],
        rms_norm_eps: 1e-6,
        tie_word_embeddings: false,
        max_position_embeddings: 64,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        attn_output_gate: true,
        rope_theta: 10000.0,
        partial_rotary_factor: 0.5,
        linear_num_key_heads: 1,
        linear_num_value_heads: 2,
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        linear_conv_kernel_dim: 3,
    };
    let mut s: u32 = 7;
    let mut random = |n: usize| -> Arc<[f32]> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                (s >> 16) as u16 as f32 / 65535.0 - 0.5
            })
            .collect::<Vec<_>>()
            .into()
    };
    let ones = |n: usize| -> Arc<[f32]> { Arc::from(vec![1.0; n]) };
    let mut linear = |i: usize, o: usize| WeightStorage::F32(random(i * o));
    let gdn = GatedDeltaNetWeights {
        in_proj_qkv: linear(H, 16),
        in_proj_z: linear(H, 8),
        in_proj_a: linear(H, 2),
        in_proj_b: linear(H, 2),
        conv1d_weight: Arc::from(vec![0.2; 16 * 3]),
        a_log: Arc::from(vec![0.0; 2]),
        dt_bias: Arc::from(vec![0.0; 2]),
        norm_gain: ones(4),
        out_proj: linear(8, H),
    };
    let attention = FullAttentionWeights {
        q_proj: linear(H, 16),
        k_proj: linear(H, 4),
        v_proj: linear(H, 4),
        o_proj: linear(8, H),
        q_norm_gain: ones(4),
        k_norm_gain: ones(4),
    };
    let layers = [
        Qwen3_5Mixer::GatedDeltaNet(gdn),
        Qwen3_5Mixer::FullAttention(attention),
    ]
    .into_iter()
    .map(|mixer| Qwen3_5Layer {
        input_norm_gain: ones(H),
        mixer,
        post_attn_norm_gain: ones(H),
        ffn_gate: linear(H, 16),
        ffn_up: linear(H, 16),
        ffn_down: linear(16, H),
    })
    .collect();
    let output = linear(H, 16);
    let weights = Qwen3_5Weights {
        instance: fuel_tensor::decode_shape::ModelInstanceId::next(),
        token_embedding: random(16 * H),
        layers,
        final_norm_gain: ones(H),
        output,
    };
    Qwen3_5Model { config, weights }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn a_restored_hybrid_cache_continues_like_the_uninterrupted_one() {
    let m = model();
    let mut cache = m.new_cache();
    m.decode(&mut cache, &[1, 2, 3, 4, 5]).unwrap();
    let state = m.export_cache(&cache, "tiny").unwrap();
    assert!(matches!(state.layers[0], StateLayer::Recurrent { .. }));
    assert!(matches!(state.layers[1], StateLayer::KeyValue { .. }));
    let bytes = state.to_bytes().unwrap();
    let want = m.decode(&mut cache, &[6]).unwrap();

    let mut restored = m
        .restore_cache(&DecodeState::from_bytes(&bytes).unwrap(), "tiny")
        .unwrap();
    assert_eq!(restored.len(), 5);
    // Host f32 data goes in and comes out unchanged, so the logits are identical.
    assert_eq!(m.decode(&mut restored, &[6]).unwrap(), want);

    // Control: without the state the same token gives different logits.
    let blank = m.decode(&mut m.new_cache(), &[6]).unwrap();
    assert!(
        max_diff(&blank, &want) > 1e-3,
        "the oracle cannot see the cache"
    );
}

#[test]
fn a_state_that_does_not_fit_is_refused() {
    let m = model();
    let mut cache = m.new_cache();
    m.decode(&mut cache, &[1, 2, 3]).unwrap();
    let good = m.export_cache(&cache, "tiny").unwrap();
    let why = |s: &DecodeState, tag: &str| m.restore_cache(s, tag).unwrap_err().to_string();

    assert!(why(&good, "other").contains("saved for model"));
    let mut short = good.clone();
    short.layers.pop();
    assert!(why(&short, "tiny").contains("layers"));
    // The two kinds in each other's place.
    let mut swapped = good.clone();
    swapped.layers.swap(0, 1);
    assert!(why(&swapped, "tiny").contains("layer 0"));
    // Keys and values shorter than the claimed position.
    let mut wrong_position = good;
    wrong_position.position = 4;
    assert!(why(&wrong_position, "tiny").contains("layer 1"));
}

/// An unused cache round-trips too.
#[test]
fn an_empty_cache_round_trips() {
    let m = model();
    let state = m.export_cache(&m.new_cache(), "tiny").unwrap();
    let back = DecodeState::from_bytes(&state.to_bytes().unwrap()).unwrap();
    assert!(m.restore_cache(&back, "tiny").unwrap().is_empty());
}
