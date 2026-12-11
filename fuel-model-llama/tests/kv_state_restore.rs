// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 132's oracle: save a session's KV state to bytes, restore it into a fresh
//! session, and the following tokens' logits equal the uninterrupted session's.

use std::sync::Arc;

use fuel_ir::DType;
use fuel_kv_pool::KvGeometry;
use fuel_model_llama::{LlamaConfig, LlamaModel, LlamaWeights};
use fuel_tensor::Device;
use fuel_tensor::decode_state_bytes::DecodeState;
use fuel_tensor::inference_context::{DecodeSession, InferenceContext, KvCache};
use fuel_tensor::kv_block_pool_device::DeviceKvPool;
use fuel_tensor::lazy::LayerWeights;

const PROMPT: [u32; 5] = [1, 2, 3, 4, 5];
const BEFORE_SAVE: [u32; 2] = [6, 7];
const AFTER_SAVE: [u32; 3] = [8, 9, 10];

fn config() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 16,
        dim: 16,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 4,
        ffn_dim: 16,
        norm_eps: 1e-5,
        rope_base: 10000.0,
    }
}

fn model() -> LlamaModel {
    let cfg = config();
    let mut s: u32 = 4242;
    let mut vec_of = |n: usize| -> Arc<[f32]> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                (s >> 16) as u16 as f32 / 65535.0 - 0.5
            })
            .collect::<Vec<_>>()
            .into()
    };
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let weights = LlamaWeights {
        instance: fuel_tensor::decode_shape::ModelInstanceId::next(),
        token_embedding: vec_of(cfg.vocab_size * cfg.dim),
        layers: (0..cfg.n_layers)
            .map(|_| LayerWeights {
                attn_q: vec_of(cfg.dim * cfg.dim).into(),
                attn_q_bias: None,
                attn_k: vec_of(cfg.dim * kv_dim).into(),
                attn_k_bias: None,
                attn_v: vec_of(cfg.dim * kv_dim).into(),
                attn_v_bias: None,
                attn_o: vec_of(cfg.dim * cfg.dim).into(),
                ffn_gate: vec_of(cfg.dim * cfg.ffn_dim).into(),
                ffn_up: vec_of(cfg.dim * cfg.ffn_dim).into(),
                ffn_down: vec_of(cfg.ffn_dim * cfg.dim).into(),
                attn_norm_gain: Arc::from(vec![1.0; cfg.dim]),
                ffn_norm_gain: Arc::from(vec![1.0; cfg.dim]),
            })
            .collect(),
        final_norm_gain: Arc::from(vec![1.0; cfg.dim]),
        output: vec_of(cfg.dim * cfg.vocab_size).into(),
    };
    LlamaModel {
        config: cfg,
        weights,
    }
}

struct Session {
    cache: KvCache,
    ctx: InferenceContext,
    plan: Option<DecodeSession>,
}

fn session_with_capacity(capacity: usize) -> Session {
    let c = config();
    let device = Device::cpu();
    Session {
        cache: KvCache::with_capacity(
            c.n_layers,
            c.n_kv_heads,
            c.head_dim,
            capacity,
            DType::F32,
            &device,
        )
        .unwrap(),
        ctx: InferenceContext::new(device),
        plan: None,
    }
}

fn feed(model: &LlamaModel, s: &mut Session, tokens: &[u32]) -> Vec<f32> {
    model
        .forward_with_kv_context_persistent(tokens, &mut s.cache, &mut s.ctx, &mut s.plan)
        .unwrap()
}

/// Prompt, then two single tokens (so the saved session holds a compiled decode plan).
fn warmed(model: &LlamaModel) -> Session {
    let mut s = session_with_capacity(16);
    feed(model, &mut s, &PROMPT);
    for t in BEFORE_SAVE {
        feed(model, &mut s, &[t]);
    }
    s
}

fn continue_from(model: &LlamaModel, s: &mut Session) -> Vec<Vec<f32>> {
    AFTER_SAVE.iter().map(|&t| feed(model, s, &[t])).collect()
}

/// Correct-path drift: the restored session runs the same kernels on the same bytes, so only
/// plan-build differences could move a value.
const TOL: f32 = 1e-5;

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).map(|(p, q)| (p - q).abs())
        })
        .fold(0.0, f32::max)
}

#[test]
fn a_restored_session_continues_like_the_uninterrupted_one() {
    let model = model();
    let device = Device::cpu();
    let mut original = warmed(&model);
    let bytes = original
        .cache
        .export_state("tiny", &device)
        .unwrap()
        .to_bytes()
        .unwrap();
    let want = continue_from(&model, &mut original);

    // A fresh session of a different capacity, restored from the bytes alone.
    let mut restored = session_with_capacity(24);
    restored
        .cache
        .restore_state(&DecodeState::from_bytes(&bytes).unwrap(), "tiny", &device)
        .unwrap();
    assert_eq!(restored.cache.cached_len, PROMPT.len() + BEFORE_SAVE.len());
    let got = continue_from(&model, &mut restored);
    let drift = max_diff(&got, &want);
    assert!(drift < TOL, "restored session drifted by {drift:e}");

    // Control: the same position with zeroed keys and values is far off, so the restored
    // bytes are what carry the result.
    let mut blank = session_with_capacity(24);
    blank.cache.cached_len = restored.cache.cached_len - AFTER_SAVE.len();
    let off = max_diff(&continue_from(&model, &mut blank), &want);
    assert!(
        off > 100.0 * TOL,
        "the oracle cannot see the cache: {off:e}"
    );
}

fn fresh_pool(num_blocks: usize) -> DeviceKvPool {
    let c = config();
    let geom = KvGeometry {
        n_layers: c.n_layers,
        num_blocks,
        block_size: 4,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        elem_size: 4,
    };
    DeviceKvPool::new(geom, DType::F32, &Device::cpu()).unwrap()
}

/// The paged path: seven tokens through a pool, save the session, restore it into a different
/// pool, and the next three tokens' logits equal the uninterrupted session's.
#[test]
fn a_restored_paged_session_continues_like_the_uninterrupted_one() {
    let model = model();
    let first: Vec<u32> = PROMPT.iter().chain(&BEFORE_SAVE).copied().collect();

    let mut pool = fresh_pool(16);
    let session = pool.core_mut().open();
    for &t in &first {
        model.forward_paged_step(t, &mut pool, session).unwrap();
    }
    let bytes = pool
        .export_session_state(session, "tiny")
        .unwrap()
        .to_bytes()
        .unwrap();
    let want: Vec<Vec<f32>> = AFTER_SAVE
        .iter()
        .map(|&t| model.forward_paged_step(t, &mut pool, session).unwrap())
        .collect();

    // A pool of another size whose first blocks are already in use.
    let mut other = fresh_pool(24);
    let busy = other.core_mut().open();
    other.core_mut().append(busy, 9).unwrap();
    let restored = other
        .restore_session_state(&DecodeState::from_bytes(&bytes).unwrap(), "tiny")
        .unwrap();
    let got: Vec<Vec<f32>> = AFTER_SAVE
        .iter()
        .map(|&t| model.forward_paged_step(t, &mut other, restored).unwrap())
        .collect();
    let drift = max_diff(&got, &want);
    assert!(drift < TOL, "restored paged session drifted by {drift:e}");

    // Control: a session at the same position with nothing in its blocks is far off.
    let blank = other.core_mut().open();
    other.core_mut().append(blank, first.len()).unwrap();
    let off: Vec<Vec<f32>> = AFTER_SAVE
        .iter()
        .map(|&t| model.forward_paged_step(t, &mut other, blank).unwrap())
        .collect();
    assert!(
        max_diff(&off, &want) > 100.0 * TOL,
        "the oracle cannot see the pool"
    );
}

/// One saved state restores into either storage: a paged session's state continues in a
/// contiguous cache like the uninterrupted paged session (both within the same tolerance).
#[test]
fn a_paged_state_continues_in_a_contiguous_cache() {
    let model = model();
    let first: Vec<u32> = PROMPT.iter().chain(&BEFORE_SAVE).copied().collect();
    let mut pool = fresh_pool(16);
    let session = pool.core_mut().open();
    for &t in &first {
        model.forward_paged_step(t, &mut pool, session).unwrap();
    }
    let state = pool.export_session_state(session, "tiny").unwrap();
    let want: Vec<Vec<f32>> = AFTER_SAVE
        .iter()
        .map(|&t| model.forward_paged_step(t, &mut pool, session).unwrap())
        .collect();

    let mut s = session_with_capacity(16);
    s.cache
        .restore_state(&state, "tiny", &Device::cpu())
        .unwrap();
    let got = continue_from(&model, &mut s);
    let drift = max_diff(&got, &want);
    assert!(drift < TOL, "paged to contiguous drifted by {drift:e}");
}
