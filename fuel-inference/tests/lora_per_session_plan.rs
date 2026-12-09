// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 152, step one: how a LoRA-bearing graph interacts with the paged plan-once
//! decode. Two weight sets (base, and base plus an adapter on `attn_q`) decode two sessions
//! interleaved on ONE block pool, each with its own held plan.

use std::sync::Arc;

use fuel::Device;
use fuel::decode_shape::ModelInstanceId;
use fuel::inference_context::{PagedDecodePlan, PagedDecodeSession};
use fuel::kv_block_pool::KvGeometry;
use fuel::kv_block_pool_device::DeviceKvPool;
use fuel::lazy::LayerWeights;
use fuel_ir::DType;
use fuel_model_llama::{LlamaConfig, LlamaModel, LlamaWeights};

const PROMPT: [u32; 6] = [1, 2, 3, 4, 5, 6];
const CAP_BLOCKS: usize = 2;

fn base_model() -> LlamaModel {
    let cfg = LlamaConfig {
        vocab_size: 16,
        dim: 8,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 4,
        ffn_dim: 16,
        norm_eps: 1e-5,
        rope_base: 10000.0,
    };
    let mut s = 42u32;
    let mut vec_of = |n: usize| -> Arc<[f32]> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                ((s >> 16) as u16 as f32 / 65535.0 - 0.5) * 0.1
            })
            .collect()
    };
    let kv = cfg.n_kv_heads * cfg.head_dim;
    let weights = LlamaWeights {
        instance: ModelInstanceId::next(),
        token_embedding: vec_of(cfg.vocab_size * cfg.dim),
        layers: (0..cfg.n_layers)
            .map(|_| LayerWeights {
                attn_q: vec_of(cfg.dim * cfg.dim).into(),
                attn_q_bias: None,
                attn_k: vec_of(cfg.dim * kv).into(),
                attn_k_bias: None,
                attn_v: vec_of(cfg.dim * kv).into(),
                attn_v_bias: None,
                attn_o: vec_of(cfg.dim * cfg.dim).into(),
                ffn_gate: vec_of(cfg.dim * cfg.ffn_dim).into(),
                ffn_up: vec_of(cfg.dim * cfg.ffn_dim).into(),
                ffn_down: vec_of(cfg.ffn_dim * cfg.dim).into(),
                attn_norm_gain: vec![1.0; cfg.dim].into(),
                ffn_norm_gain: vec![1.0; cfg.dim].into(),
            })
            .collect(),
        final_norm_gain: vec![1.0; cfg.dim].into(),
        output: vec_of(cfg.dim * cfg.vocab_size).into(),
    };
    LlamaModel {
        config: cfg,
        weights,
    }
}

/// The base weights with a rank-2 adapter on every layer's `attn_q`. `instance` is the
/// identity the held plan is keyed on.
fn with_adapter(base: &LlamaModel, instance: ModelInstanceId) -> LlamaModel {
    let mut model = base.clone();
    let (dim, rank) = (model.config.dim, 2);
    model.weights.instance = instance;
    for layer in &mut model.weights.layers {
        let a: Arc<[f32]> = (0..dim * rank)
            .map(|i| (i % 5) as f32 * 0.2 - 0.4)
            .collect();
        let b: Arc<[f32]> = (0..rank * dim)
            .map(|i| (i % 3) as f32 * 0.3 - 0.3)
            .collect();
        layer.attn_q = layer.attn_q.clone().with_lora(a, b, rank, 2.0, dim, dim);
    }
    model
}

fn pool(cfg: &LlamaConfig) -> DeviceKvPool {
    DeviceKvPool::new(
        KvGeometry {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            num_blocks: 16,
            block_size: 4,
            elem_size: 4,
        },
        DType::F32,
        &Device::cpu(),
    )
    .unwrap()
}

/// Reference: one model alone, re-planned every token. Per-token logits.
fn replan_alone(model: &LlamaModel) -> Vec<Vec<f32>> {
    let mut pool = pool(&model.config);
    let session = pool.core_mut().open();
    PROMPT
        .iter()
        .map(|&t| model.forward_paged_step(t, &mut pool, session).unwrap())
        .collect()
}

fn plan_once_step(
    model: &LlamaModel,
    token: u32,
    pool: &mut DeviceKvPool,
    session: fuel::kv_block_pool::SessionHandle,
    held: &mut Option<PagedDecodeSession>,
) -> Vec<f32> {
    model
        .forward_paged_step_persistent(
            token,
            pool,
            session,
            CAP_BLOCKS,
            PagedDecodePlan::PlanOnce,
            held,
        )
        .unwrap()
}

#[test]
fn base_and_adapter_sessions_interleaved_on_one_pool_match_their_solo_runs() {
    let base = base_model();
    let adapted = with_adapter(&base, ModelInstanceId::next());
    let want_base = replan_alone(&base);
    let want_adapted = replan_alone(&adapted);
    // Without this the comparison below could not tell the two models apart.
    // Token 0 has one position, so its attention weight is 1 whatever the query is.
    for i in 1..PROMPT.len() {
        assert_ne!(
            want_base[i], want_adapted[i],
            "the adapter changes token {i}"
        );
    }

    let mut pool = pool(&base.config);
    let (s_base, s_adapted) = (pool.core_mut().open(), pool.core_mut().open());
    let (mut held_base, mut held_adapted) = (None, None);
    for (i, &t) in PROMPT.iter().enumerate() {
        let got = plan_once_step(&base, t, &mut pool, s_base, &mut held_base);
        assert_eq!(got, want_base[i], "base session, token {i}");
        let got = plan_once_step(&adapted, t, &mut pool, s_adapted, &mut held_adapted);
        assert_eq!(got, want_adapted[i], "adapter session, token {i}");
    }
    for held in [held_base, held_adapted] {
        let realizes = held.expect("a held plan").realize_count();
        assert!(realizes >= PROMPT.len() - 1, "plan reused: {realizes}");
    }
}

/// Switching a session's weights while it holds a plan: a fresh instance id rebuilds the plan.
fn logits_after_switch(adapter_instance: impl Fn(&LlamaModel) -> ModelInstanceId) -> Vec<f32> {
    let base = base_model();
    let adapted = with_adapter(&base, adapter_instance(&base));
    let mut pool = pool(&base.config);
    let session = pool.core_mut().open();
    let mut held = None;
    plan_once_step(&base, PROMPT[0], &mut pool, session, &mut held);
    plan_once_step(&adapted, PROMPT[1], &mut pool, session, &mut held)
}

/// The same two steps without a held plan.
fn replanned_switch() -> Vec<f32> {
    let base = base_model();
    let adapted = with_adapter(&base, ModelInstanceId::next());
    let mut pool = pool(&base.config);
    let session = pool.core_mut().open();
    base.forward_paged_step(PROMPT[0], &mut pool, session)
        .unwrap();
    adapted
        .forward_paged_step(PROMPT[1], &mut pool, session)
        .unwrap()
}

#[test]
fn a_new_instance_id_drops_the_held_base_plan() {
    assert_eq!(
        logits_after_switch(|_| ModelInstanceId::next()),
        replanned_switch()
    );
}

/// Sibling: the hazard. An adapter set that keeps the base's instance id is served by the held
/// base plan, with no error. Whatever applies adapters must mint a new id.
#[test]
fn a_reused_instance_id_keeps_serving_the_base_plan() {
    assert_ne!(
        logits_after_switch(|b| b.weights.instance),
        replanned_switch()
    );
}
