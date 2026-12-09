// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 152: adapter views on the paged scheduler. The reference for every session is
//! a scheduler holding that model alone. Fixture as in `lora_per_session_plan.rs`.

use std::sync::Arc;

use fuel::Device;
use fuel::decode_shape::ModelInstanceId;
use fuel::lazy::{LayerWeights, SamplingStrategy};
use fuel_inference::multi_session::{
    AdapterId, KvBudget, PagedSessionScheduler, ReuseTag, SessionId,
};
use fuel_ir::DType;
use fuel_model_llama::{LlamaConfig, LlamaModel, LlamaWeights};

const PROMPT: [u32; 6] = [1, 2, 3, 4, 5, 6];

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
        layer.attn_q = layer.attn_q.clone().with_lora(a, b, rank, 20.0, dim, dim);
    }
    model
}

const STEPS: usize = 6;
const X: AdapterId = AdapterId(7);

type Sched<'m> = PagedSessionScheduler<'m, LlamaModel>;

fn scheduler(base: &LlamaModel) -> Sched<'_> {
    let budget = KvBudget {
        num_blocks: 32,
        block_size: 4,
    };
    Sched::new(base, budget, DType::F32, &Device::cpu()).unwrap()
}

fn add(s: &mut Sched<'_>) -> SessionId {
    let id = s
        .add_session(&PROMPT, SamplingStrategy::Greedy, None, STEPS)
        .unwrap();
    s.capture_logits(id).unwrap();
    id
}

fn run(s: &mut Sched<'_>, batched: bool) -> bool {
    let mut used_batch = false;
    for _ in 0..STEPS {
        let report = if batched { s.step_batched(8) } else { s.step() };
        assert!(report.errored.is_empty(), "{:?}", report.errored);
        used_batch |= report.used_batched_arm;
    }
    used_batch
}

fn alone(model: &LlamaModel) -> Vec<Vec<f32>> {
    let mut s = scheduler(model);
    let id = add(&mut s);
    run(&mut s, false);
    s.take_captured_logits(id).unwrap()
}

fn close(got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), STEPS);
    assert_eq!(want.len(), STEPS);
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        for (a, b) in g.iter().zip(w) {
            assert!((a - b).abs() < 1e-5, "step {step}: {a} vs {b}");
        }
    }
}

fn models() -> (LlamaModel, Arc<LlamaModel>) {
    let base = base_model();
    let view = Arc::new(with_adapter(&base, ModelInstanceId::next()));
    (base, view)
}

/// Two base and two adapter sessions at the same positions in one scheduler.
fn mixed(batched: bool) {
    let (base, view) = models();
    let (want_base, want_x) = (alone(&base), alone(&view));
    assert!(
        want_base
            .iter()
            .flatten()
            .zip(want_x.iter().flatten())
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "the adapter must move the logits"
    );
    let mut s = scheduler(&base);
    s.load_adapter(X, view.clone()).unwrap();
    let ids: Vec<SessionId> = (0..4).map(|_| add(&mut s)).collect();
    s.set_session_adapter(ids[1], X).unwrap();
    s.set_session_adapter(ids[3], X).unwrap();
    assert_eq!(run(&mut s, batched), batched);
    for (i, id) in ids.into_iter().enumerate() {
        let got = s.take_captured_logits(id).unwrap();
        close(&got, if i % 2 == 1 { &want_x } else { &want_base });
    }
}

#[test]
fn serial_steps_serve_each_session_with_its_own_view() {
    mixed(false);
}

#[test]
fn batched_steps_group_by_view() {
    mixed(true);
}

#[test]
fn unload_keeps_live_sessions_and_refuses_new_ones() {
    let (base, view) = models();
    let want_x = alone(&view);
    let weak = Arc::downgrade(&view);
    let mut s = scheduler(&base);
    s.load_adapter(X, view.clone()).unwrap();
    let id = add(&mut s);
    s.set_session_adapter(id, X).unwrap();
    s.unload_adapter(X).unwrap();
    assert!(s.unload_adapter(X).is_err());
    assert!(s.load_adapter(X, view).is_err(), "ids are single-use");

    let late = add(&mut s);
    assert!(s.set_session_adapter(late, X).is_err());
    let tag = ReuseTag {
        adapter: Some(X),
        salt: Vec::new(),
    };
    let free = s.kv_free_blocks();
    assert!(
        s.add_session_reusing_cached(&tag, &PROMPT, SamplingStrategy::Greedy, None, STEPS)
            .is_err()
    );
    assert_eq!((s.session_count(), s.kv_free_blocks()), (2, free));

    run(&mut s, false);
    close(&s.take_captured_logits(id).unwrap(), &want_x);
    assert!(weak.upgrade().is_some());
    s.reap_finished();
    assert!(
        weak.upgrade().is_none(),
        "the view is dropped with its last session"
    );
}

#[test]
fn a_tagged_admission_and_its_fork_run_on_the_view() {
    let (base, view) = models();
    let want_x = alone(&view);
    let mut s = scheduler(&base);
    s.load_adapter(X, view).unwrap();
    let tag = ReuseTag {
        adapter: Some(X),
        salt: Vec::new(),
    };
    let id = s
        .add_session_reusing_cached(&tag, &PROMPT, SamplingStrategy::Greedy, None, STEPS)
        .unwrap();
    s.capture_logits(id).unwrap();
    s.step();
    assert!(s.set_session_adapter(id, X).is_err(), "it has stepped");
    // The first step prefills and then decodes once, so two tokens exist.
    let done = s.session_new_tokens(id).unwrap().len();
    assert_eq!(done, 2);
    let fork = s.fork_session(id, &[], STEPS - done).unwrap();
    s.capture_logits(fork).unwrap();
    for _ in 1..STEPS {
        assert!(s.step().errored.is_empty());
    }
    close(&s.take_captured_logits(id).unwrap(), &want_x);
    let got = s.take_captured_logits(fork).unwrap();
    for (a, b) in got.iter().flatten().zip(want_x[done..].iter().flatten()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    assert_eq!(got.len(), STEPS - done);
}

/// An id that tagged an admission before being loaded had its K/V computed by the base model,
/// so loading it later would splice that K/V into the adapter's sessions.
#[test]
fn an_id_that_tagged_a_base_session_cannot_be_loaded_later() {
    let (base, view) = models();
    let mut s = scheduler(&base);
    let tag = ReuseTag {
        adapter: Some(X),
        salt: Vec::new(),
    };
    s.add_session_reusing_cached(&tag, &PROMPT, SamplingStrategy::Greedy, None, STEPS)
        .unwrap();
    let err = s.load_adapter(X, view.clone()).unwrap_err();
    assert!(err.to_string().contains("already used"), "{err}");
    // Control: an id that tagged nothing still loads.
    s.load_adapter(AdapterId(8), view).unwrap();
}
