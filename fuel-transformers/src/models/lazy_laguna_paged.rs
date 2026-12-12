// SPDX-License-Identifier: MIT OR Apache-2.0
//! Paged-storage decode for [`LagunaModel`]: K/V live in a shared
//! [`DeviceKvPool`], attention is `Op::PagedAttn`, and sliding layers bound it
//! by the model's window. The pool keeps every token for every layer.
//!
//! Each call builds and realizes one graph per session. Rows of a batched step
//! run one after another: expert routing is built for one row at a time.

use std::sync::Arc;

use fuel_dispatch::pipelined::StorageCache;
use fuel_ir::error::{Error, Result};
use fuel_ir::{DType, Shape};
use fuel_kv_pool::{PhysBlockId, SessionHandle};
use fuel_tensor::inference_context::{PagedDecodePlan, PagedDecodeSession};
use fuel_tensor::kv_block_pool_device::DeviceKvPool;
use fuel_tensor::lazy::Tensor;

use crate::models::lazy_laguna::{LagunaAttentionKind, LagunaModel, LagunaRope};
use crate::models::paged_step::{bind_pool_layer, reserve_paged_slots};

/// One row of a paged step: its token, where it lands, and its page table.
struct Row<'a> {
    token: u32,
    position: usize,
    write: (PhysBlockId, usize),
    block_table: &'a [u32],
    context_len: u32,
}

/// The tensors one rotary setting contributes to a step.
struct Rotary {
    cos: Tensor,
    sin: Tensor,
    dim: usize,
}

/// What every layer of one row's step reads.
struct StepInputs<'a> {
    pool: &'a DeviceKvPool,
    block_table: Tensor,
    context_lens: Tensor,
    write: (PhysBlockId, usize),
    full: Rotary,
    sliding: Rotary,
}

impl LagunaModel {
    /// Feed one token to `session` and return its logits.
    pub fn forward_paged_step(
        &self,
        token: u32,
        pool: &mut DeviceKvPool,
        session: SessionHandle,
    ) -> Result<Vec<f32>> {
        let mut rows = self.forward_paged_step_batched(&[token], pool, &[session])?;
        rows.pop()
            .ok_or_else(|| Error::Msg("LagunaModel: paged step returned no row".into()))
    }

    /// One token for each of `sessions`; one logits row per session, in order.
    /// Everything that can be rejected is rejected before any session moves.
    pub fn forward_paged_step_batched(
        &self,
        tokens: &[u32],
        pool: &mut DeviceKvPool,
        sessions: &[SessionHandle],
    ) -> Result<Vec<Vec<f32>>> {
        const WHO: &str = "LagunaModel::forward_paged_step_batched";
        if tokens.is_empty() || tokens.len() != sessions.len() {
            return Err(Error::Msg(format!(
                "{WHO}: {} tokens for {} sessions (need equal, >= 1)",
                tokens.len(),
                sessions.len(),
            )));
        }
        self.check_paged_step(tokens, pool)?;
        let reserved = reserve_paged_slots(WHO, pool, sessions)?;
        let width = reserved.pt.max_blocks;
        tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                self.run_paged_row(
                    pool,
                    &Row {
                        token,
                        position: reserved.positions[i],
                        write: reserved.writes[i],
                        block_table: &reserved.pt.block_table[i * width..(i + 1) * width],
                        context_len: reserved.pt.context_lens[i],
                    },
                )
            })
            .collect()
    }

    /// The paged scheduler's per-token entry. No graph is held yet, so both
    /// plans build the step afresh and `decode_session` is cleared.
    pub fn forward_paged_step_persistent(
        &self,
        token: u32,
        pool: &mut DeviceKvPool,
        session: SessionHandle,
        _max_blocks_cap: usize,
        _plan: PagedDecodePlan,
        decode_session: &mut Option<PagedDecodeSession>,
    ) -> Result<Vec<f32>> {
        *decode_session = None;
        self.forward_paged_step(token, pool, session)
    }

    fn check_paged_step(&self, tokens: &[u32], pool: &DeviceKvPool) -> Result<()> {
        let cfg = &self.config;
        cfg.validate()?;
        let err = |m: String| Err(Error::Msg(format!("LagunaModel paged step: {m}")));
        if self.weights.layers.len() != cfg.num_hidden_layers {
            return err(format!(
                "config has {} layers, weights have {}",
                cfg.num_hidden_layers,
                self.weights.layers.len(),
            ));
        }
        for rope in [&cfg.full_rope, &cfg.sliding_rope] {
            rope.frequencies(rope.rotary_dim(cfg.head_dim)?)?;
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= cfg.vocab_size) {
            return err(format!("token {t} out of range for {}", cfg.vocab_size));
        }
        if !matches!(pool.dtype(), DType::F32 | DType::BF16 | DType::F16) {
            return err(format!("unsupported pool dtype {:?}", pool.dtype()));
        }
        let g = pool.geometry();
        let want = (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim);
        if (g.n_layers, g.n_kv_heads, g.head_dim) != want {
            return err(format!(
                "pool geometry (layers, kv heads, head_dim) is {:?}, the model needs {want:?}",
                (g.n_layers, g.n_kv_heads, g.head_dim),
            ));
        }
        Ok(())
    }

    fn run_paged_row(&self, pool: &DeviceKvPool, row: &Row<'_>) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let device = pool.device().clone();
        let mut h = Tensor::embed_tokens(
            self.weights.token_embedding.clone(),
            cfg.vocab_size,
            cfg.hidden_size,
            &[row.token],
            &device,
        )?;
        let rotary = |rope: &LagunaRope| -> Result<Rotary> {
            let dim = rope.rotary_dim(cfg.head_dim)?;
            let (cos, sin) = rope.frequencies(dim)?.tables(row.position, 1);
            let shape = Shape::from_dims(&[1, dim]);
            Ok(Rotary {
                cos: h.const_f32_like(cos, shape.clone())?,
                sin: h.const_f32_like(sin, shape)?,
                dim,
            })
        };
        let step = StepInputs {
            pool,
            block_table: h.const_u32_like(
                row.block_table.to_vec(),
                Shape::from_dims(&[1, row.block_table.len()]),
            )?,
            context_lens: h.const_u32_like(vec![row.context_len], Shape::from_dims(&[1]))?,
            write: row.write,
            full: rotary(&cfg.full_rope)?,
            sliding: rotary(&cfg.sliding_rope)?,
        };
        let mut cache = StorageCache::new();
        for i in 0..cfg.num_hidden_layers {
            let k_ph = h.const_placeholder_like(pool.pool_shape().clone(), pool.dtype());
            let v_ph = h.const_placeholder_like(pool.pool_shape().clone(), pool.dtype());
            bind_pool_layer("LagunaModel paged step", pool, i, &k_ph, &v_ph, &mut cache)?;
            h = self.apply_paged_layer(i, &h, (&k_ph, &v_ph), &step)?;
        }
        let normed =
            h.rms_norm_affine(Arc::clone(&self.weights.final_norm_gain), cfg.rms_norm_eps)?;
        let logits = self
            .weights
            .output
            .apply_linear(&normed, cfg.hidden_size, cfg.vocab_size)?
            .reshape(Shape::from_dims(&[cfg.vocab_size]))?
            .to_dtype(DType::F32)?;
        fuel_tensor::pipelined_bridge::realize_one_as_with_initial::<f32>(
            logits.graph_tensor().graph(),
            logits.graph_tensor().id(),
            &device,
            cache,
        )
    }

    fn apply_paged_layer(
        &self,
        i: usize,
        x: &Tensor,
        (k_ph, v_ph): (&Tensor, &Tensor),
        step: &StepInputs<'_>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let layer = &self.weights.layers[i];
        let heads = cfg.attention_heads[i];
        let (hidden, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let (rope, window) = match cfg.attention_kinds[i] {
            LagunaAttentionKind::Full => (&step.full, None),
            LagunaAttentionKind::Sliding => (&step.sliding, cfg.sliding_window),
        };
        // The pool may hold f16 or bf16; rotation and the FFN stay in f32.
        let stored = step.pool.dtype();
        let normed = x.rms_norm_affine(layer.attn_norm_gain.clone(), cfg.rms_norm_eps)?;
        let q = layer
            .attn_q
            .apply_linear(&normed, hidden, heads * d)?
            .split_heads(heads, d)?
            .rms_norm_affine(layer.q_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(&rope.cos, &rope.sin, rope.dim)?
            .to_dtype(stored)?;
        let k = layer
            .attn_k
            .apply_linear(&normed, hidden, kv * d)?
            .split_heads(kv, d)?
            .rms_norm_affine(layer.k_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(&rope.cos, &rope.sin, rope.dim)?
            .to_dtype(stored)?;
        let v = layer
            .attn_v
            .apply_linear(&normed, hidden, kv * d)?
            .split_heads(kv, d)?
            .to_dtype(stored)?;
        let attended = step
            .pool
            .build_decode_attn_windowed(
                k_ph,
                v_ph,
                &q,
                &k,
                &v,
                &step.block_table,
                &step.context_lens,
                &[step.write],
                (1.0 / (d as f64).sqrt()) as f32,
                window,
            )?
            .to_dtype(x.dtype())?;
        let h = x.add(&self.gate_and_project(&normed, layer, heads, attended)?)?;

        let normed = h.rms_norm_affine(layer.ffn_norm_gain.clone(), cfg.rms_norm_eps)?;
        h.add(&self.feed_forward(i, &normed)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lazy_laguna::LagunaConfig;
    use crate::models::lazy_laguna::tests::{
        PER_HEAD, TOKENS, TOL, model, quantized_pair, tiny_json, worst,
    };
    use fuel_tensor::Device;

    fn tiny() -> LagunaModel {
        model(
            LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap(),
            0.0,
        )
    }

    /// Blocks of two tokens, so the window (3) and the prompt both cross
    /// block boundaries.
    fn pool(m: &LagunaModel) -> DeviceKvPool {
        let cfg = &m.config;
        let geometry = fuel_kv_pool::KvGeometry {
            n_layers: cfg.num_hidden_layers,
            num_blocks: 16,
            block_size: 2,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            elem_size: 4,
        };
        DeviceKvPool::new(geometry, DType::F32, &Device::cpu()).unwrap()
    }

    /// The worst difference between `rows[i]`, the logits after `TOKENS[i]`,
    /// and the full forward pass of `m`.
    fn against_forward(m: &LagunaModel, rows: &[Vec<f32>]) -> f32 {
        let all = m.forward(&TOKENS).unwrap().realize_f32();
        let vocab = m.config.vocab_size;
        assert_eq!(rows.len(), TOKENS.len());
        rows.iter()
            .enumerate()
            .map(|(i, row)| worst(row, &all[i * vocab..(i + 1) * vocab]))
            .fold(0.0, f32::max)
    }

    fn decode(m: &LagunaModel) -> Vec<Vec<f32>> {
        let mut pool = pool(m);
        let session = pool.core_mut().open();
        TOKENS
            .iter()
            .map(|&t| m.forward_paged_step(t, &mut pool, session).unwrap())
            .collect()
    }

    #[test]
    fn paged_decode_matches_the_full_forward() {
        let m = tiny();
        let d = against_forward(&m, &decode(&m));
        println!("paged decode: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    #[test]
    fn paged_decode_matches_with_stacked_experts() {
        let (_, stacked) = quantized_pair();
        let d = against_forward(&stacked, &decode(&stacked));
        println!("paged decode, stacked experts: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The comparison can see the window and the two rotary settings.
    #[test]
    fn paged_comparison_notices_the_window_and_the_two_ropes() {
        type Mutation = fn(&mut LagunaConfig);
        let cases: [(&str, Mutation); 2] = [
            ("window off by one", |c| c.sliding_window = Some(4)),
            ("one rope for both kinds", |c| {
                c.sliding_rope = c.full_rope.clone();
            }),
        ];
        let right = tiny();
        for (name, mutate) in cases {
            let mut wrong = right.clone();
            mutate(&mut wrong.config);
            let d = against_forward(&right, &decode(&wrong));
            println!("{name}: worst difference {d:e}");
            assert!(d > 10.0 * TOL, "{name} moved the logits by only {d:e}");
        }
    }

    /// Two sessions at different positions in one call each get their own
    /// history.
    #[test]
    fn batched_paged_rows_keep_to_their_own_sessions() {
        let m = tiny();
        let mut pool = pool(&m);
        let (a, b) = (pool.core_mut().open(), pool.core_mut().open());
        for &t in &TOKENS[..3] {
            m.forward_paged_step(t, &mut pool, a).unwrap();
        }
        let rows = m
            .forward_paged_step_batched(&[TOKENS[3], TOKENS[0]], &mut pool, &[a, b])
            .unwrap();
        let all = m.forward(&TOKENS).unwrap().realize_f32();
        let vocab = m.config.vocab_size;
        assert!(worst(&rows[0], &all[3 * vocab..4 * vocab]) < TOL);
        assert!(worst(&rows[1], &all[..vocab]) < TOL);
    }

    #[test]
    fn a_refused_paged_step_leaves_the_session_where_it_was() {
        let m = tiny();
        let mut pool = pool(&m);
        let session = pool.core_mut().open();
        m.forward_paged_step(TOKENS[0], &mut pool, session).unwrap();
        let out_of_range = m.config.vocab_size as u32;
        assert!(
            m.forward_paged_step(out_of_range, &mut pool, session)
                .is_err()
        );
        assert_eq!(pool.core().filled_tokens(session), Some(1));
    }
}
