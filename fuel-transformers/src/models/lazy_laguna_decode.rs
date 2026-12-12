// SPDX-License-Identifier: MIT OR Apache-2.0
//! KV-cache decode for [`LagunaModel`], on the shared persistent-decode path.
//!
//! The two layer kinds differ in attention mask (dense or sliding window) and
//! in rotary tables (frequencies and rotated width), so the model declares a
//! two-variant [`MaskPlan`] and [`RopePlan`]. Query head counts vary by layer
//! and never reach the cache: it holds keys and values only.

use std::sync::Arc;

use fuel_ir::DType;
use fuel_ir::error::{Error, Result};
use fuel_tensor::Device;
use fuel_tensor::decode_shape::ShapeKeyHasher;
use fuel_tensor::inference_context::{DecodeSession, DecodeTokenData, InferenceContext, KvCache};
use fuel_tensor::lazy::Tensor;
use fuel_tensor::persistent_decode::{
    self, DecodeBackbone, DecodeDims, DecodeLayerInputs, MaskPlan, PersistentDecodeModel, RopePlan,
    RopeVariant,
};

use crate::models::lazy_laguna::{LagunaAttentionKind, LagunaModel, LagunaRope};

impl LagunaModel {
    /// Logits of the last of `tokens`, appending them to `cache`. Builds the
    /// graph afresh each call.
    pub fn forward_with_kv_context(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        ctx: &mut InferenceContext,
    ) -> Result<Vec<f32>> {
        self.check_decodable()?;
        persistent_decode::forward_with_kv_context(self, tokens, cache, ctx, false, None)
    }

    /// As [`Self::forward_with_kv_context`], but a one-token step reuses the
    /// graph held in `session`.
    pub fn forward_with_kv_context_persistent(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        ctx: &mut InferenceContext,
        session: &mut Option<DecodeSession>,
    ) -> Result<Vec<f32>> {
        self.check_decodable()?;
        persistent_decode::forward_with_kv_context_persistent(
            self, tokens, cache, ctx, session, None,
        )
    }

    /// Persistent decode with the session owned by the `InferenceContext`.
    pub fn forward_decode_step(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        ctx: &mut InferenceContext,
    ) -> Result<Vec<f32>> {
        let mut session = ctx.take_decode_session();
        let out = self.forward_with_kv_context_persistent(tokens, cache, ctx, &mut session);
        ctx.put_decode_session(session);
        out
    }

    fn check_decodable(&self) -> Result<()> {
        let cfg = &self.config;
        cfg.validate()?;
        if self.weights.layers.len() != cfg.num_hidden_layers {
            return Err(Error::Msg(format!(
                "LagunaModel: config has {} layers, weights have {}",
                cfg.num_hidden_layers,
                self.weights.layers.len(),
            )));
        }
        for rope in [&cfg.full_rope, &cfg.sliding_rope] {
            rope_variant(rope, cfg.head_dim)?;
        }
        Ok(())
    }

    fn rope_of(&self, kind: LagunaAttentionKind) -> &LagunaRope {
        match kind {
            LagunaAttentionKind::Full => &self.config.full_rope,
            LagunaAttentionKind::Sliding => &self.config.sliding_rope,
        }
    }
}

fn rope_variant(rope: &LagunaRope, head_dim: usize) -> Result<RopeVariant> {
    let f = rope.frequencies(rope.rotary_dim(head_dim)?)?;
    Ok(RopeVariant {
        inv_freq: f.inv_freq,
        attention_factor: f.attention_factor,
    })
}

impl PersistentDecodeModel for LagunaModel {
    fn decode_n_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn build_decode_token_data(
        &self,
        device: &Device,
        cached_len: usize,
        tokens: &[u32],
        session: &DecodeSession,
        cache: &KvCache,
        rope_inv_freq: Option<&[f64]>,
    ) -> Result<DecodeTokenData> {
        let host = persistent_decode::compute_decode_token_host(
            self,
            cached_len,
            tokens,
            session.max_seq_len(),
            rope_inv_freq,
        );
        persistent_decode::upload_decode_token_data(
            device,
            &host,
            cache.dtype.unwrap_or(DType::F32),
            session.offset_node().is_some().then_some(cached_len),
        )
    }
}

impl DecodeBackbone for LagunaModel {
    fn decode_family(&self) -> &'static str {
        "LagunaModel"
    }

    fn decode_dims(&self) -> DecodeDims {
        let cfg = &self.config;
        let width = |rope: &LagunaRope| rope.rotary_dim(cfg.head_dim).unwrap_or(cfg.head_dim);
        DecodeDims {
            n_layers: cfg.num_hidden_layers,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            rope_width: width(&cfg.full_rope).max(width(&cfg.sliding_rope)),
            embed_scale: None,
        }
    }

    fn decode_shape_key(&self) -> u64 {
        let cfg = &self.config;
        let mut h = ShapeKeyHasher::new();
        h.mix_str("laguna").mix_instance(self.weights.instance);
        for n in [
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            cfg.shared_expert_intermediate_size,
            cfg.decoder_sparse_step,
        ] {
            h.mix_u64(n as u64);
        }
        for (i, &heads) in cfg.attention_heads.iter().enumerate() {
            h.mix_u64(heads as u64)
                .mix_u64(u64::from(cfg.layer_uses_moe(i)));
        }
        h.mix_u64(cfg.gating as u64)
            .mix_u64(u64::from(cfg.norm_topk_prob))
            .mix_f64(cfg.rms_norm_eps)
            .mix_f64(cfg.moe_routed_scaling_factor)
            .mix_f64(cfg.moe_router_logit_softcapping);
        for rope in [&cfg.full_rope, &cfg.sliding_rope] {
            // The rotated width shapes the slices in the graph.
            h.mix_f64(rope.partial_rotary_factor);
        }
        self.decode_mask_plan().mix_into(&mut h);
        self.decode_rope_plan().mix_into(&mut h);
        h.finish()
    }

    fn decode_mask_plan(&self) -> MaskPlan {
        let cfg = &self.config;
        match cfg.sliding_window {
            Some(w) => MaskPlan::per_layer_window(cfg.num_hidden_layers, w, |i| {
                cfg.attention_kinds.get(i) == Some(&LagunaAttentionKind::Sliding)
            }),
            None => MaskPlan::dense(cfg.num_hidden_layers),
        }
    }

    /// Variant 0 is the full-attention rotary setting, variant 1 the sliding
    /// one. A config whose rotary settings do not resolve gets a plan covering
    /// no layers, which the graph build refuses.
    fn decode_rope_plan(&self) -> RopePlan {
        let cfg = &self.config;
        let per_layer = cfg
            .attention_kinds
            .iter()
            .map(|k| usize::from(*k == LagunaAttentionKind::Sliding))
            .collect();
        rope_variant(&cfg.full_rope, cfg.head_dim)
            .and_then(|full| {
                let sliding = rope_variant(&cfg.sliding_rope, cfg.head_dim)?;
                RopePlan::from_frequencies(vec![full, sliding], per_layer)
            })
            .unwrap_or_else(|_| RopePlan::single(0.0, 0))
    }

    fn decode_token_embedding(&self) -> Arc<[f32]> {
        self.weights.token_embedding.clone()
    }

    fn decode_apply_layer(
        &self,
        layer_idx: usize,
        inputs: &DecodeLayerInputs<'_>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let layer = &self.weights.layers[layer_idx];
        let heads = cfg.attention_heads[layer_idx];
        let (hidden, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let x = inputs.x;
        let dims = x.shape();
        let (batch, seq) = (dims.dims()[0], dims.dims()[1]);
        let act_dtype = x.dtype();
        let normed = x.rms_norm_affine(layer.attn_norm_gain.clone(), cfg.rms_norm_eps)?;

        let rotary_dim = self.rope_of(cfg.attention_kinds[layer_idx]).rotary_dim(d)?;
        let table_width = self.decode_dims().rope_width;
        let narrow = |t: &Tensor| -> Result<Tensor> {
            if rotary_dim == table_width {
                Ok(t.clone())
            } else {
                t.slice(1_usize, 0, rotary_dim)
            }
        };
        let (cos, sin) = (narrow(inputs.rope_cos)?, narrow(inputs.rope_sin)?);
        // RoPE runs in f32; the casts are no-ops under an f32 cache.
        let rotate = |t: Tensor| -> Result<Tensor> {
            t.to_dtype(DType::F32)?
                .rope_partial(&cos, &sin, rotary_dim)?
                .to_dtype(act_dtype)
        };

        let q = rotate(
            layer
                .attn_q
                .apply_linear(&normed, hidden, heads * d)?
                .split_heads(heads, d)?
                .rms_norm_affine(layer.q_norm_gain.clone(), cfg.rms_norm_eps)?,
        )?;
        let k = rotate(
            layer
                .attn_k
                .apply_linear(&normed, hidden, kv * d)?
                .split_heads(kv, d)?
                .rms_norm_affine(layer.k_norm_gain.clone(), cfg.rms_norm_eps)?,
        )?;
        let v = layer
            .attn_v
            .apply_linear(&normed, hidden, kv * d)?
            .split_heads(kv, d)?;

        // Write this step's keys and values at the cache's current length.
        let ranges = vec![(0, batch), (0, kv), (0, seq), (0, d)];
        let (all_k, all_v) = match inputs.offset {
            Some(off) => (
                inputs
                    .k_cache
                    .write_slice_doff(&k, off, 2, ranges.clone())?,
                inputs.v_cache.write_slice_doff(&v, off, 2, ranges)?,
            ),
            None => {
                let off = fuel_ir::DynScalar::Sym(inputs.cached_len_sym);
                (
                    inputs.k_cache.write_slice_dyn(&k, ranges.clone(), 2, off)?,
                    inputs.v_cache.write_slice_dyn(&v, ranges, 2, off)?,
                )
            }
        };

        let all_k = all_k.repeat_interleave(1_usize, heads / kv)?;
        let all_v = all_v.repeat_interleave(1_usize, heads / kv)?;
        let attended = q
            .matmul(&all_k.transpose()?)?
            .mul_scalar(1.0 / (d as f64).sqrt())
            .broadcast_add(inputs.mask)?
            .softmax_last_dim()?
            .matmul(&all_v)?;
        let h = x.add(&self.gate_and_project(&normed, layer, heads, attended)?)?;

        let normed = h.rms_norm_affine(layer.ffn_norm_gain.clone(), cfg.rms_norm_eps)?;
        h.add(&self.feed_forward(layer_idx, &normed)?)
    }

    fn decode_final_norm_and_head(&self, h: &Tensor) -> Result<Tensor> {
        let cfg = &self.config;
        let normed = h.rms_norm_affine(self.weights.final_norm_gain.clone(), cfg.rms_norm_eps)?;
        self.weights
            .output
            .apply_linear(&normed, cfg.hidden_size, cfg.vocab_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lazy_laguna::LagunaConfig;
    use crate::models::lazy_laguna::tests::{
        PER_HEAD, TOKENS, TOL, model, quantized_pair, tiny_json, worst,
    };

    fn tiny() -> LagunaModel {
        model(
            LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap(),
            0.0,
        )
    }

    fn cache(m: &LagunaModel) -> KvCache {
        let cfg = &m.config;
        KvCache::with_capacity(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            TOKENS.len() + 2,
            DType::F32,
            &Device::cpu(),
        )
        .unwrap()
    }

    /// Prefill `prompt` tokens, then one token at a time to the end of
    /// [`TOKENS`]; the logits after the prefill and after every step.
    fn decode(m: &LagunaModel, prompt: usize, persistent: bool) -> Vec<Vec<f32>> {
        let mut cache = cache(m);
        let mut ctx = InferenceContext::new(Device::cpu());
        let mut out = vec![
            m.forward_with_kv_context(&TOKENS[..prompt], &mut cache, &mut ctx)
                .unwrap(),
        ];
        for t in &TOKENS[prompt..] {
            let step = std::slice::from_ref(t);
            out.push(if persistent {
                m.forward_decode_step(step, &mut cache, &mut ctx).unwrap()
            } else {
                m.forward_with_kv_context(step, &mut cache, &mut ctx)
                    .unwrap()
            });
        }
        out
    }

    /// The worst difference between decoding and the full forward pass, over
    /// the same positions.
    fn against_prefill(m: &LagunaModel, got: &[Vec<f32>], prompt: usize) -> f32 {
        let all = m.forward(&TOKENS).unwrap().realize_f32();
        let vocab = m.config.vocab_size;
        assert_eq!(got.len(), TOKENS.len() - prompt + 1);
        got.iter()
            .enumerate()
            .map(|(i, row)| {
                let pos = prompt - 1 + i;
                worst(row, &all[pos * vocab..(pos + 1) * vocab])
            })
            .fold(0.0, f32::max)
    }

    /// The prompt ends inside the sliding window (3) and decoding runs well
    /// past it, on both layer kinds.
    #[test]
    fn rebuilding_decode_matches_the_full_forward() {
        let m = tiny();
        let d = against_prefill(&m, &decode(&m, 2, false), 2);
        println!("rebuilding decode: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    #[test]
    fn held_graph_decode_matches_the_full_forward() {
        let m = tiny();
        let d = against_prefill(&m, &decode(&m, 2, true), 2);
        println!("held-graph decode: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The expert choice is data-dependent, so a held graph has to re-select
    /// each step.
    #[test]
    fn held_graph_decode_matches_with_stacked_experts() {
        let (_, stacked) = quantized_pair();
        let d = against_prefill(&stacked, &decode(&stacked, 2, true), 2);
        println!("held-graph decode, stacked experts: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The comparison can see the two per-layer-kind settings decode has to
    /// carry: decode with one changed, against the unchanged forward pass.
    #[test]
    fn decode_comparison_notices_the_window_and_the_two_ropes() {
        type Mutation = fn(&mut LagunaConfig);
        let cases: [(&str, Mutation); 3] = [
            ("window off by one", |c| c.sliding_window = Some(4)),
            ("one rope for both kinds", |c| {
                c.sliding_rope = c.full_rope.clone();
            }),
            ("whole-head full rotary", |c| {
                c.full_rope.partial_rotary_factor = 1.0;
            }),
        ];
        let right = tiny();
        for (name, mutate) in cases {
            let mut wrong = right.clone();
            mutate(&mut wrong.config);
            let d = against_prefill(&right, &decode(&wrong, 2, true), 2);
            println!("{name}: worst difference {d:e}");
            assert!(d > 10.0 * TOL, "{name} moved the logits by only {d:e}");
        }
    }

    #[test]
    fn decode_of_a_model_missing_a_layer_is_an_error() {
        let mut m = tiny();
        m.weights.layers.pop();
        let mut cache = cache(&m);
        let mut ctx = InferenceContext::new(Device::cpu());
        assert!(
            m.forward_decode_step(&TOKENS[..1], &mut cache, &mut ctx)
                .is_err()
        );
    }
}
