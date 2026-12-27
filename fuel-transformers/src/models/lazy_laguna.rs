// SPDX-License-Identifier: MIT OR Apache-2.0
//! Laguna (Poolside's mixture-of-experts decoder) on the lazy-graph API.
//! ROADMAP row 178.
//!
//! The structure follows `modeling_laguna.py` and `configuration_laguna.py`
//! of `poolside/Laguna-XS-2.1` (Apache License 2.0 file headers; credited in
//! `THIRD-PARTY-NOTICES.md`).
//!
//! What differs from the other MoE decoders here:
//! - the query head count is per layer, over one shared key/value head count;
//! - full-attention and sliding-window layers use different rotary settings
//!   (YaRN over part of each head on the former);
//! - the attention output is multiplied by `softplus(g_proj(x))`;
//! - the router scores experts with a sigmoid, keeps the top k, and adds a
//!   shared expert.
//!
//! Experts held as quantized stacks ([`LagunaExperts::Stacked`], what the GGUF
//! loader builds for Q4_K and Q6_K) run only for the tokens that selected them
//! (ROADMAP row 180); experts held separately are all evaluated and the
//! unselected ones get weight zero.
//!
//! [`LagunaModel::forward`] recomputes the whole prefix;
//! [`LagunaModel::forward_decode_step`] decodes against a KV cache.

use fuel_backend_contract::{HostWords, SharedHostArray};
use std::sync::Arc;

use fuel_ir::Shape;
use fuel_ir::error::{Error, Result};
use fuel_tensor::Device;
use fuel_tensor::lazy::{Tensor, WeightStorage};

use crate::models::lazy_qwen3_5_gdn::softplus;
use crate::models::rope_yarn::{RopeFrequencies, YarnRopeParams, yarn_rope_frequencies};

/// Which attention pattern a layer uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LagunaAttentionKind {
    Full,
    Sliding,
}

/// The attention output gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LagunaGating {
    None,
    /// One gate per head, applied to every feature of that head.
    PerHead,
    /// One gate per `(head, feature)`.
    PerElement,
}

/// Rotary settings of one attention kind.
#[derive(Debug, Clone, PartialEq)]
pub struct LagunaRope {
    pub scaling: LagunaRopeScaling,
    /// Fraction of each head that is rotated; the rest passes through.
    pub partial_rotary_factor: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LagunaRopeScaling {
    Default { rope_theta: f64 },
    Yarn(YarnRopeParams),
}

impl LagunaRope {
    /// Number of rotated features of a head of `head_dim`.
    pub(crate) fn rotary_dim(&self, head_dim: usize) -> Result<usize> {
        let dim = (head_dim as f64 * self.partial_rotary_factor) as usize;
        if dim == 0 || dim > head_dim || !dim.is_multiple_of(2) {
            return Err(Error::Msg(format!(
                "Laguna rope: partial_rotary_factor {} of head_dim {head_dim} gives {dim} \
                 rotated features; need an even number in 2..=head_dim",
                self.partial_rotary_factor,
            )));
        }
        Ok(dim)
    }

    pub(crate) fn frequencies(&self, rotary_dim: usize) -> Result<RopeFrequencies> {
        match &self.scaling {
            LagunaRopeScaling::Default { rope_theta } => Ok(RopeFrequencies {
                inv_freq: (0..rotary_dim / 2)
                    .map(|i| rope_theta.powf(-((2 * i) as f64) / rotary_dim as f64))
                    .collect(),
                attention_factor: 1.0,
            }),
            LagunaRopeScaling::Yarn(p) => yarn_rope_frequencies(p, rotary_dim),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LagunaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Width of the dense MLP of the non-MoE layers.
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    /// Query head count of each layer.
    pub attention_heads: Vec<usize>,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub gating: LagunaGating,
    /// Attention kind of each layer.
    pub attention_kinds: Vec<LagunaAttentionKind>,
    /// Positions a sliding layer attends to, itself included.
    pub sliding_window: Option<usize>,
    pub full_rope: LagunaRope,
    pub sliding_rope: LagunaRope,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub moe_routed_scaling_factor: f64,
    /// `c` of `c * tanh(logit / c)`; `0` disables it.
    pub moe_router_logit_softcapping: f64,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
}

impl LagunaConfig {
    pub fn layer_uses_moe(&self, layer_idx: usize) -> bool {
        !self.mlp_only_layers.contains(&layer_idx)
            && self.num_experts > 0
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step)
    }

    /// Parse a HuggingFace `config.json`. Absent keys take the defaults of
    /// the reference `LagunaConfig`. Settings this port does not implement
    /// are errors, not ignored.
    pub fn from_hf_json_str(json: &str) -> Result<Self> {
        let raw: Raw = serde_json::from_str(json)
            .map_err(|e| Error::Msg(format!("parsing Laguna config.json: {e}")))?;
        raw.resolve()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::Msg(format!("Laguna config: {what}")));
        let n = self.num_hidden_layers;
        if self.attention_heads.len() != n || self.attention_kinds.len() != n {
            return bad(format!(
                "{n} layers, but {} head counts and {} layer types",
                self.attention_heads.len(),
                self.attention_kinds.len(),
            ));
        }
        let kv = self.num_key_value_heads;
        if kv == 0 || self.head_dim == 0 {
            return bad("num_key_value_heads and head_dim must be non-zero".into());
        }
        if let Some(h) = self
            .attention_heads
            .iter()
            .find(|&&h| h == 0 || !h.is_multiple_of(kv))
        {
            return bad(format!(
                "head count {h} is not a multiple of num_key_value_heads {kv}"
            ));
        }
        if self.decoder_sparse_step == 0 {
            return bad("decoder_sparse_step must be non-zero".into());
        }
        if self.attention_kinds.contains(&LagunaAttentionKind::Sliding)
            && !matches!(self.sliding_window, Some(w) if w > 0)
        {
            return bad("a sliding_attention layer needs a non-zero sliding_window".into());
        }
        if self.num_experts > 0
            && (self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts)
        {
            return bad(format!(
                "num_experts_per_tok {} must be in 1..={}",
                self.num_experts_per_tok, self.num_experts,
            ));
        }
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct Raw {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    num_attention_heads_per_layer: Option<Vec<usize>>,
    #[serde(default)]
    rms_norm_eps: Option<f64>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    gating: Option<serde_json::Value>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    swa_rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    swa_attention_sink_enabled: bool,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    norm_topk_prob: Option<bool>,
    #[serde(default)]
    decoder_sparse_step: Option<usize>,
    #[serde(default)]
    mlp_only_layers: Option<Vec<usize>>,
    #[serde(default)]
    moe_routed_scaling_factor: Option<f64>,
    #[serde(default)]
    moe_apply_router_weight_on_input: bool,
    #[serde(default)]
    moe_router_logit_softcapping: Option<f64>,
}

impl Raw {
    fn resolve(self) -> Result<LagunaConfig> {
        let unsupported = |what: &str| {
            Err(Error::Msg(format!(
                "Laguna config: {what} is not supported"
            )))
        };
        if let Some(act) = self.hidden_act.as_deref()
            && act != "silu"
        {
            return unsupported(&format!("hidden_act {act:?}"));
        }
        if self.swa_attention_sink_enabled {
            return unsupported("swa_attention_sink_enabled");
        }
        if self.moe_apply_router_weight_on_input {
            return unsupported("moe_apply_router_weight_on_input");
        }

        let gating = match &self.gating {
            None | Some(serde_json::Value::Bool(true)) => LagunaGating::PerElement,
            Some(serde_json::Value::Bool(false)) => LagunaGating::None,
            Some(serde_json::Value::String(s)) if s == "per-element" => LagunaGating::PerElement,
            Some(serde_json::Value::String(s)) if s == "per-head" => LagunaGating::PerHead,
            Some(other) => return unsupported(&format!("gating {other}")),
        };

        let n = self.num_hidden_layers;
        let attention_kinds = match &self.layer_types {
            None => vec![LagunaAttentionKind::Full; n],
            Some(types) => types
                .iter()
                .map(|t| match t.as_str() {
                    "full_attention" => Ok(LagunaAttentionKind::Full),
                    "sliding_attention" => Ok(LagunaAttentionKind::Sliding),
                    other => Err(Error::Msg(format!(
                        "Laguna config: layer type {other:?} is not supported"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?,
        };

        // `rope_parameters` is either one block or one block per layer type.
        let rope = self.rope_parameters.as_ref();
        let full_block = rope.and_then(|r| r.get("full_attention")).or(rope);
        let sliding_block = self
            .swa_rope_parameters
            .as_ref()
            .or_else(|| rope.and_then(|r| r.get("sliding_attention")));
        let full_rope = parse_rope(full_block, self.partial_rotary_factor)?;
        let sliding_rope = match sliding_block {
            Some(b) => parse_rope(Some(b), self.partial_rotary_factor)?,
            None => full_rope.clone(),
        };

        let cfg = LagunaConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: n,
            attention_heads: self
                .num_attention_heads_per_layer
                .unwrap_or_else(|| vec![self.num_attention_heads; n]),
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rms_norm_eps: self.rms_norm_eps.unwrap_or(1e-6),
            gating,
            attention_kinds,
            sliding_window: self.sliding_window,
            full_rope,
            sliding_rope,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            moe_intermediate_size: self.moe_intermediate_size,
            shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
            moe_routed_scaling_factor: self.moe_routed_scaling_factor.unwrap_or(1.0),
            moe_router_logit_softcapping: self.moe_router_logit_softcapping.unwrap_or(0.0),
            decoder_sparse_step: self.decoder_sparse_step.unwrap_or(1),
            mlp_only_layers: self.mlp_only_layers.unwrap_or_else(|| vec![0]),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn parse_rope(block: Option<&serde_json::Value>, top_partial: Option<f64>) -> Result<LagunaRope> {
    let Some(block) = block else {
        return Ok(LagunaRope {
            scaling: LagunaRopeScaling::Default {
                rope_theta: 500_000.0,
            },
            partial_rotary_factor: top_partial.unwrap_or(1.0),
        });
    };
    let number = |key: &str| block.get(key).and_then(serde_json::Value::as_f64);
    let required = |key: &str| {
        number(key)
            .ok_or_else(|| Error::Msg(format!("Laguna config: rope block is missing {key:?}")))
    };
    let rope_theta = required("rope_theta")?;
    let scaling = match block.get("rope_type").and_then(serde_json::Value::as_str) {
        Some("default") => LagunaRopeScaling::Default { rope_theta },
        Some("yarn") => LagunaRopeScaling::Yarn(YarnRopeParams {
            rope_theta,
            factor: required("factor")?,
            original_max_position_embeddings: required("original_max_position_embeddings")?
                as usize,
            beta_fast: number("beta_fast").unwrap_or(32.0),
            beta_slow: number("beta_slow").unwrap_or(1.0),
            attention_factor: number("attention_factor"),
            truncate: block
                .get("truncate")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
        }),
        other => {
            return Err(Error::Msg(format!(
                "Laguna config: rope_type {other:?} is not supported"
            )));
        }
    };
    Ok(LagunaRope {
        scaling,
        partial_rotary_factor: number("partial_rotary_factor")
            .or(top_partial)
            .unwrap_or(1.0),
    })
}

/// The element format of a [`LagunaStackedWeight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LagunaStackFormat {
    /// GGML blocks: `Q4_K_M` or `Q6K`.
    Quantized(fuel_graph::QuantType),
    /// Little-endian `bf16` elements.
    Bf16,
}

/// One matrix of every expert, held as one stream: the experts' `[out, input]`
/// matrices one after another, as a GGUF stores a `ffn_*_exps` tensor.
#[derive(Debug, Clone)]
pub struct LagunaStackedWeight {
    pub format: LagunaStackFormat,
    /// The bytes as little-endian `u32` words, zero-padded at the end: an owned
    /// [`SharedHostArray::U32`], or [`SharedHostArray::Words`] read from a mapped file.
    pub words: SharedHostArray,
}

impl LagunaStackedWeight {
    pub fn from_bytes(format: LagunaStackFormat, bytes: &[u8]) -> Self {
        let words = bytes
            .chunks(4)
            .map(|c| {
                let mut word = [0_u8; 4];
                word[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(word)
            })
            .collect::<Arc<[u32]>>();
        Self {
            format,
            words: SharedHostArray::U32(words),
        }
    }

    /// Over words held by another owner, without copying them.
    pub fn from_words(format: LagunaStackFormat, words: Arc<dyn HostWords>) -> Self {
        Self {
            format,
            words: SharedHostArray::Words(words),
        }
    }

    /// The words.
    pub fn words(&self) -> &[u32] {
        match &self.words {
            SharedHostArray::U32(a) => a,
            SharedHostArray::Words(w) => w.words(),
            // Every constructor makes one of the two; `from_shared` below refuses any other.
            _ => &[],
        }
    }

    /// The words as a graph constant beside `near`.
    fn constant(&self, near: &Tensor) -> Result<Tensor> {
        let shape = Shape::from_dims(&[self.words().len()]);
        match &self.words {
            SharedHostArray::U32(a) => near.const_u32_like(Arc::clone(a), shape),
            SharedHostArray::Words(w) => near.const_words_like(Arc::clone(w), shape),
            other => Err(Error::Msg(format!(
                "LagunaModel: an expert stack holds {:?} elements, not u32 words",
                other.dtype(),
            ))
            .bt()),
        }
    }
}

/// The three matrices of every routed expert, each as a stack.
#[derive(Debug, Clone)]
pub struct LagunaExpertStacks {
    pub gate_w: LagunaStackedWeight,
    pub up_w: LagunaStackedWeight,
    pub down_w: LagunaStackedWeight,
}

/// The routed experts of one layer.
#[derive(Debug, Clone)]
pub enum LagunaExperts {
    /// One weight per expert. Every expert is evaluated and the ones a token
    /// did not select get weight zero.
    Separate(Vec<LagunaMlpWeights>),
    /// Quantized stacks. Only the selected experts run.
    Stacked(LagunaExpertStacks),
}

/// A SwiGLU block: `down(silu(gate(x)) * up(x))`. Weights are
/// `[in_features, out_features]`.
#[derive(Debug, Clone)]
pub struct LagunaMlpWeights {
    pub gate_w: WeightStorage,
    pub up_w: WeightStorage,
    pub down_w: WeightStorage,
}

#[derive(Debug, Clone)]
pub enum LagunaFfn {
    Dense(LagunaMlpWeights),
    Moe {
        /// `[hidden_size, num_experts]` (the transpose of the checkpoint's
        /// `mlp.gate.weight`).
        router_w: Arc<[f32]>,
        /// `[num_experts]`, added to the scores for selection only.
        score_bias: Option<Arc<[f32]>>,
        experts: LagunaExperts,
        shared: LagunaMlpWeights,
    },
}

#[derive(Debug, Clone)]
pub struct LagunaLayerWeights {
    pub attn_norm_gain: Arc<[f32]>,
    pub ffn_norm_gain: Arc<[f32]>,
    pub attn_q: WeightStorage,
    pub attn_k: WeightStorage,
    pub attn_v: WeightStorage,
    pub attn_o: WeightStorage,
    /// `g_proj`; present exactly when the config gates.
    pub attn_gate: Option<WeightStorage>,
    /// Per-head QK-norm gains, `[head_dim]` each.
    pub q_norm_gain: Arc<[f32]>,
    pub k_norm_gain: Arc<[f32]>,
    pub ffn: LagunaFfn,
}

#[derive(Debug, Clone)]
pub struct LagunaWeights {
    /// Identity of this weight set, so a held decode plan is not reused
    /// across loads.
    pub instance: fuel_tensor::decode_shape::ModelInstanceId,
    /// `[vocab_size, hidden_size]`.
    pub token_embedding: Arc<[f32]>,
    pub layers: Vec<LagunaLayerWeights>,
    pub final_norm_gain: Arc<[f32]>,
    pub output: WeightStorage,
}

#[derive(Debug, Clone)]
pub struct LagunaModel {
    pub config: LagunaConfig,
    pub weights: LagunaWeights,
}

impl LagunaModel {
    /// Logits `[1, tokens.len(), vocab_size]`, positions from 0.
    pub fn forward(&self, tokens: &[u32]) -> Result<Tensor> {
        let hidden = self.forward_hidden(tokens)?;
        self.weights
            .output
            .apply_linear(&hidden, self.config.hidden_size, self.config.vocab_size)
    }

    /// Hidden states after the final norm, `[1, tokens.len(), hidden_size]`.
    pub fn forward_hidden(&self, tokens: &[u32]) -> Result<Tensor> {
        let cfg = &self.config;
        cfg.validate()?;
        if tokens.is_empty() {
            return Err(Error::Msg("LagunaModel: tokens must not be empty".into()));
        }
        if self.weights.layers.len() != cfg.num_hidden_layers {
            return Err(Error::Msg(format!(
                "LagunaModel: config has {} layers, weights have {}",
                cfg.num_hidden_layers,
                self.weights.layers.len(),
            )));
        }
        let seq = tokens.len();
        let mut h = Tensor::embed_tokens(
            self.weights.token_embedding.clone(),
            cfg.vocab_size,
            cfg.hidden_size,
            tokens,
            &Device::cpu(),
        )?;

        let tables = |rope: &LagunaRope, anchor: &Tensor| -> Result<(Tensor, Tensor, usize)> {
            let dim = rope.rotary_dim(cfg.head_dim)?;
            let (cos, sin) = rope.frequencies(dim)?.tables(0, seq);
            let shape = Shape::from_dims(&[seq, dim]);
            Ok((
                anchor.const_f32_like(cos, shape.clone())?,
                anchor.const_f32_like(sin, shape)?,
                dim,
            ))
        };
        let full_rope = tables(&cfg.full_rope, &h)?;
        let sliding_rope = tables(&cfg.sliding_rope, &h)?;
        let full_mask = causal_mask(&h, seq, None)?;
        let sliding_mask = causal_mask(&h, seq, cfg.sliding_window)?;

        for (i, layer) in self.weights.layers.iter().enumerate() {
            let (rope, mask) = match cfg.attention_kinds[i] {
                LagunaAttentionKind::Full => (&full_rope, &full_mask),
                LagunaAttentionKind::Sliding => (&sliding_rope, &sliding_mask),
            };
            let x = h.rms_norm_affine(layer.attn_norm_gain.clone(), cfg.rms_norm_eps)?;
            h = h.add(&self.attention(&x, layer, cfg.attention_heads[i], rope, mask)?)?;

            let x = h.rms_norm_affine(layer.ffn_norm_gain.clone(), cfg.rms_norm_eps)?;
            h = h.add(&self.feed_forward(i, &x)?)?;
        }

        h.rms_norm_affine(self.weights.final_norm_gain.clone(), cfg.rms_norm_eps)
    }

    /// The FFN of layer `i`, on its normed input.
    pub(crate) fn feed_forward(&self, i: usize, x: &Tensor) -> Result<Tensor> {
        let cfg = &self.config;
        match (&self.weights.layers[i].ffn, cfg.layer_uses_moe(i)) {
            (LagunaFfn::Dense(mlp), false) => self.mlp(x, mlp, cfg.intermediate_size),
            (
                LagunaFfn::Moe {
                    router_w,
                    score_bias,
                    experts,
                    shared,
                },
                true,
            ) => {
                let routed = self.routed(x, router_w, score_bias.as_ref(), experts)?;
                let shared = self.mlp(x, shared, cfg.shared_expert_intermediate_size)?;
                routed
                    .mul_scalar(cfg.moe_routed_scaling_factor)
                    .add(&shared)
            }
            (_, uses_moe) => Err(Error::Msg(format!(
                "LagunaModel: layer {i} must be {} by the config",
                if uses_moe { "MoE" } else { "dense" },
            ))),
        }
    }

    fn attention(
        &self,
        x: &Tensor,
        layer: &LagunaLayerWeights,
        heads: usize,
        (cos, sin, rotary_dim): &(Tensor, Tensor, usize),
        mask: &Tensor,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let (hidden, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let q = layer
            .attn_q
            .apply_linear(x, hidden, heads * d)?
            .split_heads(heads, d)?
            .rms_norm_affine(layer.q_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(cos, sin, *rotary_dim)?;
        let k = layer
            .attn_k
            .apply_linear(x, hidden, kv * d)?
            .split_heads(kv, d)?
            .rms_norm_affine(layer.k_norm_gain.clone(), cfg.rms_norm_eps)?
            .rope_partial(cos, sin, *rotary_dim)?
            .repeat_interleave(1_usize, heads / kv)?;
        let v = layer
            .attn_v
            .apply_linear(x, hidden, kv * d)?
            .split_heads(kv, d)?
            .repeat_interleave(1_usize, heads / kv)?;

        let out = q
            .matmul(&k.transpose()?)?
            .mul_scalar(1.0 / (d as f64).sqrt())
            .broadcast_add(mask)?
            .softmax_last_dim()?
            .matmul(&v)?;
        self.gate_and_project(x, layer, heads, out)
    }

    /// The attention output gate and `o_proj`, on `[1, heads, seq, head_dim]`.
    /// `x` is the normed attention input.
    pub(crate) fn gate_and_project(
        &self,
        x: &Tensor,
        layer: &LagunaLayerWeights,
        heads: usize,
        mut out: Tensor,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let (hidden, d) = (cfg.hidden_size, cfg.head_dim);
        let out = match (cfg.gating, &layer.attn_gate) {
            (LagunaGating::None, None) => out.merge_heads()?,
            (LagunaGating::PerHead, Some(g)) => {
                // [1, seq, heads] -> [1, heads, seq, 1]
                let gate = softplus(&g.apply_linear(x, hidden, heads)?)?.split_heads(heads, 1)?;
                out = out.broadcast_mul(&gate)?;
                out.merge_heads()?
            }
            (LagunaGating::PerElement, Some(g)) => {
                let gate = softplus(&g.apply_linear(x, hidden, heads * d)?)?;
                out.merge_heads()?.mul(&gate)?
            }
            (gating, g) => {
                return Err(Error::Msg(format!(
                    "LagunaModel: gating is {gating:?} but the layer {} a gate weight",
                    if g.is_some() { "has" } else { "lacks" },
                )));
            }
        };
        layer.attn_o.apply_linear(&out, heads * d, hidden)
    }

    fn mlp(&self, x: &Tensor, w: &LagunaMlpWeights, inter: usize) -> Result<Tensor> {
        let hidden = self.config.hidden_size;
        let gate = w.gate_w.apply_linear(x, hidden, inter)?;
        let up = w.up_w.apply_linear(x, hidden, inter)?;
        w.down_w.apply_linear(&gate.silu().mul(&up)?, inter, hidden)
    }

    /// The routed experts' weighted sum (without the routed scaling factor).
    fn routed(
        &self,
        x: &Tensor,
        router_w: &Arc<[f32]>,
        score_bias: Option<&Arc<[f32]>>,
        experts: &LagunaExperts,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let (hidden, n, k) = (cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok);
        let seq = x.shape().dims()[1];
        let router = x.const_f32_like(router_w.clone(), Shape::from_dims(&[hidden, n]))?;
        let cap = cfg.moe_router_logit_softcapping;
        let scores = x.matmul(&router)?.softcap_optional(Some(cap)).sigmoid();
        let (_, selected) = scores
            .add_optional_trailing_bias(score_bias)?
            .top_k_last_dim(k)?;
        // The weights are the unbiased scores of the selected experts.
        let mut weights = scores.gather(2_usize, &selected)?;
        if cfg.norm_topk_prob {
            let total = weights
                .sum_dim(2_usize)?
                .reshape(Shape::from_dims(&[1, seq, 1]))?;
            weights = weights.broadcast_div(&total)?;
        }
        match experts {
            LagunaExperts::Separate(experts) => self.all_experts(x, &selected, &weights, experts),
            LagunaExperts::Stacked(stacks) => self.selected_experts(x, &selected, &weights, stacks),
        }
    }

    /// Evaluate every expert and weight the unselected ones by zero.
    fn all_experts(
        &self,
        x: &Tensor,
        selected: &Tensor,
        weights: &Tensor,
        experts: &[LagunaMlpWeights],
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let n = cfg.num_experts;
        if experts.len() != n {
            return Err(Error::Msg(format!(
                "LagunaModel: config has {n} experts, layer has {}",
                experts.len(),
            )));
        }
        let seq = x.shape().dims()[1];
        // [1, seq, experts], zero for the experts a token did not select.
        let dense = x
            .const_f32_like(vec![0.0_f32; seq * n], Shape::from_dims(&[1, seq, n]))?
            .scatter_add(2_usize, selected, weights)?;

        let mut sum: Option<Tensor> = None;
        for (e, expert) in experts.iter().enumerate() {
            let out = self.mlp(x, expert, cfg.moe_intermediate_size)?;
            let weighted = out.broadcast_mul(&dense.slice(2_usize, e, 1)?)?;
            sum = Some(match sum {
                Some(s) => s.add(&weighted)?,
                None => weighted,
            });
        }
        sum.ok_or_else(|| Error::Msg("LagunaModel: a MoE layer needs at least one expert".into()))
    }

    /// Run each token through its selected experts only: one row per
    /// (token, selected expert), each picking that expert's matrices.
    fn selected_experts(
        &self,
        x: &Tensor,
        selected: &Tensor,
        weights: &Tensor,
        stacks: &LagunaExpertStacks,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let (hidden, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        let (n, k) = (cfg.num_experts, cfg.num_experts_per_tok);
        let seq = x.shape().dims()[1];
        let rows = seq * k;
        let ids = selected.reshape(Shape::from_dims(&[rows]))?;
        let apply =
            |input: &Tensor, w: &LagunaStackedWeight, i: usize, o: usize| -> Result<Tensor> {
                let words = w.constant(input)?;
                match w.format {
                    LagunaStackFormat::Quantized(quant) => {
                        input.indexed_qmatmul(&ids, &words, quant, n, i, o)
                    }
                    LagunaStackFormat::Bf16 => input.indexed_bf16_matmul(&ids, &words, n, i, o),
                }
            };
        let x = x
            .reshape(Shape::from_dims(&[seq, hidden]))?
            .repeat_interleave(0_usize, k)?;
        let gate = apply(&x, &stacks.gate_w, hidden, inter)?;
        let up = apply(&x, &stacks.up_w, hidden, inter)?;
        apply(&gate.silu().mul(&up)?, &stacks.down_w, inter, hidden)?
            .broadcast_mul(&weights.reshape(Shape::from_dims(&[rows, 1]))?)?
            .reshape(Shape::from_dims(&[seq, k, hidden]))?
            .sum_dim(1_usize)?
            .reshape(Shape::from_dims(&[1, seq, hidden]))
    }
}

/// `[1, 1, seq, seq]` additive mask: position `i` attends to `j <= i`, and
/// with a window only to `j > i - window`.
fn causal_mask(anchor: &Tensor, seq: usize, window: Option<usize>) -> Result<Tensor> {
    let mut data = vec![0.0_f32; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if j > i || window.is_some_and(|w| i - j >= w) {
                data[i * seq + j] = f32::NEG_INFINITY;
            }
        }
    }
    anchor.const_f32_like(data, Shape::from_dims(&[1, 1, seq, seq]))
}

// ---- HuggingFace safetensors loader ----------------------------------------

impl LagunaWeights {
    /// Load a `LagunaForCausalLM` checkpoint. Linear weights keep BF16 when the
    /// file is BF16; embeddings, norm gains and the router are read as f32.
    ///
    /// The router's selection bias is read from `mlp.experts.` (the published
    /// checkpoints) or `mlp.gate.` (the reference module's own name), and is
    /// absent if neither is in the file. `lm_head.weight` is required.
    pub fn load_from_mmapped(
        st: &fuel_formats::safetensors::MmapedSafetensors,
        cfg: &LagunaConfig,
    ) -> Result<Self> {
        use fuel_tensor::lazy::{
            load_tensor_as_f32, load_transposed_matrix,
            load_transposed_matrix_preserve_dtype as linear,
        };
        cfg.validate()?;
        let h = cfg.hidden_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let vector = |name: String, len: usize| -> Result<Arc<[f32]>> {
            let v = load_tensor_as_f32(st, &name)?;
            if v.len() != len {
                return Err(Error::Msg(format!(
                    "Laguna weights: {name:?} has {} elements, expected {len}",
                    v.len(),
                )));
            }
            Ok(v.into())
        };
        let mlp = |prefix: String, inter: usize| -> Result<LagunaMlpWeights> {
            Ok(LagunaMlpWeights {
                gate_w: linear(st, &format!("{prefix}.gate_proj.weight"), inter, h)?,
                up_w: linear(st, &format!("{prefix}.up_proj.weight"), inter, h)?,
                down_w: linear(st, &format!("{prefix}.down_proj.weight"), h, inter)?,
            })
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let heads = cfg.attention_heads[i];
            let q_dim = heads * cfg.head_dim;
            let gate_out = match cfg.gating {
                LagunaGating::None => None,
                LagunaGating::PerHead => Some(heads),
                LagunaGating::PerElement => Some(q_dim),
            };
            let ffn = if cfg.layer_uses_moe(i) {
                let n = cfg.num_experts;
                let router_w =
                    load_transposed_matrix(st, &format!("{p}.mlp.gate.weight"), n, h)?.into();
                let bias_name = ["experts", "gate"]
                    .map(|m| format!("{p}.mlp.{m}.e_score_correction_bias"))
                    .into_iter()
                    .find(|name| st.get(name).is_ok());
                LagunaFfn::Moe {
                    router_w,
                    score_bias: bias_name.map(|name| vector(name, n)).transpose()?,
                    experts: LagunaExperts::Separate(
                        (0..n)
                            .map(|e| mlp(format!("{p}.mlp.experts.{e}"), cfg.moe_intermediate_size))
                            .collect::<Result<_>>()?,
                    ),
                    shared: mlp(
                        format!("{p}.mlp.shared_expert"),
                        cfg.shared_expert_intermediate_size,
                    )?,
                }
            } else {
                LagunaFfn::Dense(mlp(format!("{p}.mlp"), cfg.intermediate_size)?)
            };
            layers.push(LagunaLayerWeights {
                attn_norm_gain: vector(format!("{p}.input_layernorm.weight"), h)?,
                ffn_norm_gain: vector(format!("{p}.post_attention_layernorm.weight"), h)?,
                attn_q: linear(st, &format!("{a}.q_proj.weight"), q_dim, h)?,
                attn_k: linear(st, &format!("{a}.k_proj.weight"), kv_dim, h)?,
                attn_v: linear(st, &format!("{a}.v_proj.weight"), kv_dim, h)?,
                attn_o: linear(st, &format!("{a}.o_proj.weight"), h, q_dim)?,
                attn_gate: gate_out
                    .map(|o| linear(st, &format!("{a}.g_proj.weight"), o, h))
                    .transpose()?,
                q_norm_gain: vector(format!("{a}.q_norm.weight"), cfg.head_dim)?,
                k_norm_gain: vector(format!("{a}.k_norm.weight"), cfg.head_dim)?,
                ffn,
            });
        }

        Ok(Self {
            instance: fuel_tensor::decode_shape::ModelInstanceId::next(),
            token_embedding: vector("model.embed_tokens.weight".into(), cfg.vocab_size * h)?,
            layers,
            final_norm_gain: vector("model.norm.weight".into(), h)?,
            output: linear(st, "lm_head.weight", cfg.vocab_size, h)?,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use fuel_graph::QuantType;
    use fuel_loaders::quantized::GgmlDType;

    include!("lazy_laguna_goldens.rs");

    /// The generator's weights: a 32-bit LCG seeded by an FNV-1a hash of the
    /// reference model's parameter name, uniform in `[-0.5, 0.5)`.
    fn fill(name: &str, n: usize) -> Vec<f32> {
        let mut seed = name.bytes().fold(2_166_136_261_u32, |s, b| {
            (s ^ u32::from(b)).wrapping_mul(16_777_619)
        });
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as f32 / 65_536.0 - 0.5
            })
            .collect()
    }

    /// A checkpoint `[out, input]` matrix as Fuel's `[input, out]`.
    fn transposed(t: &[f32], out: usize, input: usize) -> Vec<f32> {
        (0..input * out)
            .map(|n| t[(n % out) * input + n / out])
            .collect()
    }

    fn linear(name: &str, out: usize, input: usize) -> WeightStorage {
        WeightStorage::F32(transposed(&fill(name, out * input), out, input).into())
    }

    fn gain(name: &str, n: usize) -> Arc<[f32]> {
        fill(name, n).iter().map(|v| 1.0 + 0.2 * v).collect()
    }

    fn mlp(prefix: &str, hidden: usize, inter: usize) -> LagunaMlpWeights {
        LagunaMlpWeights {
            gate_w: linear(&format!("{prefix}.gate_proj.weight"), inter, hidden),
            up_w: linear(&format!("{prefix}.up_proj.weight"), inter, hidden),
            down_w: linear(&format!("{prefix}.down_proj.weight"), hidden, inter),
        }
    }

    pub(crate) fn model(cfg: LagunaConfig, bias_scale: f32) -> LagunaModel {
        let (h, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let p = format!("model.layers.{i}");
                let a = format!("{p}.self_attn");
                let heads = cfg.attention_heads[i];
                let gate_out = match cfg.gating {
                    LagunaGating::None => None,
                    LagunaGating::PerHead => Some(heads),
                    LagunaGating::PerElement => Some(heads * d),
                };
                let ffn = if cfg.layer_uses_moe(i) {
                    let (n, inter) = (cfg.num_experts, cfg.moe_intermediate_size);
                    let router = format!("{p}.mlp.gate");
                    let bias = fill(&format!("{router}.e_score_correction_bias"), n);
                    LagunaFfn::Moe {
                        router_w: transposed(&fill(&format!("{router}.weight"), n * h), n, h)
                            .into(),
                        score_bias: Some(bias.iter().map(|v| bias_scale * v).collect()),
                        experts: LagunaExperts::Separate(
                            (0..n)
                                .map(|e| {
                                    let gate_up = fill(
                                        &format!("{p}.mlp.experts.gate_up_proj.{e}"),
                                        2 * inter * h,
                                    );
                                    let (gate, up) = gate_up.split_at(inter * h);
                                    LagunaMlpWeights {
                                        gate_w: WeightStorage::F32(
                                            transposed(gate, inter, h).into(),
                                        ),
                                        up_w: WeightStorage::F32(transposed(up, inter, h).into()),
                                        down_w: linear(
                                            &format!("{p}.mlp.experts.down_proj.{e}"),
                                            h,
                                            inter,
                                        ),
                                    }
                                })
                                .collect(),
                        ),
                        shared: mlp(
                            &format!("{p}.mlp.shared_expert"),
                            h,
                            cfg.shared_expert_intermediate_size,
                        ),
                    }
                } else {
                    LagunaFfn::Dense(mlp(&format!("{p}.mlp"), h, cfg.intermediate_size))
                };
                LagunaLayerWeights {
                    attn_norm_gain: gain(&format!("{p}.input_layernorm.weight"), h),
                    ffn_norm_gain: gain(&format!("{p}.post_attention_layernorm.weight"), h),
                    attn_q: linear(&format!("{a}.q_proj.weight"), heads * d, h),
                    attn_k: linear(&format!("{a}.k_proj.weight"), kv * d, h),
                    attn_v: linear(&format!("{a}.v_proj.weight"), kv * d, h),
                    attn_o: linear(&format!("{a}.o_proj.weight"), h, heads * d),
                    attn_gate: gate_out.map(|o| linear(&format!("{a}.g_proj.weight"), o, h)),
                    q_norm_gain: gain(&format!("{a}.q_norm.weight"), d),
                    k_norm_gain: gain(&format!("{a}.k_norm.weight"), d),
                    ffn,
                }
            })
            .collect();
        let weights = LagunaWeights {
            instance: fuel_tensor::decode_shape::ModelInstanceId::next(),
            token_embedding: fill("model.embed_tokens.weight", cfg.vocab_size * h).into(),
            layers,
            final_norm_gain: gain("model.norm.weight", h),
            output: linear("lm_head.weight", cfg.vocab_size, h),
        };
        LagunaModel {
            config: cfg,
            weights,
        }
    }

    /// The generator's tiny config: five layers (full, three sliding, full),
    /// dense MLP in layer 0, 4 or 6 query heads over 2 key/value heads.
    pub(crate) fn tiny_json(variant: &str) -> String {
        format!(
            r#"{{
                "vocab_size": 16, "hidden_size": 16, "intermediate_size": 24,
                "num_hidden_layers": 5, "num_attention_heads": 4,
                "num_attention_heads_per_layer": [4, 6, 6, 6, 4],
                "num_key_value_heads": 2, "head_dim": 8,
                "layer_types": ["full_attention", "sliding_attention",
                    "sliding_attention", "sliding_attention", "full_attention"],
                "sliding_window": 3,
                "rope_parameters": {{
                    "full_attention": {{
                        "rope_type": "yarn", "rope_theta": 500000.0, "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_slow": 1.0,
                        "beta_fast": 4.0, "attention_factor": 1.3,
                        "partial_rotary_factor": 0.5
                    }},
                    "sliding_attention": {{
                        "rope_type": "default", "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0
                    }}
                }},
                "num_experts": 6, "num_experts_per_tok": 2,
                "moe_intermediate_size": 8, "shared_expert_intermediate_size": 10,
                "mlp_only_layers": [0], "moe_routed_scaling_factor": 2.5,
                {variant}
            }}"#
        )
    }

    pub(crate) const PER_HEAD: &str = r#""gating": "per-head", "norm_topk_prob": true"#;
    const PER_ELEMENT: &str =
        r#""gating": true, "norm_topk_prob": false, "moe_router_logit_softcapping": 2.0"#;
    pub(crate) const TOKENS: [u32; 8] = [1, 5, 9, 2, 14, 3, 7, 11];

    // f32 on both sides. Measured on CPU: 4.5e-6 for the matching runs, above
    // 1.0 for every control below.
    pub(crate) const TOL: f32 = 5e-5;

    fn per_head() -> LagunaModel {
        model(
            LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap(),
            0.0,
        )
    }

    pub(crate) fn logits(m: &LagunaModel) -> Vec<f32> {
        m.forward(&TOKENS).unwrap().realize_f32()
    }

    /// Largest difference relative to `max(1, |want|)`.
    pub(crate) fn worst(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(g, w)| {
                assert!(g.is_finite(), "non-finite logit {g}");
                (g - w).abs() / w.abs().max(1.0)
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn per_head_gating_matches_the_reference() {
        let d = worst(&logits(&per_head()), &PER_HEAD_LOGITS);
        println!("per-head worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// Per-element gate, unnormalised top-k weights, router soft cap and a
    /// non-zero selection bias.
    #[test]
    fn per_element_gating_softcap_and_bias_match_the_reference() {
        let cfg = LagunaConfig::from_hf_json_str(&tiny_json(PER_ELEMENT)).unwrap();
        let d = worst(&logits(&model(cfg, 0.5)), &PER_ELEMENT_LOGITS);
        println!("per-element worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// Each of these is a plausible porting mistake; the comparison above
    /// must be able to see it.
    #[test]
    fn the_reference_comparison_notices_each_structural_setting() {
        type Mutation = fn(&mut LagunaConfig);
        let cases: [(&str, Mutation); 5] = [
            ("window off by one", |c| c.sliding_window = Some(4)),
            ("one rope for both kinds", |c| {
                c.sliding_rope = c.full_rope.clone();
            }),
            ("whole-head full rotary", |c| {
                c.full_rope.partial_rotary_factor = 1.0;
            }),
            ("no routed scaling", |c| c.moe_routed_scaling_factor = 1.0),
            ("unnormalised top-k", |c| c.norm_topk_prob = false),
        ];
        for (name, mutate) in cases {
            let mut m = per_head();
            mutate(&mut m.config);
            let d = worst(&logits(&m), &PER_HEAD_LOGITS);
            println!("{name}: worst difference {d:e}");
            assert!(d > 10.0 * TOL, "{name} moved the logits by only {d:e}");
        }
    }

    /// The tiny model with experts wide enough for K-quant blocks, each expert
    /// matrix quantized: Q4_K for gate and up, Q6_K for down. Returns it twice,
    /// with the experts held separately and as stacks of the same bytes.
    pub(crate) fn quantized_pair() -> (LagunaModel, LagunaModel) {
        use fuel_quantized::{BlockQ4K, BlockQ6K, GgmlType};
        let json = tiny_json(PER_HEAD)
            .replace(r#""hidden_size": 16"#, r#""hidden_size": 256"#)
            .replace(
                r#""moe_intermediate_size": 8"#,
                r#""moe_intermediate_size": 256"#,
            );
        let mut separate = model(LagunaConfig::from_hf_json_str(&json).unwrap(), 0.0);
        let mut stacked = separate.clone();

        /// `[256, 256]` Fuel-layout weights as GGUF block bytes.
        fn blocks<T: GgmlType>(w: &WeightStorage) -> Vec<u8> {
            let WeightStorage::F32(v) = w else {
                panic!("the tiny model is f32");
            };
            let out_major = transposed(v, 256, 256);
            let mut blocks = vec![T::zeros(); out_major.len() / T::BLCK_SIZE];
            fuel_quantized::from_float_checked(&out_major, &mut blocks).unwrap();
            bytemuck::cast_slice(&blocks).to_vec()
        }
        let quantize = |w: &mut WeightStorage, dtype: GgmlDType, stack: &mut Vec<u8>| {
            let bytes = match dtype {
                GgmlDType::Q4K => blocks::<BlockQ4K>(w),
                _ => blocks::<BlockQ6K>(w),
            };
            *w = WeightStorage::from_ggml_bytes(dtype, &bytes, 256, 256).unwrap();
            stack.extend(bytes);
        };
        for (layer, twin) in separate
            .weights
            .layers
            .iter_mut()
            .zip(&mut stacked.weights.layers)
        {
            let LagunaFfn::Moe { experts, .. } = &mut layer.ffn else {
                continue;
            };
            let LagunaExperts::Separate(experts) = experts else {
                panic!("the tiny model holds its experts separately");
            };
            let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
            for e in experts {
                quantize(&mut e.gate_w, GgmlDType::Q4K, &mut gate);
                quantize(&mut e.up_w, GgmlDType::Q4K, &mut up);
                quantize(&mut e.down_w, GgmlDType::Q6K, &mut down);
            }
            let LagunaFfn::Moe { experts, .. } = &mut twin.ffn else {
                unreachable!("the clone has the same layers");
            };
            *experts = LagunaExperts::Stacked(LagunaExpertStacks {
                gate_w: LagunaStackedWeight::from_bytes(
                    LagunaStackFormat::Quantized(QuantType::Q4_K_M),
                    &gate,
                ),
                up_w: LagunaStackedWeight::from_bytes(
                    LagunaStackFormat::Quantized(QuantType::Q4_K_M),
                    &up,
                ),
                down_w: LagunaStackedWeight::from_bytes(
                    LagunaStackFormat::Quantized(QuantType::Q6K),
                    &down,
                ),
            });
        }
        (separate, stacked)
    }

    #[test]
    fn stacked_experts_match_evaluating_every_expert() {
        let (separate, stacked) = quantized_pair();
        let d = worst(&logits(&stacked), &logits(&separate));
        println!("stacked against separate: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// The tiny model with every expert matrix in BF16, the experts held
    /// separately and as stacks of the same values.
    fn bf16_pair() -> (LagunaModel, LagunaModel) {
        let json = tiny_json(PER_HEAD);
        let cfg = LagunaConfig::from_hf_json_str(&json).unwrap();
        let (hidden, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
        let mut separate = model(cfg, 0.0);
        let mut stacked = separate.clone();

        let convert = |w: &mut WeightStorage, out: usize, input: usize, stack: &mut Vec<u8>| {
            let WeightStorage::F32(v) = w else {
                panic!("the tiny model is f32");
            };
            let half: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            // Held `[input, out]`; a stack is `[out, input]`.
            for o in 0..out {
                for i in 0..input {
                    stack.extend(half[i * out + o].to_bits().to_le_bytes());
                }
            }
            *w = WeightStorage::BF16(half.into());
        };
        for (layer, twin) in separate
            .weights
            .layers
            .iter_mut()
            .zip(&mut stacked.weights.layers)
        {
            let LagunaFfn::Moe { experts, .. } = &mut layer.ffn else {
                continue;
            };
            let LagunaExperts::Separate(experts) = experts else {
                panic!("the tiny model holds its experts separately");
            };
            let (mut gate, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
            for e in experts {
                convert(&mut e.gate_w, inter, hidden, &mut gate);
                convert(&mut e.up_w, inter, hidden, &mut up);
                convert(&mut e.down_w, hidden, inter, &mut down);
            }
            let LagunaFfn::Moe { experts, .. } = &mut twin.ffn else {
                unreachable!("the clone has the same layers");
            };
            *experts = LagunaExperts::Stacked(LagunaExpertStacks {
                gate_w: LagunaStackedWeight::from_bytes(LagunaStackFormat::Bf16, &gate),
                up_w: LagunaStackedWeight::from_bytes(LagunaStackFormat::Bf16, &up),
                down_w: LagunaStackedWeight::from_bytes(LagunaStackFormat::Bf16, &down),
            });
        }
        (separate, stacked)
    }

    #[test]
    fn stacked_bf16_experts_match_evaluating_every_expert() {
        let (separate, stacked) = bf16_pair();
        let d = worst(&logits(&stacked), &logits(&separate));
        println!("BF16 stacked against separate: worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    /// Words held by another owner than an `Arc<[u32]>`, as a mapped file's are.
    #[derive(Debug)]
    struct Borrowed(Vec<u32>);

    impl HostWords for Borrowed {
        fn words(&self) -> &[u32] {
            &self.0
        }
    }

    #[test]
    fn stacks_over_borrowed_words_decode_like_owned_ones() {
        let (_, owned) = quantized_pair();
        let mut borrowed = owned.clone();
        let borrow = |w: &mut LagunaStackedWeight| {
            *w = LagunaStackedWeight::from_words(w.format, Arc::new(Borrowed(w.words().to_vec())));
        };
        for layer in &mut borrowed.weights.layers {
            if let LagunaFfn::Moe {
                experts: LagunaExperts::Stacked(s),
                ..
            } = &mut layer.ffn
            {
                borrow(&mut s.gate_w);
                borrow(&mut s.up_w);
                borrow(&mut s.down_w);
            }
        }
        assert_eq!(logits(&borrowed), logits(&owned));
    }

    /// The comparison above can tell experts apart: down weights taken from
    /// the wrong experts move the logits.
    #[test]
    fn stacked_experts_in_the_wrong_order_are_noticed() {
        let (separate, mut stacked) = quantized_pair();
        for layer in &mut stacked.weights.layers {
            if let LagunaFfn::Moe {
                experts: LagunaExperts::Stacked(s),
                ..
            } = &mut layer.ffn
            {
                let mut words = s.down_w.words().to_vec();
                let per_expert = words.len() / stacked.config.num_experts;
                words.rotate_left(per_expert);
                s.down_w.words = SharedHostArray::U32(words.into());
            }
        }
        let d = worst(&logits(&stacked), &logits(&separate));
        println!("rotated down weights: worst difference {d:e}");
        assert!(d > 10.0 * TOL, "worst difference only {d:e}");
    }

    /// The tiny model's tensors under the published checkpoint's names, in its
    /// `[out, input]` layout.
    pub(crate) fn checkpoint(
        cfg: &LagunaConfig,
        bias_scale: f32,
    ) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let (h, d, kv) = (cfg.hidden_size, cfg.head_dim, cfg.num_key_value_heads);
        let mut out = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| {
            assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
            out.push((name, shape, data));
        };
        let raw = |name: &str, shape: &[usize]| fill(name, shape.iter().product());
        let norm = |name: &str, n: usize| gain(name, n).to_vec();
        for (name, shape) in [
            ("model.embed_tokens.weight", [cfg.vocab_size, h]),
            ("lm_head.weight", [cfg.vocab_size, h]),
        ] {
            put(name.into(), shape.to_vec(), raw(name, &shape));
        }
        let n = "model.norm.weight";
        put(n.into(), vec![h], norm(n, h));
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let heads = cfg.attention_heads[i];
            for (name, len) in [
                (format!("{p}.input_layernorm.weight"), h),
                (format!("{p}.post_attention_layernorm.weight"), h),
                (format!("{a}.q_norm.weight"), d),
                (format!("{a}.k_norm.weight"), d),
            ] {
                let data = norm(&name, len);
                put(name, vec![len], data);
            }
            let gate_out = match cfg.gating {
                LagunaGating::PerHead => heads,
                _ => heads * d,
            };
            let mut matrices = vec![
                (format!("{a}.q_proj.weight"), [heads * d, h]),
                (format!("{a}.k_proj.weight"), [kv * d, h]),
                (format!("{a}.v_proj.weight"), [kv * d, h]),
                (format!("{a}.o_proj.weight"), [h, heads * d]),
                (format!("{a}.g_proj.weight"), [gate_out, h]),
            ];
            let mut mlp = |prefix: String, inter: usize| {
                matrices.push((format!("{prefix}.gate_proj.weight"), [inter, h]));
                matrices.push((format!("{prefix}.up_proj.weight"), [inter, h]));
                matrices.push((format!("{prefix}.down_proj.weight"), [h, inter]));
            };
            if cfg.layer_uses_moe(i) {
                mlp(
                    format!("{p}.mlp.shared_expert"),
                    cfg.shared_expert_intermediate_size,
                );
                let (e_n, inter) = (cfg.num_experts, cfg.moe_intermediate_size);
                let router = format!("{p}.mlp.gate.weight");
                let data = raw(&router, &[e_n, h]);
                put(router, vec![e_n, h], data);
                let bias = fill(&format!("{p}.mlp.gate.e_score_correction_bias"), e_n);
                put(
                    format!("{p}.mlp.experts.e_score_correction_bias"),
                    vec![e_n],
                    bias.iter().map(|v| bias_scale * v).collect(),
                );
                for e in 0..e_n {
                    // The reference module stacks gate and up in one tensor.
                    let gate_up = fill(&format!("{p}.mlp.experts.gate_up_proj.{e}"), 2 * inter * h);
                    let (gate, up) = gate_up.split_at(inter * h);
                    let ep = format!("{p}.mlp.experts.{e}");
                    put(
                        format!("{ep}.gate_proj.weight"),
                        vec![inter, h],
                        gate.to_vec(),
                    );
                    put(format!("{ep}.up_proj.weight"), vec![inter, h], up.to_vec());
                    let down = fill(&format!("{p}.mlp.experts.down_proj.{e}"), h * inter);
                    put(format!("{ep}.down_proj.weight"), vec![h, inter], down);
                }
            } else {
                mlp(format!("{p}.mlp"), cfg.intermediate_size);
            }
            for (name, shape) in matrices {
                let data = raw(&name, &shape);
                put(name, shape.to_vec(), data);
            }
        }
        out
    }

    /// Write `tensors` as two safetensors shards and load them.
    fn load_shards(
        tensors: &[(String, Vec<usize>, Vec<f32>)],
        cfg: &LagunaConfig,
    ) -> Result<LagunaWeights> {
        use safetensors::tensor::TensorView;
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = tensors
            .chunks(tensors.len().div_ceil(2))
            .enumerate()
            .map(|(i, shard)| {
                let bytes: Vec<Vec<u8>> = shard
                    .iter()
                    .map(|(_, _, d)| d.iter().flat_map(|v| v.to_le_bytes()).collect())
                    .collect();
                let views = shard.iter().zip(&bytes).map(|((name, shape, _), b)| {
                    let view = TensorView::new(safetensors::Dtype::F32, shape.clone(), b).unwrap();
                    (name.clone(), view)
                });
                let path = dir.path().join(format!("model-{i}.safetensors"));
                std::fs::write(&path, safetensors::serialize(views, None).unwrap()).unwrap();
                path
            })
            .collect();
        // SAFETY: the files were just written and nothing else touches them.
        let st = unsafe { fuel_formats::safetensors::MmapedSafetensors::multi(&paths) }.unwrap();
        LagunaWeights::load_from_mmapped(&st, cfg)
    }

    #[test]
    fn a_sharded_checkpoint_loads_to_the_reference_logits() {
        for (variant, bias_scale, want) in [
            (PER_HEAD, 0.0, &PER_HEAD_LOGITS[..]),
            (PER_ELEMENT, 0.5, &PER_ELEMENT_LOGITS[..]),
        ] {
            let config = LagunaConfig::from_hf_json_str(&tiny_json(variant)).unwrap();
            let weights = load_shards(&checkpoint(&config, bias_scale), &config).unwrap();
            let d = worst(&logits(&LagunaModel { config, weights }), want);
            println!("loaded {variant}: worst difference {d:e}");
            assert!(d < TOL, "{variant}: worst difference {d:e}");
        }
    }

    #[test]
    fn a_missing_or_misshapen_tensor_is_an_error_that_names_it() {
        let config = LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap();
        let all = checkpoint(&config, 0.0);
        for name in [
            "lm_head.weight",
            "model.layers.1.self_attn.g_proj.weight",
            "model.layers.2.mlp.experts.5.up_proj.weight",
        ] {
            let mut missing = all.clone();
            missing.retain(|(n, _, _)| n != name);
            assert_eq!(missing.len() + 1, all.len(), "{name} is in the fixture");
            let err = load_shards(&missing, &config).expect_err(name);
            assert!(err.to_string().contains(name), "{name}: {err}");
        }
        let name = "model.layers.0.self_attn.q_norm.weight";
        let mut short = all.clone();
        let t = short.iter_mut().find(|(n, _, _)| n == name).unwrap();
        t.1 = vec![t.2.len() - 1];
        t.2.pop();
        let err = load_shards(&short, &config).expect_err(name);
        assert!(err.to_string().contains(name), "{name}: {err}");
    }

    #[test]
    fn config_reads_the_laguna_xs_shape() {
        // The keys of `poolside/Laguna-XS-2.1`'s config.json that this port
        // reads, with the per-layer lists cut to eight layers.
        let cfg = LagunaConfig::from_hf_json_str(
            r#"{
                "vocab_size": 100352, "hidden_size": 2048, "intermediate_size": 8192,
                "num_hidden_layers": 8, "num_attention_heads": 48,
                "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-06,
                "num_experts": 256, "num_experts_per_tok": 8,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "norm_topk_prob": true, "decoder_sparse_step": 1, "mlp_only_layers": [0],
                "gating": "per-head", "sliding_window": 512,
                "rope_parameters": {
                    "full_attention": {"rope_theta": 500000.0, "rope_type": "yarn",
                        "factor": 32.0, "original_max_position_embeddings": 8192,
                        "beta_slow": 1.0, "beta_fast": 64.0,
                        "attention_factor": 1.3465735902799727,
                        "partial_rotary_factor": 0.5},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0}
                },
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention",
                    "sliding_attention", "full_attention", "sliding_attention",
                    "sliding_attention", "sliding_attention"],
                "moe_apply_router_weight_on_input": false,
                "moe_routed_scaling_factor": 2.5,
                "num_attention_heads_per_layer": [48, 64, 64, 64, 48, 64, 64, 64]
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.attention_heads, [48, 64, 64, 64, 48, 64, 64, 64]);
        assert_eq!(cfg.attention_kinds[4], LagunaAttentionKind::Full);
        assert_eq!(cfg.attention_kinds[5], LagunaAttentionKind::Sliding);
        assert_eq!(cfg.gating, LagunaGating::PerHead);
        assert_eq!(cfg.sliding_window, Some(512));
        assert_eq!(cfg.full_rope.partial_rotary_factor, 0.5);
        assert!(matches!(cfg.full_rope.scaling, LagunaRopeScaling::Yarn(_)));
        assert_eq!(
            cfg.sliding_rope,
            LagunaRope {
                scaling: LagunaRopeScaling::Default {
                    rope_theta: 10_000.0
                },
                partial_rotary_factor: 1.0,
            }
        );
        assert_eq!(cfg.moe_routed_scaling_factor, 2.5);
        assert!(!cfg.layer_uses_moe(0));
        assert!(cfg.layer_uses_moe(1));
    }

    #[test]
    fn unsupported_or_inconsistent_configs_are_errors() {
        let cases = [
            (r#""gating": "sometimes""#, "gating"),
            (r#""hidden_act": "gelu""#, "hidden_act"),
            (r#""swa_attention_sink_enabled": true"#, "sink"),
            (
                r#""moe_apply_router_weight_on_input": true"#,
                "router_weight_on_input",
            ),
        ];
        for (extra, needle) in cases {
            let err = LagunaConfig::from_hf_json_str(&tiny_json(extra)).expect_err(needle);
            assert!(err.to_string().contains(needle), "{needle}: {err}");
        }
        let mut m = per_head();
        m.config.attention_heads[1] = 5;
        assert!(m.forward(&TOKENS).is_err(), "5 heads over 2 kv heads");
        let mut m = per_head();
        m.weights.layers[1].attn_gate = None;
        assert!(m.forward(&TOKENS).is_err(), "gating without a gate weight");
        assert!(per_head().forward(&[]).is_err(), "no tokens");
    }
}
