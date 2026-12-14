// SPDX-License-Identifier: MIT OR Apache-2.0
//! GGUF loader for [`LagunaModel`] (`general.architecture = "laguna"`).
//!
//! The configuration comes from the file's metadata. Two things the metadata
//! does not state are taken from how llama.cpp reads these files: with a
//! sliding window, layers `0, 4, 8, ...` are full attention and the rest are
//! sliding; and the YaRN cos/sin multiplier is `0.1 ln(factor) + 1`.
//!
//! Q4_0 and the K-quant formats [`WeightStorage::from_ggml_bytes`] admits stay
//! quantized; BF16 and F16 keep their type; everything else, and the
//! embeddings, norms and router, becomes f32. Stacked expert tensors
//! `[experts, out, in]` stay whole when all three of a layer are Q4_K or Q6_K
//! ([`LagunaExperts::Stacked`]); otherwise they are split per expert.

use std::collections::HashMap;
use std::sync::Arc;

use fuel_formats::gguf::Value;
use fuel_ir::error::{Error, Result};
use fuel_loaders::quantized::GgmlDType;
use fuel_loaders::quantized::gguf_mmap::MmapedContent;
use fuel_tensor::lazy::WeightStorage;

use crate::models::lazy_laguna::{
    LagunaAttentionKind, LagunaConfig, LagunaExpertStacks, LagunaExperts, LagunaFfn, LagunaGating,
    LagunaLayerWeights, LagunaMlpWeights, LagunaModel, LagunaRope, LagunaRopeScaling,
    LagunaStackFormat, LagunaStackedWeight, LagunaWeights,
};
use crate::models::rope_yarn::YarnRopeParams;

/// llama.cpp's expert gating function code for a sigmoid router.
const SIGMOID_GATING: u64 = 2;
/// Period of the full/sliding layer pattern.
const FULL_ATTENTION_PERIOD: usize = 4;

fn err(what: String) -> Error {
    Error::Msg(format!("Laguna gguf: {what}"))
}

/// Typed access to the `laguna.*` metadata keys.
struct Meta<'a>(&'a HashMap<String, Value>);

impl Meta<'_> {
    fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(&format!("laguna.{key}"))
    }

    fn required(&self, key: &str) -> Result<&Value> {
        self.get(key)
            .ok_or_else(|| err(format!("missing metadata key laguna.{key}")))
    }

    fn integer(key: &str, v: &Value) -> Result<u64> {
        match v {
            Value::I32(n) => u64::try_from(*n).ok(),
            Value::I64(n) => u64::try_from(*n).ok(),
            other => other.to_u64().ok(),
        }
        .ok_or_else(|| err(format!("laguna.{key} is not a non-negative integer: {v:?}")))
    }

    fn usize(&self, key: &str) -> Result<usize> {
        Ok(Self::integer(key, self.required(key)?)? as usize)
    }

    fn usize_or(&self, key: &str, default: usize) -> Result<usize> {
        match self.get(key) {
            Some(_) => self.usize(key),
            None => Ok(default),
        }
    }

    fn float(&self, key: &str) -> Result<f64> {
        let v = self.required(key)?;
        v.to_f32()
            .map(f64::from)
            .or_else(|_| v.to_f64())
            .map_err(|_| err(format!("laguna.{key} is not a float: {v:?}")))
    }

    fn float_or(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            Some(_) => self.float(key),
            None => Ok(default),
        }
    }
}

/// The configuration of a Laguna GGUF. `gate_width` is the output width of
/// `blk.0.attn_gate.weight`, or `None` if the file has no gate.
fn config_from_metadata(
    metadata: &HashMap<String, Value>,
    gate_width: Option<usize>,
) -> Result<LagunaConfig> {
    match metadata.get("general.architecture") {
        Some(Value::String(a)) if a == "laguna" => {}
        other => {
            return Err(err(format!(
                "general.architecture is {other:?}, expected \"laguna\""
            )));
        }
    }
    let m = Meta(metadata);
    let n = m.usize("block_count")?;
    let head_dim = m.usize("attention.key_length")?;
    let attention_heads = match m.required("attention.head_count")? {
        Value::Array(heads) => heads
            .iter()
            .map(|v| Ok(Meta::integer("attention.head_count", v)? as usize))
            .collect::<Result<Vec<_>>>()?,
        v => vec![Meta::integer("attention.head_count", v)? as usize; n],
    };
    let first_heads = *attention_heads
        .first()
        .ok_or_else(|| err("laguna.attention.head_count is empty".into()))?;
    let gating = match gate_width {
        None => LagunaGating::None,
        Some(w) if w == first_heads => LagunaGating::PerHead,
        Some(w) if w == first_heads * head_dim => LagunaGating::PerElement,
        Some(w) => {
            return Err(err(format!(
                "blk.0.attn_gate has width {w}; expected {first_heads} or {}",
                first_heads * head_dim,
            )));
        }
    };

    let gating_func = m.usize_or("expert_gating_func", SIGMOID_GATING as usize)? as u64;
    if gating_func != SIGMOID_GATING {
        return Err(err(format!(
            "expert_gating_func {gating_func} is not supported (only sigmoid)"
        )));
    }
    if m.get("rope.scaling.attn_factor").is_some() {
        return Err(err("rope.scaling.attn_factor is not supported".into()));
    }

    let sliding_window = Some(m.usize_or("attention.sliding_window", 0)?).filter(|&w| w > 0);
    let attention_kinds = (0..n)
        .map(|i| {
            if sliding_window.is_none() || i.is_multiple_of(FULL_ATTENTION_PERIOD) {
                LagunaAttentionKind::Full
            } else {
                LagunaAttentionKind::Sliding
            }
        })
        .collect();

    let rotary = |count_key: &str| -> Result<f64> {
        Ok(m.usize_or(count_key, head_dim)? as f64 / head_dim as f64)
    };
    let theta = m.float("rope.freq_base")?;
    let scaling = match m.get("rope.scaling.type") {
        None => LagunaRopeScaling::Default { rope_theta: theta },
        Some(Value::String(s)) if s == "none" => LagunaRopeScaling::Default { rope_theta: theta },
        Some(Value::String(s)) if s == "yarn" => LagunaRopeScaling::Yarn(YarnRopeParams {
            rope_theta: theta,
            factor: m.float("rope.scaling.factor")?,
            original_max_position_embeddings: m.usize("rope.scaling.original_context_length")?,
            beta_fast: m.float_or("rope.scaling.yarn_beta_fast", 32.0)?,
            beta_slow: m.float_or("rope.scaling.yarn_beta_slow", 1.0)?,
            attention_factor: None,
            truncate: true,
        }),
        Some(other) => {
            return Err(err(format!("rope scaling {other:?} is not supported")));
        }
    };
    let full_rope = LagunaRope {
        scaling,
        partial_rotary_factor: rotary("rope.dimension_count")?,
    };
    let sliding_rope = match sliding_window {
        None => full_rope.clone(),
        Some(_) => LagunaRope {
            scaling: LagunaRopeScaling::Default {
                rope_theta: m.float("rope.freq_base_swa")?,
            },
            partial_rotary_factor: rotary("rope.dimension_count_swa")?,
        },
    };

    let norm_topk_prob = match m.get("expert_weights_norm") {
        None => true,
        Some(v) => v
            .to_bool()
            .map_err(|_| err(format!("laguna.expert_weights_norm is not a bool: {v:?}")))?,
    };
    let cfg = LagunaConfig {
        vocab_size: m.usize("vocab_size")?,
        hidden_size: m.usize("embedding_length")?,
        intermediate_size: m.usize("feed_forward_length")?,
        num_hidden_layers: n,
        attention_heads,
        num_key_value_heads: m.usize("attention.head_count_kv")?,
        head_dim,
        rms_norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        gating,
        attention_kinds,
        sliding_window,
        full_rope,
        sliding_rope,
        num_experts: m.usize("expert_count")?,
        num_experts_per_tok: m.usize("expert_used_count")?,
        moe_intermediate_size: m.usize("expert_feed_forward_length")?,
        shared_expert_intermediate_size: m.usize("expert_shared_feed_forward_length")?,
        norm_topk_prob,
        moe_routed_scaling_factor: m.float_or("expert_weights_scale", 1.0)?,
        moe_router_logit_softcapping: 0.0,
        decoder_sparse_step: 1,
        mlp_only_layers: (0..m.usize_or("leading_dense_block_count", 0)?).collect(),
    };
    cfg.validate()?;
    Ok(cfg)
}

/// `[out, input]` row-major to `[input, out]`.
fn transpose<T: Copy>(v: &[T], out: usize, input: usize) -> Vec<T> {
    (0..input * out)
        .map(|n| v[(n % out) * input + n / out])
        .collect()
}

/// A linear weight from the bytes of an `[out, input]` GGUF matrix.
fn linear_from_bytes(
    bytes: &[u8],
    dtype: GgmlDType,
    out: usize,
    input: usize,
    name: &str,
) -> Result<WeightStorage> {
    let halves = || {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect::<Vec<_>>()
    };
    match dtype {
        GgmlDType::BF16 => {
            let v: Vec<_> = halves().into_iter().map(half::bf16::from_bits).collect();
            Ok(WeightStorage::BF16(transpose(&v, out, input).into()))
        }
        GgmlDType::F16 => {
            let v: Vec<_> = halves().into_iter().map(half::f16::from_bits).collect();
            Ok(WeightStorage::F16(transpose(&v, out, input).into()))
        }
        GgmlDType::Q4_0 if input.is_multiple_of(32) => Ok(WeightStorage::Q4_0 {
            words: bytes
                .chunks(4)
                .map(|c| {
                    let mut word = [0_u8; 4];
                    word[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(word)
                })
                .collect(),
            bytes_len: bytes.len(),
            in_features: input,
            out_features: out,
        }),
        _ => match WeightStorage::from_ggml_bytes(dtype, bytes, input, out) {
            Some(w) => Ok(w),
            None => {
                let v = fuel_quantized::dequant_ggml_bytes(bytes, dtype, name)?;
                Ok(WeightStorage::F32(transpose(&v, out, input).into()))
            }
        },
    }
}

/// The format of a stack that has a stacked kernel, or `None` when the experts
/// have to be split (not BF16, Q4_K or Q6_K, or K-quant rows that are not whole
/// blocks).
fn stacked_format(dtype: GgmlDType, input: usize) -> Option<LagunaStackFormat> {
    let quant_type = match dtype {
        GgmlDType::BF16 => return Some(LagunaStackFormat::Bf16),
        GgmlDType::Q4K => fuel_graph::QuantType::Q4_K_M,
        GgmlDType::Q6K => fuel_graph::QuantType::Q6K,
        _ => return None,
    };
    input
        .is_multiple_of(quant_type.elements_per_block())
        .then_some(LagunaStackFormat::Quantized(quant_type))
}

/// The tensors of one mapped file.
struct Tensors<'a>(&'a MmapedContent);

impl<'a> Tensors<'a> {
    /// Where `name`'s bytes are, how many, and their type; it must have the shape `dims`
    /// (outermost first).
    fn span(&self, name: &str, dims: &[usize]) -> Result<(usize, usize, GgmlDType)> {
        let content = self.0.content();
        let info = content
            .tensor_infos
            .get(name)
            .ok_or_else(|| content.missing_tensor_error(name))?;
        if info.shape.dims() != dims {
            return Err(err(format!(
                "tensor {name:?} has shape {:?}, expected {dims:?}",
                info.shape.dims(),
            )));
        }
        let len =
            info.shape.elem_count() / info.ggml_dtype.block_size() * info.ggml_dtype.type_size();
        let start = content.tensor_data_offset as usize + info.offset as usize;
        Ok((start, len, info.ggml_dtype))
    }

    /// Bytes and type of `name`. Read from the file, not borrowed from the mapping: see
    /// [`MmapedContent::read_at`].
    fn bytes(&self, name: &str, dims: &[usize]) -> Result<(Vec<u8>, GgmlDType)> {
        let (start, len, dtype) = self.span(name, dims)?;
        let mut bytes = Vec::new();
        self.0.read_at(start, len, &mut bytes)?;
        Ok((bytes, dtype))
    }

    fn f32(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let (bytes, dtype) = self.bytes(name, dims)?;
        fuel_quantized::dequant_ggml_bytes(&bytes, dtype, name)
    }

    fn linear(&self, name: &str, out: usize, input: usize) -> Result<WeightStorage> {
        let (bytes, dtype) = self.bytes(name, &[out, input])?;
        linear_from_bytes(&bytes, dtype, out, input, name)
    }

    /// A `[n, out, input]` tensor kept whole, when its format has a stacked
    /// kernel.
    fn quantized_stack(
        &self,
        name: &str,
        n: usize,
        out: usize,
        input: usize,
    ) -> Result<Option<LagunaStackedWeight>> {
        let (start, len, dtype) = self.span(name, &[n, out, input])?;
        let Some(format) = stacked_format(dtype, input) else {
            return Ok(None);
        };
        // Borrowed from the mapping where the range allows it, so the model owns no copy.
        if let Some(words) = self.0.mapped_words(start, len)? {
            return Ok(Some(LagunaStackedWeight::from_words(format, words)));
        }
        let mut bytes = Vec::new();
        self.0.read_at(start, len, &mut bytes)?;
        Ok(Some(LagunaStackedWeight::from_bytes(format, &bytes)))
    }

    /// The `n` matrices of a stacked `[n, out, input]` tensor.
    fn stacked(
        &self,
        name: &str,
        n: usize,
        out: usize,
        input: usize,
    ) -> Result<Vec<WeightStorage>> {
        let (bytes, dtype) = self.bytes(name, &[n, out, input])?;
        if n == 0 || !bytes.len().is_multiple_of(n) {
            return Err(err(format!(
                "tensor {name:?} does not split into {n} parts"
            )));
        }
        bytes
            .chunks_exact(bytes.len() / n)
            .map(|part| linear_from_bytes(part, dtype, out, input, name))
            .collect()
    }
}

impl LagunaModel {
    /// Load a Laguna GGUF file: configuration and weights.
    pub fn from_gguf<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        let mapped = MmapedContent::from_path(path)?;
        let content = mapped.content();
        // GGUF shapes read outermost first: `[out, input]`.
        let gate_width = content
            .tensor_infos
            .get("blk.0.attn_gate.weight")
            .and_then(|i| i.shape.dims().first().copied());
        let config = config_from_metadata(&content.metadata, gate_width)?;
        let weights = weights_from(&Tensors(&mapped), &config)?;
        Ok(Self { config, weights })
    }
}

fn weights_from(t: &Tensors<'_>, cfg: &LagunaConfig) -> Result<LagunaWeights> {
    let h = cfg.hidden_size;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let vector =
        |name: String, len: usize| -> Result<Arc<[f32]>> { Ok(t.f32(&name, &[len])?.into()) };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        let p = format!("blk.{i}");
        let heads = cfg.attention_heads[i];
        let q_dim = heads * cfg.head_dim;
        let gate_out = match cfg.gating {
            LagunaGating::None => None,
            LagunaGating::PerHead => Some(heads),
            LagunaGating::PerElement => Some(q_dim),
        };
        let mlp = |suffix: &str, inter: usize| -> Result<LagunaMlpWeights> {
            Ok(LagunaMlpWeights {
                gate_w: t.linear(&format!("{p}.ffn_gate{suffix}.weight"), inter, h)?,
                up_w: t.linear(&format!("{p}.ffn_up{suffix}.weight"), inter, h)?,
                down_w: t.linear(&format!("{p}.ffn_down{suffix}.weight"), h, inter)?,
            })
        };
        let ffn = if cfg.layer_uses_moe(i) {
            let (n, inter) = (cfg.num_experts, cfg.moe_intermediate_size);
            let router = t.f32(&format!("{p}.ffn_gate_inp.weight"), &[n, h])?;
            let bias_name = format!("{p}.exp_probs_b.bias");
            let score_bias = if t.0.content().tensor_infos.contains_key(&bias_name) {
                Some(vector(bias_name, n)?)
            } else {
                None
            };
            let gate = format!("{p}.ffn_gate_exps.weight");
            let up = format!("{p}.ffn_up_exps.weight");
            let down = format!("{p}.ffn_down_exps.weight");
            let experts = match (
                t.quantized_stack(&gate, n, inter, h)?,
                t.quantized_stack(&up, n, inter, h)?,
                t.quantized_stack(&down, n, h, inter)?,
            ) {
                (Some(gate_w), Some(up_w), Some(down_w)) => {
                    LagunaExperts::Stacked(LagunaExpertStacks {
                        gate_w,
                        up_w,
                        down_w,
                    })
                }
                _ => LagunaExperts::Separate(
                    t.stacked(&gate, n, inter, h)?
                        .into_iter()
                        .zip(t.stacked(&up, n, inter, h)?)
                        .zip(t.stacked(&down, n, h, inter)?)
                        .map(|((gate_w, up_w), down_w)| LagunaMlpWeights {
                            gate_w,
                            up_w,
                            down_w,
                        })
                        .collect(),
                ),
            };
            LagunaFfn::Moe {
                router_w: transpose(&router, n, h).into(),
                score_bias,
                experts,
                shared: mlp("_shexp", cfg.shared_expert_intermediate_size)?,
            }
        } else {
            LagunaFfn::Dense(mlp("", cfg.intermediate_size)?)
        };
        layers.push(LagunaLayerWeights {
            attn_norm_gain: vector(format!("{p}.attn_norm.weight"), h)?,
            ffn_norm_gain: vector(format!("{p}.ffn_norm.weight"), h)?,
            attn_q: t.linear(&format!("{p}.attn_q.weight"), q_dim, h)?,
            attn_k: t.linear(&format!("{p}.attn_k.weight"), kv_dim, h)?,
            attn_v: t.linear(&format!("{p}.attn_v.weight"), kv_dim, h)?,
            attn_o: t.linear(&format!("{p}.attn_output.weight"), h, q_dim)?,
            attn_gate: gate_out
                .map(|o| t.linear(&format!("{p}.attn_gate.weight"), o, h))
                .transpose()?,
            q_norm_gain: vector(format!("{p}.attn_q_norm.weight"), cfg.head_dim)?,
            k_norm_gain: vector(format!("{p}.attn_k_norm.weight"), cfg.head_dim)?,
            ffn,
        });
    }

    Ok(LagunaWeights {
        instance: fuel_tensor::decode_shape::ModelInstanceId::next(),
        token_embedding: t.f32("token_embd.weight", &[cfg.vocab_size, h])?.into(),
        layers,
        final_norm_gain: vector("output_norm.weight".into(), h)?,
        output: t.linear("output.weight", cfg.vocab_size, h)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lazy_laguna::tests::{
        PER_HEAD, PER_HEAD_LOGITS, TOL, checkpoint, logits, tiny_json, worst,
    };
    use fuel_formats::gguf::write_string;

    /// One tensor: GGUF name, shape (outermost first), f32 values.
    type Named = (String, Vec<usize>, Vec<f32>);

    /// The safetensors fixture under GGUF names, experts stacked.
    fn gguf_tensors(cfg: &LagunaConfig) -> Vec<Named> {
        let source = checkpoint(cfg, 0.0);
        let take = |name: &str| -> (Vec<usize>, Vec<f32>) {
            let t = source
                .iter()
                .find(|t| t.0 == name)
                .unwrap_or_else(|| panic!("fixture lacks {name}"));
            (t.1.clone(), t.2.clone())
        };
        let mut out = Vec::new();
        let mut copy = |to: String, from: String| {
            let (shape, data) = take(&from);
            out.push((to, shape, data));
        };
        copy(
            "token_embd.weight".into(),
            "model.embed_tokens.weight".into(),
        );
        copy("output.weight".into(), "lm_head.weight".into());
        copy("output_norm.weight".into(), "model.norm.weight".into());
        for i in 0..cfg.num_hidden_layers {
            let (p, b) = (format!("model.layers.{i}"), format!("blk.{i}"));
            for (to, from) in [
                ("attn_norm", "input_layernorm"),
                ("ffn_norm", "post_attention_layernorm"),
                ("attn_q", "self_attn.q_proj"),
                ("attn_k", "self_attn.k_proj"),
                ("attn_v", "self_attn.v_proj"),
                ("attn_output", "self_attn.o_proj"),
                ("attn_gate", "self_attn.g_proj"),
                ("attn_q_norm", "self_attn.q_norm"),
                ("attn_k_norm", "self_attn.k_norm"),
            ] {
                copy(format!("{b}.{to}.weight"), format!("{p}.{from}.weight"));
            }
            if cfg.layer_uses_moe(i) {
                copy(
                    format!("{b}.ffn_gate_inp.weight"),
                    format!("{p}.mlp.gate.weight"),
                );
                copy(
                    format!("{b}.exp_probs_b.bias"),
                    format!("{p}.mlp.experts.e_score_correction_bias"),
                );
                for w in ["gate", "up", "down"] {
                    copy(
                        format!("{b}.ffn_{w}_shexp.weight"),
                        format!("{p}.mlp.shared_expert.{w}_proj.weight"),
                    );
                }
            } else {
                for w in ["gate", "up", "down"] {
                    copy(
                        format!("{b}.ffn_{w}.weight"),
                        format!("{p}.mlp.{w}_proj.weight"),
                    );
                }
            }
        }
        for i in (0..cfg.num_hidden_layers).filter(|&i| cfg.layer_uses_moe(i)) {
            for w in ["gate", "up", "down"] {
                let mut shape = vec![cfg.num_experts];
                let mut data = Vec::new();
                for e in 0..cfg.num_experts {
                    let (s, d) = take(&format!("model.layers.{i}.mlp.experts.{e}.{w}_proj.weight"));
                    if e == 0 {
                        shape.extend(s);
                    }
                    data.extend(d);
                }
                out.push((format!("blk.{i}.ffn_{w}_exps.weight"), shape, data));
            }
        }
        out
    }

    /// The metadata the converter writes for the tiny config.
    fn metadata() -> Vec<(&'static str, Value)> {
        let u = Value::U32;
        let f = Value::F32;
        let s = |v: &str| Value::String(v.into());
        vec![
            ("general.architecture", s("laguna")),
            ("laguna.vocab_size", u(16)),
            ("laguna.block_count", u(5)),
            ("laguna.embedding_length", u(16)),
            ("laguna.feed_forward_length", u(24)),
            (
                "laguna.attention.head_count",
                Value::Array([4, 6, 6, 6, 4].map(Value::I32).to_vec()),
            ),
            ("laguna.attention.head_count_kv", u(2)),
            ("laguna.attention.key_length", u(8)),
            ("laguna.attention.layer_norm_rms_epsilon", f(1e-6)),
            ("laguna.attention.sliding_window", u(3)),
            ("laguna.rope.freq_base", f(500_000.0)),
            ("laguna.rope.freq_base_swa", f(10_000.0)),
            ("laguna.rope.dimension_count", u(4)),
            ("laguna.rope.dimension_count_swa", u(8)),
            ("laguna.rope.scaling.type", s("yarn")),
            ("laguna.rope.scaling.factor", f(4.0)),
            ("laguna.rope.scaling.original_context_length", u(16)),
            ("laguna.rope.scaling.yarn_attn_factor", f(1.0)),
            ("laguna.rope.scaling.yarn_beta_fast", f(4.0)),
            ("laguna.rope.scaling.yarn_beta_slow", f(1.0)),
            ("laguna.expert_count", u(6)),
            ("laguna.expert_used_count", u(2)),
            ("laguna.expert_feed_forward_length", u(8)),
            ("laguna.expert_shared_feed_forward_length", u(10)),
            ("laguna.expert_weights_norm", Value::Bool(true)),
            ("laguna.expert_weights_scale", f(2.5)),
            ("laguna.expert_gating_func", u(2)),
            ("laguna.leading_dense_block_count", u(1)),
        ]
    }

    /// A GGUF v3 file holding `metadata` and `tensors` as F32.
    fn gguf(metadata: &[(&str, Value)], tensors: &[Named]) -> Vec<u8> {
        let align = |n: usize| n.div_ceil(32) * 32;
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend(3_u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata {
            write_string(&mut b, key).unwrap();
            b.extend(value.value_type().to_u32().to_le_bytes());
            value.write(&mut b).unwrap();
        }
        let mut offset = 0_usize;
        for (name, shape, data) in tensors {
            write_string(&mut b, name).unwrap();
            b.extend((shape.len() as u32).to_le_bytes());
            for &d in shape.iter().rev() {
                b.extend((d as u64).to_le_bytes());
            }
            b.extend(0_u32.to_le_bytes()); // F32
            b.extend((offset as u64).to_le_bytes());
            offset = align(offset + data.len() * 4);
        }
        b.resize(align(b.len()), 0);
        for (_, _, data) in tensors {
            b.extend(data.iter().flat_map(|v| v.to_le_bytes()));
            b.resize(align(b.len()), 0);
        }
        b
    }

    fn load(bytes: &[u8]) -> Result<LagunaModel> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laguna.gguf");
        std::fs::write(&path, bytes).unwrap();
        LagunaModel::from_gguf(&path)
    }

    fn reference_config() -> LagunaConfig {
        LagunaConfig::from_hf_json_str(&tiny_json(PER_HEAD)).unwrap()
    }

    #[test]
    fn a_gguf_file_loads_to_the_reference_config_and_logits() {
        let reference = reference_config();
        let mut model = load(&gguf(&metadata(), &gguf_tensors(&reference))).unwrap();

        // The file states no multiplier (it is derived from `factor`) and
        // stores epsilon as f32.
        let mut want = reference.clone();
        let LagunaRopeScaling::Yarn(p) = &mut want.full_rope.scaling else {
            panic!("the tiny config uses yarn");
        };
        p.attention_factor = None;
        want.rms_norm_eps = f64::from(1e-6_f32);
        assert_eq!(model.config, want);

        // The goldens were made with an explicit multiplier of 1.3.
        model.config = reference;
        let d = worst(&logits(&model), &PER_HEAD_LOGITS);
        println!("gguf worst difference {d:e}");
        assert!(d < TOL, "worst difference {d:e}");
    }

    #[test]
    fn bad_files_are_errors_that_name_the_problem() {
        let tensors = gguf_tensors(&reference_config());
        let expect = |meta: &[(&str, Value)], tensors: &[Named], needle: &str| {
            let e = load(&gguf(meta, tensors)).expect_err(needle);
            assert!(e.to_string().contains(needle), "{needle}: {e}");
        };
        let without = |key: &str| {
            let mut m = metadata();
            m.retain(|(k, _)| *k != key);
            m
        };
        expect(
            &without("laguna.expert_count"),
            &tensors,
            "laguna.expert_count",
        );
        let with = |key: &str, value: Value| {
            let mut m = without(key);
            let key = metadata()
                .iter()
                .map(|(k, _)| *k)
                .find(|k| *k == key)
                .unwrap();
            m.push((key, value));
            m
        };
        expect(
            &with("general.architecture", Value::String("llama".into())),
            &tensors,
            "general.architecture",
        );
        expect(
            &with("laguna.expert_gating_func", Value::U32(1)),
            &tensors,
            "expert_gating_func",
        );

        let name = "blk.2.ffn_up_exps.weight";
        let mut missing = tensors.clone();
        missing.retain(|t| t.0 != name);
        expect(&metadata(), &missing, name);

        // The same element count in another shape.
        let name = "blk.1.attn_q.weight";
        let mut swapped = tensors.clone();
        swapped
            .iter_mut()
            .find(|t| t.0 == name)
            .unwrap()
            .1
            .reverse();
        expect(&metadata(), &swapped, name);
    }

    /// A stack read from a file is the mapping's own bytes, not a copy of them.
    #[test]
    fn a_stacked_tensor_is_borrowed_from_the_mapping() {
        // Two experts of one output over 256 inputs: two Q4_K blocks.
        let data: Vec<u8> = (0..2 * fuel_graph::QuantType::Q4_K_M.bytes_per_block())
            .map(|i| (i % 251) as u8)
            .collect();
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend(3_u32.to_le_bytes());
        b.extend(1_u64.to_le_bytes()); // tensors
        b.extend(0_u64.to_le_bytes()); // metadata
        write_string(&mut b, "w").unwrap();
        b.extend(3_u32.to_le_bytes());
        for d in [256_u64, 1, 2] {
            b.extend(d.to_le_bytes());
        }
        b.extend(GgmlDType::Q4K.to_u32().to_le_bytes());
        b.extend(0_u64.to_le_bytes());
        b.resize(b.len().div_ceil(32) * 32, 0);
        let start = b.len();
        b.extend(&data);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stack.gguf");
        std::fs::write(&path, &b).unwrap();
        let mapped = MmapedContent::from_path(&path).unwrap();

        let w = Tensors(&mapped)
            .quantized_stack("w", 2, 1, 256)
            .unwrap()
            .expect("Q4_K is stacked");
        let in_map = mapped.bytes_at(start, data.len()).unwrap();
        assert_eq!(bytemuck::cast_slice::<u32, u8>(w.words()), in_map);
        assert_eq!(w.words().as_ptr().cast::<u8>(), in_map.as_ptr());
    }

    #[test]
    fn q4_k_and_q6_k_expert_tensors_stay_stacked() {
        let bytes = [1_u8, 2, 3, 4, 5, 6];
        for (dtype, want) in [
            (GgmlDType::Q4K, fuel_graph::QuantType::Q4_K_M),
            (GgmlDType::Q6K, fuel_graph::QuantType::Q6K),
        ] {
            let want = LagunaStackFormat::Quantized(want);
            assert_eq!(stacked_format(dtype, 512), Some(want));
            let w = LagunaStackedWeight::from_bytes(want, &bytes);
            assert_eq!(w.words(), [0x0403_0201, 0x0000_0605]);
        }
        assert_eq!(
            stacked_format(GgmlDType::BF16, 100),
            Some(LagunaStackFormat::Bf16)
        );
        // Formats without a stacked kernel, and rows that are not whole blocks.
        assert!(stacked_format(GgmlDType::F32, 512).is_none());
        assert!(stacked_format(GgmlDType::Q8_0, 512).is_none());
        assert!(stacked_format(GgmlDType::Q4K, 100).is_none());
    }

    #[test]
    fn linear_weights_keep_their_storage_type() {
        let bf16: Vec<u8> = (0..6_u16)
            .flat_map(|v| half::bf16::from_f32(f32::from(v)).to_bits().to_le_bytes())
            .collect();
        let w = linear_from_bytes(&bf16, GgmlDType::BF16, 2, 3, "w").unwrap();
        let WeightStorage::BF16(v) = w else {
            panic!("BF16 must stay BF16, got {w:?}");
        };
        let v: Vec<f32> = v.iter().map(|x| x.to_f32()).collect();
        assert_eq!(v, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

        // Two Q8_0 blocks: one per output row of 32 inputs.
        let q8 = vec![0_u8; 2 * fuel_graph::QuantType::Q8_0.bytes_per_block()];
        let w = linear_from_bytes(&q8, GgmlDType::Q8_0, 2, 32, "w").unwrap();
        assert!(
            matches!(w, WeightStorage::Ggml { .. }),
            "Q8_0 must stay quantized, got {w:?}"
        );
    }
}
