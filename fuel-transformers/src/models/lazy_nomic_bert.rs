// SPDX-License-Identifier: MIT OR Apache-2.0
//! NomicBert (nomic-embed-text-v1.x) ported to the lazy-graph API.
//!
//! Nussbaum et al. 2024. A BERT variant designed for text
//! embedding that swaps the standard BERT components in three
//! places:
//!
//!   1. **RoPE** instead of absolute position embeddings. The
//!      rotary base is small (`1000.0` rather than the LLM-typical
//!      `10000.0`) because the encoder is trained at relatively
//!      short sequence lengths. Both split-half and interleaved
//!      RoPE are supported via the `rotary_emb_interleaved`
//!      config flag. `rotary_emb_fraction` controls how many of
//!      the head-dim features get rotated; the remainder is
//!      passed through unchanged.
//!   2. **SwiGLU FFN**: `fc2(fc11(x) * silu(fc12(x)))`. `fc11`
//!      is the value path, `fc12` is the gate path. (The naming
//!      is inherited from the eager Fuel port and matches
//!      upstream weights.) The `n_inner` width is the gated MLP
//!      hidden dim, not `4 * n_embd`.
//!   3. **Fused QKV** projection (single `Wqkv` of shape
//!      `[n_embd, 3 * n_embd]`).
//!
//! Other distinctive bits:
//!
//!   - **Configurable biases** on QKV, output projection, fc11/fc12
//!     and fc2 — the upstream model uses `bias = false` everywhere
//!     but the eager port carries the booleans so we keep them.
//!   - **Optional token type embeddings** (`type_vocab_size > 0`).
//!   - **prenorm flag** picks between Pre-LN
//!     (`residual + sublayer(LN(x))`) and Post-LN
//!     (`LN(residual + sublayer(x))`). nomic-embed-text-v1.5
//!     uses post-LN; some variants enable prenorm.
//!
//! # Scope (v1)
//!
//! Forward-only, batch == 1, F32. Optional additive attention
//! mask of shape `(1, 1, seq, seq)` for padding masking. The
//! returned tensor is per-token hidden states `(1, seq, n_embd)`.
//! For text embeddings, mean-pool over the sequence dim using
//! the attention mask, then L2-normalize the result. v1 keeps
//! the pooling/normalization out of the model itself — they're
//! a one-liner on the caller side and trivially composable.

use crate::models::embedding_model::{EmbeddingModel, Pooling};
use crate::models::lazy_bert::pool;
use crate::models::lazy_bert::transpose;
use crate::models::lazy_glm4::apply_interleaved_partial_rope;
use fuel_ir::Shape;
use fuel_ir::error::Result;
use fuel_tensor::Device;
use fuel_tensor::{lazy::Tensor, lazy::WeightStorage};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NomicBertActivation {
    /// SwiGLU (default for nomic-embed-text-v1.x).
    SwiGlu,
    Gelu,
    Relu,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NomicBertConfig {
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    /// MLP hidden dim (gated SwiGLU hidden, NOT `4 * n_embd`).
    pub n_inner: usize,
    pub n_positions: usize,
    /// 0 disables token type embeddings.
    pub type_vocab_size: usize,
    pub layer_norm_epsilon: f64,
    /// Fraction of `head_dim` that gets rotated. The rest is
    /// passed through unchanged. v1.5 uses `1.0`.
    pub rotary_emb_fraction: f64,
    pub rotary_emb_base: f64,
    /// `true` → interleaved (GPT-J) RoPE; `false` → split-half
    /// (GPT-NeoX / LLaMA) RoPE.
    pub rotary_emb_interleaved: bool,
    pub qkv_proj_bias: bool,
    pub mlp_fc1_bias: bool,
    pub mlp_fc2_bias: bool,
    pub activation: NomicBertActivation,
    /// `true` → Pre-LN; `false` → Post-LN (BERT-shape).
    pub prenorm: bool,
}

impl NomicBertConfig {
    pub(crate) fn check_divisors(&self) -> fuel_ir::error::Result<()> {
        if self.n_head == 0 {
            fuel_ir::bail!("nomic_bert: n_head must be non-zero");
        }
        Ok(())
    }
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
    pub fn rotary_emb_dim(&self) -> usize {
        (self.head_dim() as f64 * self.rotary_emb_fraction) as usize
    }
    /// `nomic-ai/nomic-embed-text-v1.5` preset.
    pub fn nomic_embed_text_v1_5() -> Self {
        Self {
            vocab_size: 30528,
            n_embd: 768,
            n_head: 12,
            n_layer: 12,
            n_inner: 3072,
            n_positions: 8192,
            type_vocab_size: 2,
            layer_norm_epsilon: 1e-12,
            rotary_emb_fraction: 1.0,
            rotary_emb_base: 1000.0,
            rotary_emb_interleaved: false,
            qkv_proj_bias: false,
            mlp_fc1_bias: false,
            mlp_fc2_bias: false,
            activation: NomicBertActivation::SwiGlu,
            prenorm: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NomicBertLayerWeights {
    /// `[n_embd, 3 * n_embd]` fused QKV.
    pub wqkv: WeightStorage,
    pub wqkv_bias: Option<Arc<[f32]>>,
    /// `[n_embd, n_embd]` attention output projection.
    pub out_proj: WeightStorage,
    pub out_proj_bias: Option<Arc<[f32]>>,
    /// LayerNorm applied after attention residual (post-LN) or
    /// before attention sublayer (pre-LN).
    pub norm1_gain: Arc<[f32]>,
    pub norm1_bias: Arc<[f32]>,
    /// SwiGLU value path. `[n_embd, n_inner]`.
    pub fc11: WeightStorage,
    pub fc11_bias: Option<Arc<[f32]>>,
    /// SwiGLU gate path. `[n_embd, n_inner]`.
    pub fc12: WeightStorage,
    pub fc12_bias: Option<Arc<[f32]>>,
    /// MLP down-projection. `[n_inner, n_embd]`.
    pub fc2: WeightStorage,
    pub fc2_bias: Option<Arc<[f32]>>,
    /// LayerNorm applied after MLP residual (post-LN) or
    /// before MLP sublayer (pre-LN).
    pub norm2_gain: Arc<[f32]>,
    pub norm2_bias: Arc<[f32]>,
}

#[derive(Debug, Clone)]
pub struct NomicBertWeights {
    pub word_embedding: Arc<[f32]>,
    /// `None` when `type_vocab_size == 0`.
    pub token_type_embedding: Option<Arc<[f32]>>,
    pub embed_ln_gain: Arc<[f32]>,
    pub embed_ln_bias: Arc<[f32]>,
    pub layers: Vec<NomicBertLayerWeights>,
}

/// How attention is masked: the public additive band, or the padded-key select
/// that [`NomicBertModel::forward_batch`] builds.
#[derive(Clone, Copy)]
enum AttnMask<'a> {
    None,
    Additive(&'a Tensor),
    PaddedKeys(&'a Tensor),
}

impl<'a> From<Option<&'a Tensor>> for AttnMask<'a> {
    fn from(mask: Option<&'a Tensor>) -> Self {
        mask.map_or(Self::None, Self::Additive)
    }
}

#[derive(Debug, Clone)]
pub struct NomicBertModel {
    pub config: NomicBertConfig,
    pub weights: NomicBertWeights,
}

impl NomicBertModel {
    /// Run a forward pass.
    ///
    /// - `tokens`: input token ids, length `seq`.
    /// - `token_type_ids`: optional per-token type ids (length `seq`).
    ///   Defaults to all-zeros when the model has token type
    ///   embeddings; ignored otherwise.
    /// - `attention_mask`: optional additive mask of shape
    ///   `(1, 1, seq, seq)` with `0` for keep and `-inf` / large
    ///   negative for mask. Caller is responsible for building it.
    ///
    /// Returns per-token hidden states of shape `(1, seq, n_embd)`.
    pub fn forward(
        &self,
        tokens: &[u32],
        token_type_ids: Option<&[u32]>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        cfg.check_divisors()?;
        let weights = &self.weights;
        let seq = tokens.len();
        let batch = 1;
        if seq == 0 {
            fuel_ir::bail!("token sequence must be non-empty");
        }
        // GAP-308 (CONFIG_FIELD): input length vs config limit — reject, do not assert.
        if seq > cfg.n_positions {
            return Err(fuel_ir::error::Error::Msg(format!(
                "NomicBertModel: seq {seq} > n_positions {}",
                cfg.n_positions,
            ))
            .bt());
        }
        // GAP-281: a typed decline, not a panic. `head_dim()` is integer division,
        // so a config whose n_embd is not divisible by n_head violates this -- a
        // CONFIG property to reject, not an invariant to assert.
        if cfg.n_head * cfg.head_dim() != cfg.n_embd {
            return Err(
                fuel_ir::error::Error::Msg("n_head * head_dim must equal n_embd".into()).bt(),
            );
        }

        // ---- Embeddings -----------------------------------------------------
        let word_emb_t = Tensor::from_f32(
            weights.word_embedding.clone(),
            Shape::from_dims(&[cfg.vocab_size, cfg.n_embd]),
            &Device::cpu(),
        )?;
        let token_ids = word_emb_t.const_u32_like(tokens.to_vec(), Shape::from_dims(&[seq]))?;
        let mut embeds = word_emb_t
            .index_select(0_usize, &token_ids)?
            .reshape(Shape::from_dims(&[batch, seq, cfg.n_embd]))?;

        if let Some(tte) = &weights.token_type_embedding {
            let tte_t = word_emb_t.const_f32_like(
                Arc::clone(tte),
                Shape::from_dims(&[cfg.type_vocab_size, cfg.n_embd]),
            )?;
            let tt_ids: Vec<u32> = match token_type_ids {
                Some(ids) => {
                    if ids.len() != seq {
                        fuel_ir::bail!(
                            "token_type_ids length {} must match tokens length {seq}",
                            ids.len()
                        );
                    }
                    ids.to_vec()
                }
                None => vec![0; seq],
            };
            let tt_id_t = word_emb_t.const_u32_like(tt_ids, Shape::from_dims(&[seq]))?;
            let tt_emb = tte_t
                .index_select(0_usize, &tt_id_t)?
                .reshape(Shape::from_dims(&[batch, seq, cfg.n_embd]))?;
            embeds = embeds.add(&tt_emb)?;
        }

        let mut h = embeds.layer_norm_affine(
            std::sync::Arc::clone(&weights.embed_ln_gain),
            std::sync::Arc::clone(&weights.embed_ln_bias),
            cfg.layer_norm_epsilon,
        )?;

        // ---- RoPE tables ----------------------------------------------------
        let rope_dim = cfg.rotary_emb_dim();
        let (rope_cos, rope_sin) = h.rope_tables_const(cfg.rotary_emb_base, 0, seq, rope_dim);

        // ---- Encoder blocks -------------------------------------------------
        for layer in &weights.layers {
            h = self.apply_layer(&h, layer, &rope_cos, &rope_sin, attention_mask.into())?;
        }
        Ok(h)
    }

    /// Forward pass over a batch of sequences, right-padded to the longest.
    /// Returns `[batch, longest, n_embd]`. Padded positions are never attended
    /// to; the hidden states AT padded positions are meaningless and the caller
    /// must not pool them. Token types are all zero. An empty batch, an empty
    /// row or a row longer than `n_positions` is a typed error.
    pub fn forward_batch(&self, batch: &[&[u32]]) -> Result<Tensor> {
        let cfg = &self.config;
        cfg.check_divisors()?;
        let weights = &self.weights;
        let b = batch.len();
        if b == 0 || batch.iter().any(|row| row.is_empty()) {
            fuel_ir::bail!("NomicBertModel: empty batch or empty sequence");
        }
        let seq = batch.iter().map(|row| row.len()).max().unwrap_or(0);
        if seq > cfg.n_positions {
            fuel_ir::bail!(
                "NomicBertModel: seq {seq} > n_positions {}",
                cfg.n_positions
            );
        }
        if cfg.n_head * cfg.head_dim() != cfg.n_embd {
            fuel_ir::bail!("n_head * head_dim must equal n_embd");
        }
        let mut ids = Vec::with_capacity(b * seq);
        for row in batch {
            ids.extend_from_slice(row);
            ids.resize(ids.len() + seq - row.len(), 0);
        }
        let n = b * seq;

        let word_emb = Tensor::from_f32(
            weights.word_embedding.clone(),
            Shape::from_dims(&[cfg.vocab_size, cfg.n_embd]),
            &Device::cpu(),
        )?;
        let ids = word_emb.const_u32_like(ids, Shape::from_dims(&[n]))?;
        let mut embeds = word_emb.index_select(0_usize, &ids)?;
        if let Some(tte) = &weights.token_type_embedding {
            let tte = word_emb.const_f32_like(
                Arc::clone(tte),
                Shape::from_dims(&[cfg.type_vocab_size, cfg.n_embd]),
            )?;
            let types = word_emb.const_u32_like(vec![0; n], Shape::from_dims(&[n]))?;
            embeds = embeds.add(&tte.index_select(0_usize, &types)?)?;
        }
        let mut h = embeds
            .reshape(Shape::from_dims(&[b, seq, cfg.n_embd]))?
            .layer_norm_affine(
                Arc::clone(&weights.embed_ln_gain),
                Arc::clone(&weights.embed_ln_bias),
                cfg.layer_norm_epsilon,
            )?;

        // A Bool `[batch, heads, seq, seq]` mask, true at padded KEYS.
        let pad = if batch.iter().all(|row| row.len() == seq) {
            None
        } else {
            // f32 flags: the CPU backend compares floats, not U32.
            let flags: Vec<f32> = batch
                .iter()
                .flat_map(|row| (0..seq).map(|i| if i >= row.len() { 1.0 } else { 0.0 }))
                .collect();
            let shape = Shape::from_dims(&[b, 1, 1, seq]);
            let flags = word_emb.const_f32_like(flags, shape.clone())?;
            let one = word_emb.const_f32_like(vec![1.0_f32; n], shape)?;
            Some(
                flags
                    .eq(&one)?
                    .broadcast_to(Shape::from_dims(&[b, cfg.n_head, seq, seq]))?,
            )
        };
        let mask = pad.as_ref().map_or(AttnMask::None, AttnMask::PaddedKeys);

        let (rope_cos, rope_sin) =
            h.rope_tables_const(cfg.rotary_emb_base, 0, seq, cfg.rotary_emb_dim());
        for layer in &weights.layers {
            h = self.apply_layer(&h, layer, &rope_cos, &rope_sin, mask)?;
        }
        Ok(h)
    }

    /// Extract per-token features at the requested layer
    /// indices. Output shape per layer:
    /// `(1, seq, n_embd)`. NomicBert defaults to post-LN
    /// (the public release uses `prenorm: false`); with
    /// `prenorm: true` the captures are pre-LN features
    /// instead. Either way, each capture is the OUTPUT of
    /// the requested encoder layer.
    ///
    /// Layer-id contract: 0-based, strictly increasing, all in
    /// `[0, n_layer)`. Same shape contract as the BERT and
    /// DistilBERT hooks. The optional `token_type_ids` and
    /// `attention_mask` parameters thread through identically
    /// to `forward`.
    ///
    /// # Use cases
    ///
    ///   - **Multi-layer features** for `nomic-ai/nomic-embed-text-v1.5`
    ///     and similar Matryoshka-trained embedding models. The
    ///     v1.5 release exposes 6 output dimensions trained
    ///     jointly; some retrieval pipelines additionally
    ///     concat layer-N hidden states for better recall at
    ///     low embedding dims.
    ///   - **Layer-wise probing** of the RoPE-equipped
    ///     BERT-family backbone.
    pub fn forward_intermediate_layers(
        &self,
        tokens: &[u32],
        layer_ids: &[usize],
        token_type_ids: Option<&[u32]>,
        attention_mask: Option<&Tensor>,
    ) -> Result<Vec<Tensor>> {
        let cfg = &self.config;
        cfg.check_divisors()?;
        let weights = &self.weights;
        let seq = tokens.len();
        let batch = 1;
        if seq == 0 {
            fuel_ir::bail!("token sequence must be non-empty");
        }
        // GAP-308 (CONFIG_FIELD): input length vs config limit — reject, do not assert.
        if seq > cfg.n_positions {
            return Err(fuel_ir::error::Error::Msg(format!(
                "NomicBertModel: seq {seq} > n_positions {}",
                cfg.n_positions,
            ))
            .bt());
        }
        // GAP-281: a typed decline, not a panic. `head_dim()` is integer division,
        // so a config whose n_embd is not divisible by n_head violates this -- a
        // CONFIG property to reject, not an invariant to assert.
        if cfg.n_head * cfg.head_dim() != cfg.n_embd {
            return Err(
                fuel_ir::error::Error::Msg("n_head * head_dim must equal n_embd".into()).bt(),
            );
        }
        if layer_ids.is_empty() {
            fuel_ir::bail!("layer_ids must not be empty");
        }
        for w in layer_ids.windows(2) {
            if w[0] >= w[1] {
                fuel_ir::bail!("layer_ids must be strictly increasing");
            }
        }
        let depth = weights.layers.len();
        if *layer_ids.last().unwrap() >= depth {
            fuel_ir::bail!("layer_ids must all be in [0, n_layer = {depth})");
        }

        let word_emb_t = Tensor::from_f32(
            weights.word_embedding.clone(),
            Shape::from_dims(&[cfg.vocab_size, cfg.n_embd]),
            &Device::cpu(),
        )?;
        let token_ids = word_emb_t.const_u32_like(tokens.to_vec(), Shape::from_dims(&[seq]))?;
        let mut embeds = word_emb_t
            .index_select(0_usize, &token_ids)?
            .reshape(Shape::from_dims(&[batch, seq, cfg.n_embd]))?;
        if let Some(tte) = &weights.token_type_embedding {
            let tte_t = word_emb_t.const_f32_like(
                Arc::clone(tte),
                Shape::from_dims(&[cfg.type_vocab_size, cfg.n_embd]),
            )?;
            let tt_ids: Vec<u32> = match token_type_ids {
                Some(ids) => {
                    if ids.len() != seq {
                        fuel_ir::bail!(
                            "token_type_ids length {} must match tokens length {seq}",
                            ids.len()
                        );
                    }
                    ids.to_vec()
                }
                None => vec![0; seq],
            };
            let tt_id_t = word_emb_t.const_u32_like(tt_ids, Shape::from_dims(&[seq]))?;
            let tt_emb = tte_t
                .index_select(0_usize, &tt_id_t)?
                .reshape(Shape::from_dims(&[batch, seq, cfg.n_embd]))?;
            embeds = embeds.add(&tt_emb)?;
        }
        let mut h = embeds.layer_norm_affine(
            std::sync::Arc::clone(&weights.embed_ln_gain),
            std::sync::Arc::clone(&weights.embed_ln_bias),
            cfg.layer_norm_epsilon,
        )?;

        let rope_dim = cfg.rotary_emb_dim();
        let (rope_cos, rope_sin) = h.rope_tables_const(cfg.rotary_emb_base, 0, seq, rope_dim);

        let mut out = Vec::with_capacity(layer_ids.len());
        let mut next_capture = 0;
        for (idx, layer) in weights.layers.iter().enumerate() {
            h = self.apply_layer(&h, layer, &rope_cos, &rope_sin, attention_mask.into())?;
            if next_capture < layer_ids.len() && layer_ids[next_capture] == idx {
                out.push(h.clone());
                next_capture += 1;
            }
        }
        Ok(out)
    }

    fn apply_layer(
        &self,
        x: &Tensor,
        layer: &NomicBertLayerWeights,
        rope_cos: &Tensor,
        rope_sin: &Tensor,
        attention_mask: AttnMask<'_>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        if cfg.prenorm {
            // Pre-LN: y = x + attn(LN(x)); z = y + ffn(LN(y)).
            let x_norm = x.layer_norm_affine(
                std::sync::Arc::clone(&layer.norm1_gain),
                std::sync::Arc::clone(&layer.norm1_bias),
                cfg.layer_norm_epsilon,
            )?;
            let attn = self.attention(&x_norm, layer, rope_cos, rope_sin, attention_mask)?;
            let y = x.add(&attn)?;
            let y_norm = y.layer_norm_affine(
                std::sync::Arc::clone(&layer.norm2_gain),
                std::sync::Arc::clone(&layer.norm2_bias),
                cfg.layer_norm_epsilon,
            )?;
            let mlp = self.mlp(&y_norm, layer)?;
            y.add(&mlp)
        } else {
            // Post-LN (BERT-shape): y = LN(x + attn(x)); z = LN(y + ffn(y)).
            let attn = self.attention(x, layer, rope_cos, rope_sin, attention_mask)?;
            let y = x.add(&attn)?.layer_norm_affine(
                std::sync::Arc::clone(&layer.norm1_gain),
                std::sync::Arc::clone(&layer.norm1_bias),
                cfg.layer_norm_epsilon,
            )?;
            let mlp = self.mlp(&y, layer)?;
            Ok(y.add(&mlp)?.layer_norm_affine(
                std::sync::Arc::clone(&layer.norm2_gain),
                std::sync::Arc::clone(&layer.norm2_bias),
                cfg.layer_norm_epsilon,
            )?)
        }
    }

    fn attention(
        &self,
        x: &Tensor,
        layer: &NomicBertLayerWeights,
        rope_cos: &Tensor,
        rope_sin: &Tensor,
        attention_mask: AttnMask<'_>,
    ) -> Result<Tensor> {
        let cfg = &self.config;
        let dims = x.shape();
        let dims = dims.dims();
        let batch = dims[0];
        let seq = dims[1];
        let d = cfg.n_embd;
        let n_heads = cfg.n_head;
        let head_dim = cfg.head_dim();

        let qkv = layer.wqkv.apply_linear(x, d, 3 * d)?;
        let qkv = qkv.add_optional_trailing_bias(layer.wqkv_bias.as_ref())?;
        // (batch, seq, 3 * d) → split Q / K / V on last dim.
        let q = qkv.slice(2_usize, 0, d)?;
        let k = qkv.slice(2_usize, d, d)?;
        let v = qkv.slice(2_usize, 2 * d, d)?;

        let _ = (batch, seq);
        let q = q.split_heads(n_heads, head_dim)?;
        let k = k.split_heads(n_heads, head_dim)?;
        let v = v.split_heads(n_heads, head_dim)?;

        // RoPE on the rotary prefix.
        let rope_dim = cfg.rotary_emb_dim();
        let q_r = apply_rope(
            &q,
            rope_cos,
            rope_sin,
            head_dim,
            rope_dim,
            cfg.rotary_emb_interleaved,
        )?;
        let k_r = apply_rope(
            &k,
            rope_cos,
            rope_sin,
            head_dim,
            rope_dim,
            cfg.rotary_emb_interleaved,
        )?;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = q_r.matmul(&k_r.transpose()?)?.mul_scalar(scale);
        let scores = match attention_mask {
            AttnMask::None => scores,
            AttnMask::Additive(mask) => scores.broadcast_add(mask)?,
            AttnMask::PaddedKeys(mask) => {
                scores.masked_fill(mask, fuel_ir::Scalar::F32(f32::NEG_INFINITY))?
            }
        };
        let probs = scores.softmax_last_dim()?;
        let ctx = probs.matmul(&v)?;
        let merged = ctx.merge_heads()?;
        let out = layer.out_proj.apply_linear(&merged, d, d)?;
        out.add_optional_trailing_bias(layer.out_proj_bias.as_ref())
    }

    fn mlp(&self, x: &Tensor, layer: &NomicBertLayerWeights) -> Result<Tensor> {
        let cfg = &self.config;
        let d = cfg.n_embd;
        let h = cfg.n_inner;
        match cfg.activation {
            NomicBertActivation::SwiGlu => {
                let val = layer.fc11.apply_linear(x, d, h)?;
                let val = val.add_optional_trailing_bias(layer.fc11_bias.as_ref())?;
                let gate = layer.fc12.apply_linear(x, d, h)?;
                let gate = gate.add_optional_trailing_bias(layer.fc12_bias.as_ref())?;
                let inner = val.mul(&gate.silu())?;
                let down = layer.fc2.apply_linear(&inner, h, d)?;
                down.add_optional_trailing_bias(layer.fc2_bias.as_ref())
            }
            NomicBertActivation::Gelu => {
                let up = layer.fc11.apply_linear(x, d, h)?;
                let up = up.add_optional_trailing_bias(layer.fc11_bias.as_ref())?;
                let act = up.gelu();
                let down = layer.fc2.apply_linear(&act, h, d)?;
                down.add_optional_trailing_bias(layer.fc2_bias.as_ref())
            }
            NomicBertActivation::Relu => {
                let up = layer.fc11.apply_linear(x, d, h)?;
                let up = up.add_optional_trailing_bias(layer.fc11_bias.as_ref())?;
                let act = up.relu();
                let down = layer.fc2.apply_linear(&act, h, d)?;
                down.add_optional_trailing_bias(layer.fc2_bias.as_ref())
            }
        }
    }
}

fn apply_rope(
    qk: &Tensor,
    rope_cos: &Tensor,
    rope_sin: &Tensor,
    head_dim: usize,
    rope_dim: usize,
    interleaved: bool,
) -> Result<Tensor> {
    if rope_dim == 0 {
        return Ok(qk.clone());
    }
    if interleaved {
        return apply_interleaved_partial_rope(qk, rope_cos, rope_sin, head_dim, rope_dim);
    }
    if rope_dim == head_dim {
        return qk.rope_with_tables(rope_cos, rope_sin);
    }
    // Split-half partial rope: rotate the first rope_dim features,
    // pass the rest through unchanged.
    let shape = qk.shape();
    shape
        .dims4()
        .map_err(|e| e.context("nomic_bert::apply_rope: qk"))?;
    let pass_dim = head_dim - rope_dim;
    let rot = qk.slice(3_usize, 0, rope_dim)?;
    let pass = qk.slice(3_usize, rope_dim, pass_dim)?;
    let rotated = rot.rope_with_tables(rope_cos, rope_sin)?;
    rotated.concat(&pass, 3_usize)
}

// ---- HuggingFace safetensors loader ----------------------------------------

impl NomicBertWeights {
    /// Load Nomic-BERT (nomic-ai/nomic-embed-text-v1*) weights from HF safetensors.
    /// Tensor names follow the upstream layout under `embeddings.*` and
    /// `encoder.layer.{i}.*` (no `model.` / `bert.` prefix).
    pub fn load_from_mmapped(
        st: &fuel_formats::safetensors::MmapedSafetensors,
        cfg: &NomicBertConfig,
    ) -> Result<Self> {
        use fuel_tensor::{
            lazy::load_tensor_as_f32, lazy::load_transposed_matrix_preserve_dtype as ltm,
        };
        let h = cfg.n_embd;
        let inter = cfg.n_inner;

        let word_embedding =
            Arc::from(load_tensor_as_f32(st, "embeddings.word_embeddings.weight")?);
        let token_type_embedding = if cfg.type_vocab_size > 0 {
            load_tensor_as_f32(st, "embeddings.token_type_embeddings.weight")
                .ok()
                .map(Arc::from)
        } else {
            None
        };
        let embed_ln_gain = Arc::from(load_tensor_as_f32(st, "emb_ln.weight")?);
        let embed_ln_bias = Arc::from(load_tensor_as_f32(st, "emb_ln.bias")?);

        let opt_bias = |name: String| -> Option<Arc<[f32]>> {
            load_tensor_as_f32(st, &name).ok().map(Arc::from)
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("encoder.layers.{i}");
            let wqkv = ltm(st, &format!("{p}.attn.Wqkv.weight"), 3 * h, h)?;
            let wqkv_bias = if cfg.qkv_proj_bias {
                opt_bias(format!("{p}.attn.Wqkv.bias"))
            } else {
                None
            };
            let out_proj = ltm(st, &format!("{p}.attn.out_proj.weight"), h, h)?;
            let out_proj_bias = opt_bias(format!("{p}.attn.out_proj.bias"));
            let norm1_gain = Arc::from(load_tensor_as_f32(st, &format!("{p}.norm1.weight"))?);
            let norm1_bias = Arc::from(load_tensor_as_f32(st, &format!("{p}.norm1.bias"))?);
            // Nomic SwiGLU stores fc11/fc12 separately.
            let fc11 = ltm(st, &format!("{p}.mlp.fc11.weight"), inter, h)?;
            let fc11_bias = if cfg.mlp_fc1_bias {
                opt_bias(format!("{p}.mlp.fc11.bias"))
            } else {
                None
            };
            let fc12 = ltm(st, &format!("{p}.mlp.fc12.weight"), inter, h)?;
            let fc12_bias = if cfg.mlp_fc1_bias {
                opt_bias(format!("{p}.mlp.fc12.bias"))
            } else {
                None
            };
            let fc2 = ltm(st, &format!("{p}.mlp.fc2.weight"), h, inter)?;
            let fc2_bias = if cfg.mlp_fc2_bias {
                opt_bias(format!("{p}.mlp.fc2.bias"))
            } else {
                None
            };
            let norm2_gain = Arc::from(load_tensor_as_f32(st, &format!("{p}.norm2.weight"))?);
            let norm2_bias = Arc::from(load_tensor_as_f32(st, &format!("{p}.norm2.bias"))?);
            layers.push(NomicBertLayerWeights {
                wqkv,
                wqkv_bias,
                out_proj,
                out_proj_bias,
                norm1_gain,
                norm1_bias,
                fc11,
                fc11_bias,
                fc12,
                fc12_bias,
                fc2,
                fc2_bias,
                norm2_gain,
                norm2_bias,
            });
        }

        Ok(Self {
            word_embedding,
            token_type_embedding,
            embed_ln_gain,
            embed_ln_bias,
            layers,
        })
    }
}

// ---- GGUF encoder embeddings (ROADMAP row 173, slice 3) --------------------

/// A Nomic-BERT encoder loaded from a GGUF file plus the pooling its metadata
/// names.
#[derive(Debug, Clone)]
pub struct NomicBertGguf {
    pub model: NomicBertModel,
    pub pooling: Pooling,
    /// L2-normalise each pooled vector. The GGUF names no such setting, so
    /// loading sets `true`; set `false` for a model whose own configuration
    /// wants the raw pooled vector.
    pub normalize: bool,
}

impl NomicBertGguf {
    /// Load a `nomic-bert`-architecture GGUF (nomic-embed-text v1 / v1.5).
    /// Weights are dequantised to f32 at load; tensor names are llama.cpp's.
    /// The file has no position table (RoPE), a fused `attn_qkv` and a gated
    /// FFN (`ffn_up` times `silu(ffn_gate)`).
    pub fn from_gguf<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        Self::load(path.as_ref(), false)
    }

    /// [`Self::from_gguf`], but a linear weight stored as F16 in the file is
    /// held as [`WeightStorage::F16`] (half the size) instead of being widened
    /// to f32. Every other tensor, and a linear weight of any other file type,
    /// loads as f32. Tested on the CPU. Not measured: speed against the f32
    /// weights, and what the executor holds while running.
    pub fn from_gguf_keep_f16<P: AsRef<std::path::Path>>(path: P) -> Result<Self> {
        Self::load(path.as_ref(), true)
    }

    fn load(path: &std::path::Path, keep_f16: bool) -> Result<Self> {
        use fuel_loaders::quantized::GgmlDType;
        use fuel_loaders::quantized::gguf_mmap::MmapedContent;
        let mc = MmapedContent::from_path(path)?;
        let content = mc.content();
        let md = &content.metadata;
        let get = |k: &str| {
            md.get(k).ok_or_else(|| {
                fuel_ir::error::Error::Msg(format!("gguf metadata: missing key {k:?}"))
            })
        };
        let arch = get("general.architecture")?.to_string()?;
        if arch != "nomic-bert" {
            fuel_ir::bail!(
                "gguf nomic-bert: architecture {arch:?} is not supported (only \"nomic-bert\")"
            );
        }
        if get("nomic-bert.attention.causal")?.to_bool()? {
            fuel_ir::bail!("gguf nomic-bert: causal attention is not supported");
        }
        let u = |k: &str| -> Result<usize> { Ok(get(k)?.to_u32()? as usize) };
        let h = u("nomic-bert.embedding_length")?;
        let n_layer = u("nomic-bert.block_count")?;
        let n_inner = u("nomic-bert.feed_forward_length")?;
        let n_head = u("nomic-bert.attention.head_count")?;
        let n_positions = u("nomic-bert.context_length")?;
        let eps = get("nomic-bert.attention.layer_norm_epsilon")?.to_f32()? as f64;
        let rope_base = get("nomic-bert.rope.freq_base")?.to_f32()? as f64;
        let pooling = Pooling::from_gguf_code(get("nomic-bert.pooling_type")?.to_u32()?)?;

        let data_off = content.tensor_data_offset as usize;
        let load = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let info = content
                .tensor_infos
                .get(name)
                .ok_or_else(|| content.missing_tensor_error(name))?;
            let elems = info.shape.elem_count();
            let len = elems / info.ggml_dtype.block_size() * info.ggml_dtype.type_size();
            let bytes = mc.bytes_at(data_off + info.offset as usize, len)?;
            let v = fuel_quantized::dequant_ggml_bytes(bytes, info.ggml_dtype, name)?;
            Ok((v, info.shape.dims().to_vec()))
        };
        let vec_of = |name: &str, n: usize| -> Result<Arc<[f32]>> {
            let (v, _) = load(name)?;
            if v.len() != n {
                fuel_ir::bail!(
                    "gguf nomic-bert: {name:?} has {} elements, expected {n}",
                    v.len()
                );
            }
            Ok(Arc::from(v))
        };
        // [out, in] in the file; `x @ w` wants [in, out].
        let linear = |name: &str, out_f: usize, in_f: usize| -> Result<WeightStorage> {
            let info = content
                .tensor_infos
                .get(name)
                .ok_or_else(|| content.missing_tensor_error(name))?;
            let dims = info.shape.dims();
            if dims != [out_f, in_f] {
                fuel_ir::bail!(
                    "gguf nomic-bert: {name:?} has dims {dims:?}, expected [{out_f}, {in_f}]"
                );
            }
            if keep_f16 && info.ggml_dtype == GgmlDType::F16 {
                let bytes = mc.bytes_at(data_off + info.offset as usize, out_f * in_f * 2)?;
                let flat: Vec<half::f16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::f16::from_le_bytes(*c))
                    .collect();
                return Ok(WeightStorage::F16(transpose(&flat, out_f, in_f).into()));
            }
            let (flat, _) = load(name)?;
            Ok(WeightStorage::F32(transpose(&flat, out_f, in_f).into()))
        };

        let (word, wdims) = load("token_embd.weight")?;
        let vocab = *wdims.first().ok_or_else(|| {
            fuel_ir::error::Error::Msg("gguf nomic-bert: token_embd has no dims".into())
        })?;
        if word.len() != vocab * h {
            fuel_ir::bail!(
                "gguf nomic-bert: token_embd has {} elements, expected {}",
                word.len(),
                vocab * h
            );
        }
        let (types, tdims) = load("token_types.weight")?;
        let type_vocab_size = *tdims.first().unwrap_or(&0);
        if type_vocab_size == 0 || types.len() != type_vocab_size * h {
            fuel_ir::bail!("gguf nomic-bert: token_types has dims {tdims:?}");
        }
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}");
            layers.push(NomicBertLayerWeights {
                wqkv: linear(&format!("{p}.attn_qkv.weight"), 3 * h, h)?,
                wqkv_bias: None,
                out_proj: linear(&format!("{p}.attn_output.weight"), h, h)?,
                out_proj_bias: None,
                norm1_gain: vec_of(&format!("{p}.attn_output_norm.weight"), h)?,
                norm1_bias: vec_of(&format!("{p}.attn_output_norm.bias"), h)?,
                fc11: linear(&format!("{p}.ffn_up.weight"), n_inner, h)?,
                fc11_bias: None,
                fc12: linear(&format!("{p}.ffn_gate.weight"), n_inner, h)?,
                fc12_bias: None,
                fc2: linear(&format!("{p}.ffn_down.weight"), h, n_inner)?,
                fc2_bias: None,
                norm2_gain: vec_of(&format!("{p}.layer_output_norm.weight"), h)?,
                norm2_bias: vec_of(&format!("{p}.layer_output_norm.bias"), h)?,
            });
        }
        Ok(Self {
            model: NomicBertModel {
                config: NomicBertConfig {
                    vocab_size: vocab,
                    n_embd: h,
                    n_head,
                    n_layer,
                    n_inner,
                    n_positions,
                    type_vocab_size,
                    layer_norm_epsilon: eps,
                    rotary_emb_fraction: 1.0,
                    rotary_emb_base: rope_base,
                    rotary_emb_interleaved: false,
                    qkv_proj_bias: false,
                    mlp_fc1_bias: false,
                    mlp_fc2_bias: false,
                    activation: NomicBertActivation::SwiGlu,
                    prenorm: false,
                },
                weights: NomicBertWeights {
                    word_embedding: Arc::from(word),
                    token_type_embedding: Some(Arc::from(types)),
                    embed_ln_gain: vec_of("token_embd_norm.weight", h)?,
                    embed_ln_bias: vec_of("token_embd_norm.bias", h)?,
                    layers,
                },
            },
            pooling,
            normalize: true,
        })
    }

    /// Embed ONE sequence of token ids (special tokens included by the caller):
    /// forward, pool per [`Self::pooling`], then L2-normalise if [`Self::normalize`].
    pub fn embed(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let mut out = self.embed_batch(&[token_ids])?;
        out.pop()
            .ok_or_else(|| fuel_ir::error::Error::Msg("NomicBertGguf::embed: no output".into()))
    }

    /// [`Self::embed`] with the forward pass realized on `device`. Pooling and
    /// normalisation run on the host.
    pub fn embed_on(
        &self,
        token_ids: &[u32],
        device: &fuel_tensor::Device,
    ) -> fuel_ir::error::Result<Vec<f32>> {
        let mut out = self.embed_batch_on(&[token_ids], device)?;
        out.pop()
            .ok_or_else(|| fuel_ir::error::Error::Msg("NomicBertGguf::embed_on: no output".into()))
    }

    /// [`Self::embed`] over several sequences in one padded forward pass.
    /// Pooling reads only each row's own positions.
    pub fn embed_batch(&self, batch: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_on(batch, &fuel_tensor::Device::cpu())
    }

    /// [`Self::embed_batch`] with the forward pass realized on `device`.
    pub fn embed_batch_on(
        &self,
        batch: &[&[u32]],
        device: &fuel_tensor::Device,
    ) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.model.config;
        if let Some(id) = batch
            .iter()
            .flat_map(|row| row.iter())
            .find(|&&id| id as usize >= cfg.vocab_size)
        {
            fuel_ir::bail!(
                "NomicBertGguf: token id {id} is outside the vocabulary of {}",
                cfg.vocab_size
            );
        }
        let h = cfg.n_embd;
        let forward = self.model.forward_batch(batch)?;
        let out = forward.graph_tensor();
        let graph = out.graph().clone();
        let hidden =
            fuel_tensor::pipelined_bridge::realize_one_as::<f32>(&graph, out.id(), device)?;
        let seq = batch.iter().map(|row| row.len()).max().unwrap_or(0);
        if hidden.len() != batch.len() * seq * h {
            fuel_ir::bail!(
                "NomicBertGguf: forward returned {} floats, expected {}",
                hidden.len(),
                batch.len() * seq * h
            );
        }
        batch
            .iter()
            .zip(hidden.chunks_exact(seq * h))
            .map(|(row, states)| pool(self.pooling, &states[..row.len() * h], h, self.normalize))
            .collect()
    }
}

impl EmbeddingModel for NomicBertGguf {
    fn embed_batch(&self, batch: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        NomicBertGguf::embed_batch(self, batch)
    }

    fn hidden_size(&self) -> usize {
        self.model.config.n_embd
    }

    fn max_position(&self) -> usize {
        self.model.config.n_positions
    }

    fn pooling(&self) -> Pooling {
        self.pooling
    }

    fn normalized(&self) -> bool {
        self.normalize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_of(n: usize, next: &mut dyn FnMut() -> f32) -> Arc<[f32]> {
        Arc::from((0..n).map(|_| next()).collect::<Vec<_>>())
    }

    /// GAP-281: the head-count x per-head-dim == model-dim relation must DECLINE with
    /// a typed error, not panic. "Never panic on production paths."
    ///
    /// `head_dim()` is integer division, so the relation breaks whenever the model dim
    /// is not divisible by the head count. 6 heads over a dim of 16 gives 16/6 == 2 and
    /// 6 * 2 == 12 != 16.
    ///
    /// Born-red: against the production `assert!` this FAILS BY PANIC.
    #[test]
    fn head_dim_mismatch_declines_rather_than_panicking() {
        let valid = tiny_cfg();
        let tokens: Vec<u32> = vec![1, 2, 3];

        // POSITIVE CONTROL: the conforming config must SUCCEED, or the Err below is
        // satisfied by a fixture that is merely broken.
        let good = NomicBertModel {
            config: valid.clone(),
            weights: tiny_weights(&valid),
        };
        good.forward(&tokens, None, None)
            .expect("control: the conforming config must still run");

        let mut bad = valid.clone();
        bad.n_head = 6;
        let model = NomicBertModel {
            config: bad,
            weights: tiny_weights(&valid),
        };
        let err = model
            .forward(&tokens, None, None)
            .expect_err("a non-divisible head count must DECLINE, not panic");
        let msg = format!("{err}");
        assert!(
            msg.contains("head_dim") && msg.contains("n_embd"),
            "the decline must name the relation it rejected, got: {msg}"
        );
    }

    /// GAP-308 born-red: a sequence longer than `n_positions` is REJECTED with a
    /// typed error, not a panic. Asserts the error MESSAGE (the `n_positions`
    /// fragment), not `is_err()`: the decline returns before any graph op, so
    /// with it removed `forward` would return an `Ok` handle to an invalid
    /// unrealized graph and an `is_err()`-only test would pass on it.
    #[test]
    fn forward_declines_seq_over_n_positions() {
        let mut cfg = tiny_cfg();
        cfg.n_positions = 4;
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        // POSITIVE CONTROL: seq <= n_positions must run, else the Err below could be a broken fixture.
        let short: Vec<u32> = (0..3).collect();
        model
            .forward(&short, None, None)
            .expect("control: seq <= n_positions must run");
        let long: Vec<u32> = (0..8).collect(); // seq = 8 > 4
        let err = model.forward(&long, None, None).unwrap_err();
        assert!(
            format!("{err}").contains("n_positions"),
            "forward must decline seq > n_positions; got: {err}"
        );
        let err2 = model
            .forward_intermediate_layers(&long, &[0], None, None)
            .unwrap_err();
        assert!(
            format!("{err2}").contains("n_positions"),
            "forward_intermediate_layers must decline too; got: {err2}"
        );
    }

    fn tiny_cfg() -> NomicBertConfig {
        NomicBertConfig {
            vocab_size: 32,
            n_embd: 16,
            n_head: 4,
            n_layer: 2,
            n_inner: 24,
            n_positions: 16,
            type_vocab_size: 2,
            layer_norm_epsilon: 1e-12,
            rotary_emb_fraction: 1.0,
            rotary_emb_base: 1000.0,
            rotary_emb_interleaved: false,
            qkv_proj_bias: false,
            mlp_fc1_bias: false,
            mlp_fc2_bias: false,
            activation: NomicBertActivation::SwiGlu,
            prenorm: false,
        }
    }

    fn tiny_weights(cfg: &NomicBertConfig) -> NomicBertWeights {
        let mut s: u32 = 13579;
        let next = move || -> f32 {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) as u16 as f32 / 65535.0 - 0.5) * 0.05
        };
        let mut nb: Box<dyn FnMut() -> f32> = Box::new(next);
        let d = cfg.n_embd;
        let n_inner = cfg.n_inner;
        let word_embedding = vec_of(cfg.vocab_size * d, &mut *nb);
        let token_type_embedding = if cfg.type_vocab_size > 0 {
            Some(vec_of(cfg.type_vocab_size * d, &mut *nb))
        } else {
            None
        };
        let embed_ln_gain = Arc::from(vec![1.0_f32; d]);
        let embed_ln_bias = Arc::from(vec![0.0_f32; d]);

        let layers: Vec<NomicBertLayerWeights> = (0..cfg.n_layer)
            .map(|_| NomicBertLayerWeights {
                wqkv: WeightStorage::F32(vec_of(d * 3 * d, &mut *nb)),
                wqkv_bias: if cfg.qkv_proj_bias {
                    Some(vec_of(3 * d, &mut *nb))
                } else {
                    None
                },
                out_proj: WeightStorage::F32(vec_of(d * d, &mut *nb)),
                out_proj_bias: if cfg.qkv_proj_bias {
                    Some(vec_of(d, &mut *nb))
                } else {
                    None
                },
                norm1_gain: Arc::from(vec![1.0_f32; d]),
                norm1_bias: Arc::from(vec![0.0_f32; d]),
                fc11: WeightStorage::F32(vec_of(d * n_inner, &mut *nb)),
                fc11_bias: if cfg.mlp_fc1_bias {
                    Some(vec_of(n_inner, &mut *nb))
                } else {
                    None
                },
                fc12: WeightStorage::F32(vec_of(d * n_inner, &mut *nb)),
                fc12_bias: if cfg.mlp_fc1_bias {
                    Some(vec_of(n_inner, &mut *nb))
                } else {
                    None
                },
                fc2: WeightStorage::F32(vec_of(n_inner * d, &mut *nb)),
                fc2_bias: if cfg.mlp_fc2_bias {
                    Some(vec_of(d, &mut *nb))
                } else {
                    None
                },
                norm2_gain: Arc::from(vec![1.0_f32; d]),
                norm2_bias: Arc::from(vec![0.0_f32; d]),
            })
            .collect();

        NomicBertWeights {
            word_embedding,
            token_type_embedding,
            embed_ln_gain,
            embed_ln_bias,
            layers,
        }
    }

    #[test]
    fn forward_shape_and_finite() {
        let cfg = tiny_cfg();
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        let tokens = [1_u32, 2, 3, 4];
        let out = model.forward(&tokens, None, None).unwrap();
        assert_eq!(out.shape().dims(), &[1, tokens.len(), cfg.n_embd]);
        for &v in &out.realize_f32() {
            assert!(v.is_finite(), "non-finite output: {v}");
        }
    }

    /// Bidirectional attention — changing the last token must
    /// alter position 0's hidden state.
    #[test]
    fn bidirectional_attention() {
        let cfg = tiny_cfg();
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        let toks_a = [1_u32, 2, 3, 4];
        let toks_b = [1_u32, 2, 3, 15];
        let a = model.forward(&toks_a, None, None).unwrap().realize_f32();
        let b = model.forward(&toks_b, None, None).unwrap().realize_f32();
        let d = cfg.n_embd;
        let mut max_diff = 0.0_f32;
        for i in 0..d {
            max_diff = max_diff.max((a[i] - b[i]).abs());
        }
        assert!(
            max_diff > 1e-6,
            "last-token change must affect position 0 (bidirectional), max_diff = {max_diff}"
        );
    }

    /// Token type embedding is wired — changing the row 0 of the
    /// token-type table (the default type id at every position
    /// when `token_type_ids` is `None`) must alter the output.
    #[test]
    // needless_range_loop here: the bound is a semantic count that need not equal the
    // indexed buffer len, so a mechanical .iter()/.take() risks silently dropping
    // iterations.
    #[allow(clippy::needless_range_loop)]
    fn token_type_embedding_is_wired() {
        let cfg = tiny_cfg();
        let mut base = tiny_weights(&cfg);
        let mut tte = base.token_type_embedding.as_ref().unwrap().to_vec();
        for i in 0..cfg.n_embd {
            tte[i] += 1.0;
        }
        let mut modified = base.clone();
        modified.token_type_embedding = Some(Arc::from(tte));
        // Reset base's TTE to make sure we're not aliasing.
        base.token_type_embedding = Some(Arc::from(
            base.token_type_embedding.as_ref().unwrap().to_vec(),
        ));

        let m_a = NomicBertModel {
            config: cfg.clone(),
            weights: base,
        };
        let m_b = NomicBertModel {
            config: cfg,
            weights: modified,
        };
        let toks = [1_u32, 2, 3, 4];
        let a = m_a.forward(&toks, None, None).unwrap().realize_f32();
        let b = m_b.forward(&toks, None, None).unwrap().realize_f32();
        let mut max_diff = 0.0_f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff > 1e-6,
            "token-type change must alter output, max_diff = {max_diff}"
        );
    }

    /// SwiGLU MLP — verify the gate path is wired. Replace `fc12`
    /// with all-zeros: the gate becomes `silu(0) = 0`, so
    /// `val * silu(gate) = 0`, completely zeroing out the MLP
    /// contribution. If the model treated fc12 as a no-op (e.g.,
    /// fell through to a non-gated path), zeroing fc12 would not
    /// change the output. The output must differ.
    #[test]
    fn swiglu_gate_is_wired() {
        let cfg = tiny_cfg();
        let base = tiny_weights(&cfg);
        let mut modified = base.clone();
        let h = cfg.n_inner;
        let d = cfg.n_embd;
        modified.layers[0].fc12 = WeightStorage::F32(Arc::from(vec![0.0_f32; d * h]));

        let m_a = NomicBertModel {
            config: cfg.clone(),
            weights: base,
        };
        let m_b = NomicBertModel {
            config: cfg,
            weights: modified,
        };
        let toks = [1_u32, 2, 3, 4];
        let a = m_a.forward(&toks, None, None).unwrap().realize_f32();
        let b = m_b.forward(&toks, None, None).unwrap().realize_f32();
        let mut max_diff = 0.0_f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff > 1e-6,
            "zeroing fc12 (gate) must alter output (SwiGLU MLP zeroed out), max_diff = {max_diff}"
        );
    }

    /// A padded batch equals the rows run alone. The control shows that padding
    /// IS visible to this fixture when it is not masked.
    #[test]
    fn padded_batch_matches_single_rows() {
        let cfg = tiny_cfg();
        let model = NomicBertModel {
            weights: tiny_weights(&cfg),
            config: cfg,
        };
        let long: &[u32] = &[1, 2, 3, 4, 5];
        let short: &[u32] = &[7, 2];
        let batch = model.forward_batch(&[long, short]).unwrap().realize_f32();
        let one = model.forward(long, None, None).unwrap().realize_f32();
        let two = model.forward(short, None, None).unwrap().realize_f32();
        fuel_tensor::test_utils::assert_allclose_f32(&batch[..one.len()], &one, 1e-5, 1e-5);
        let row1 = &batch[one.len()..one.len() + two.len()];
        fuel_tensor::test_utils::assert_allclose_f32(row1, &two, 1e-5, 1e-5);

        let unmasked = model
            .forward(&[7, 2, 0, 0, 0], None, None)
            .unwrap()
            .realize_f32();
        let gap = unmasked
            .iter()
            .zip(&two)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(gap > 1e-3, "padding is invisible to this fixture: {gap}");

        assert!(model.forward_batch(&[]).is_err());
        assert!(model.forward_batch(&[long, &[]]).is_err());
    }

    /// Interleaved-RoPE variant runs end-to-end with finite output.
    #[test]
    fn interleaved_rope_runs() {
        let mut cfg = tiny_cfg();
        cfg.rotary_emb_interleaved = true;
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        let tokens = [1_u32, 2, 3, 4];
        let out = model.forward(&tokens, None, None).unwrap();
        assert_eq!(out.shape().dims(), &[1, tokens.len(), cfg.n_embd]);
        for &v in &out.realize_f32() {
            assert!(v.is_finite(), "non-finite output: {v}");
        }
    }

    /// Pre-LN variant runs end-to-end with finite output.
    #[test]
    fn prenorm_runs() {
        let mut cfg = tiny_cfg();
        cfg.prenorm = true;
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        let tokens = [1_u32, 2, 3, 4];
        let out = model.forward(&tokens, None, None).unwrap();
        assert_eq!(out.shape().dims(), &[1, tokens.len(), cfg.n_embd]);
        for &v in &out.realize_f32() {
            assert!(v.is_finite(), "non-finite output: {v}");
        }
    }

    /// `forward_intermediate_layers` returns per-layer features
    /// `(1, seq, n_embd)`. Mirrors the BERT-family hooks.
    #[test]
    fn forward_intermediate_layers_shape() {
        let cfg = tiny_cfg();
        let model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        let tokens = [1_u32, 2, 3, 4];
        let outs = model
            .forward_intermediate_layers(&tokens, &[0_usize, 1], None, None)
            .unwrap();
        assert_eq!(outs.len(), 2);
        for out in &outs {
            assert_eq!(out.shape().dims(), &[1, tokens.len(), cfg.n_embd]);
            for &v in &out.realize_f32() {
                assert!(v.is_finite(), "non-finite intermediate: {v}");
            }
        }
        let a = outs[0].realize_f32();
        let b = outs[1].realize_f32();
        let mut max_diff = 0.0_f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff > 1e-7,
            "layer 0 and layer 1 intermediates must differ, max_diff = {max_diff}"
        );
    }

    /// GAP-308: an input this model cannot run is a typed `Err`, not a panic.
    fn declines<T>(r: fuel_ir::error::Result<T>, needle: &str) {
        let msg = r.err().expect("must decline").to_string();
        assert!(msg.contains(needle), "{needle:?} not in: {msg}");
    }

    #[test]
    fn an_input_it_cannot_run_is_an_error_not_a_panic() {
        let cfg = tiny_cfg();
        let model = NomicBertModel {
            weights: tiny_weights(&cfg),
            config: cfg,
        };
        declines(model.forward(&[], None, None), "non-empty");
        declines(
            model.forward_intermediate_layers(&[], &[0], None, None),
            "non-empty",
        );
        declines(
            model.forward_intermediate_layers(&[1], &[], None, None),
            "layer_ids",
        );
        declines(
            model.forward_intermediate_layers(&[1], &[1, 0], None, None),
            "strictly increasing",
        );
        model
            .forward_intermediate_layers(&[1], &[0], None, None)
            .expect("control: layer 0 is in range");
        declines(
            model.forward_intermediate_layers(&[1], &[999], None, None),
            "layer_ids must all be in",
        );
        model
            .forward(&[1, 2], Some(&[0, 0]), None)
            .expect("control: matching token_type_ids");
        declines(
            model.forward(&[1, 2], Some(&[0]), None),
            "token_type_ids length",
        );
        declines(
            model.forward_intermediate_layers(&[1, 2], &[0], Some(&[0]), None),
            "token_type_ids length",
        );
    }

    /// GAP-308: a zero head count is a typed error.
    #[test]
    fn zero_head_counts_are_declined() {
        let cfg = tiny_cfg();
        let mut model = NomicBertModel {
            config: cfg.clone(),
            weights: tiny_weights(&cfg),
        };
        model.forward(&[1, 2, 3], None, None).expect("control");
        model.config.n_head = 0;
        let msg = model
            .forward(&[1, 2, 3], None, None)
            .expect_err("n_head")
            .to_string();
        assert!(msg.contains("n_head") && msg.contains("non-zero"), "{msg}");
    }
}
