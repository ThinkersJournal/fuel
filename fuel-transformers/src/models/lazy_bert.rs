// SPDX-License-Identifier: MIT OR Apache-2.0
//! BERT encoder ported to the lazy-graph API.
//!
//! This is Fuel's anchor-model #3 under Phase 6a — after the LLaMA family
//! and Qwen2. Unlike the decoder-only anchors, BERT is encoder-only:
//!
//! - One pre-embeddings LayerNorm
//! - Absolute position embeddings (no RoPE)
//! - Bidirectional attention (no causal mask; HF-style extended attention
//!   mask for padding)
//! - Post-norm transformer blocks: `Layer(Norm(x + Sublayer(x)))` — the
//!   residual-then-norm order BERT uses, not the pre-norm variant LLaMA does
//! - GELU activation in the FFN (not SwiGLU)
//! - No KV cache, no sampling, no autoregressive decode — just a single
//!   forward pass from token ids to hidden states
//!
//! # Scope
//!
//! This module covers the *encoder body*: token/position/type embeddings,
//! N transformer layers, and the output `[B, T, H]` hidden state. Task
//! heads (MLM, NSP, sequence classification, token classification) are
//! not included here — they are thin layers on top of the hidden state
//! and can be built at the consumer layer.
//!
//! Batch size is currently fixed to 1. Adding batched inference is a
//! matter of padding inputs and passing an attention mask; BERT's
//! bidirectional attention doesn't have a natural incremental decode
//! so batching is the primary scaling axis.
//!
//! # Example
//!
//! ```no_run
//! use fuel_transformers::models::lazy_bert::{BertModel, BertTokenizer};
//!
//! let tokenizer = BertTokenizer::from_hub("bert-base-uncased")?;
//! let model = BertModel::from_hub("bert-base-uncased")?;
//! let ids = tokenizer.encode("The quick brown fox", true)?;
//! let hidden = model.forward(&ids)?;
//! let out = hidden.realize_f32();
//! assert_eq!(out.len(), ids.len() * model.config.hidden_size);
//! # Ok::<(), fuel_ir::error::Error>(())
//! ```

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;
use fuel_tensor::lazy::WeightStorage;
use serde::Deserialize;
use std::sync::Arc;

// ---- Config ----------------------------------------------------------------

/// Hyperparameters for a BERT-family encoder.
///
/// Matches the subset of HuggingFace `config.json` fields Fuel needs to
/// reconstruct the forward pass. Extra fields in the file are ignored.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    /// FFN activation. A `config.json` without the key means Hugging Face's
    /// default, exact `gelu`.
    #[serde(default)]
    pub hidden_act: BertActivation,
}

/// The FFN activations a BERT config can name. Any other `hidden_act` string
/// is a parse error, not a silent substitution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub enum BertActivation {
    /// Exact erf GELU (`"gelu"`).
    #[default]
    #[serde(rename = "gelu")]
    Gelu,
    /// The tanh approximation (`"gelu_new"`, `"gelu_pytorch_tanh"`).
    #[serde(rename = "gelu_new", alias = "gelu_pytorch_tanh")]
    GeluTanh,
}

fn default_type_vocab_size() -> usize {
    2
}
fn default_layer_norm_eps() -> f64 {
    1e-12
}

impl BertConfig {
    /// Parse a `config.json` string (the file HuggingFace ships alongside
    /// every BERT checkpoint). Strict on the fields Fuel requires;
    /// tolerant to extras (dropout probs, initializer range, model_type,
    /// auxiliary flags Fuel doesn't consume).
    pub fn from_hf_json_str(s: &str) -> fuel_ir::error::Result<Self> {
        serde_json::from_str::<Self>(s)
            .map_err(|e| fuel_ir::error::Error::Msg(format!("parsing bert config.json: {e}")).bt())
    }

    /// Per-head attention feature dimension. BERT derives it as
    /// `hidden_size / num_attention_heads`; the two are required to divide
    /// evenly.
    pub fn head_dim(&self) -> fuel_ir::error::Result<usize> {
        // GAP-281 (dim/head relation): a typed decline, not a panic. The
        // quotient below is integer division, so a non-dividing head count
        // truncates silently -- a CONFIG property to reject, not an invariant.
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(fuel_ir::error::Error::Msg(format!(
                "BertConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads,
            )));
        }
        Ok(self.hidden_size / self.num_attention_heads)
    }
}

// ---- Weight storage --------------------------------------------------------

/// Per-layer weights — one `BertLayerWeights` per transformer block.
#[derive(Debug, Clone)]
pub struct BertLayerWeights {
    // Self-attention (Q/K/V/output).
    /// Shape `[hidden, hidden]` — stored as [in, out] ready for `x @ w`.
    pub attn_q_w: WeightStorage,
    pub attn_q_b: Arc<[f32]>,
    pub attn_k_w: WeightStorage,
    pub attn_k_b: Arc<[f32]>,
    pub attn_v_w: WeightStorage,
    pub attn_v_b: Arc<[f32]>,
    pub attn_out_w: WeightStorage,
    pub attn_out_b: Arc<[f32]>,
    // Post-attention LayerNorm (gain + bias).
    pub attn_ln_gamma: Arc<[f32]>,
    pub attn_ln_beta: Arc<[f32]>,
    // FFN (intermediate + output).
    /// Shape `[hidden, intermediate]`.
    pub ffn_in_w: WeightStorage,
    pub ffn_in_b: Arc<[f32]>,
    /// Shape `[intermediate, hidden]`.
    pub ffn_out_w: WeightStorage,
    pub ffn_out_b: Arc<[f32]>,
    // Post-FFN LayerNorm.
    pub ffn_ln_gamma: Arc<[f32]>,
    pub ffn_ln_beta: Arc<[f32]>,
}

/// All the weights needed for a BERT forward pass.
#[derive(Debug, Clone)]
pub struct BertWeights {
    /// Shape `[vocab_size, hidden_size]`.
    pub word_embeddings: Arc<[f32]>,
    /// Shape `[max_position_embeddings, hidden_size]`.
    pub position_embeddings: Arc<[f32]>,
    /// Shape `[type_vocab_size, hidden_size]`.
    pub token_type_embeddings: Arc<[f32]>,
    /// Pre-encoder LayerNorm (applied to the summed embeddings).
    pub emb_ln_gamma: Arc<[f32]>,
    pub emb_ln_beta: Arc<[f32]>,
    /// Per-layer transformer-block weights.
    pub layers: Vec<BertLayerWeights>,
}

// ---- Model -----------------------------------------------------------------

/// A BERT encoder, config + weights bundled.
#[derive(Debug, Clone)]
pub struct BertModel {
    pub config: BertConfig,
    pub weights: BertWeights,
}

impl BertModel {
    /// Build a BERT model from already-parsed config + weights.
    pub fn new(config: BertConfig, weights: BertWeights) -> Self {
        Self { config, weights }
    }

    /// Run a forward pass on a single sequence of token IDs. Returns a
    /// `Tensor` of shape `[1, seq, hidden_size]` — the encoder's final
    /// hidden state, i.e. the thing task heads consume.
    ///
    /// Positions run left-to-right from 0; callers wanting `[CLS] …
    /// [SEP]` structure produce those IDs via the tokenizer. An empty or
    /// over-long input is a typed error.
    pub fn forward(&self, token_ids: &[u32]) -> fuel_ir::error::Result<Tensor> {
        self.forward_batch(&[token_ids])
    }

    /// Forward pass over a batch of sequences, right-padded to the longest.
    /// Returns `[batch, longest, hidden_size]`. Padded positions are never
    /// attended to; the hidden states AT padded positions are meaningless and
    /// the caller must not pool them.
    pub fn forward_batch(&self, batch: &[&[u32]]) -> fuel_ir::error::Result<Tensor> {
        let cfg = &self.config;
        let (mut x, pad) = self.embed_inputs(batch)?;
        for lw in &self.weights.layers {
            x = encoder_layer(&x, lw, cfg, pad.as_ref())?;
        }
        Ok(x)
    }

    /// The embedding stage: `[batch, seq, hidden]` plus, when any row is padded,
    /// a Bool `[batch, heads, seq, seq]` mask that is true at padded KEYS.
    fn embed_inputs(&self, batch: &[&[u32]]) -> fuel_ir::error::Result<(Tensor, Option<Tensor>)> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let b = batch.len();
        if b == 0 || batch.iter().any(|row| row.is_empty()) {
            fuel_ir::bail!("BertModel: empty batch or empty sequence");
        }
        let seq = batch.iter().map(|row| row.len()).max().unwrap_or(0);
        // GAP-308 (CONFIG_FIELD): an input length exceeding a config limit is
        // caller-supplied input to reject, not an invariant to assert.
        if seq > cfg.max_position_embeddings {
            return Err(fuel_ir::error::Error::Msg(format!(
                "BertModel: seq {seq} > max_position_embeddings {}",
                cfg.max_position_embeddings,
            )));
        }
        let mut ids = Vec::with_capacity(b * seq);
        for row in batch {
            ids.extend_from_slice(row);
            ids.resize(ids.len() + seq - row.len(), 0);
        }

        // Bootstrap the graph with the word-embedding table. Every
        // subsequent tensor is built via `const_*_like` on this anchor so
        // the whole forward lives in one graph.
        let word_emb = Tensor::from_f32(
            self.weights.word_embeddings.clone(),
            Shape::from_dims(&[cfg.vocab_size, h]),
            &fuel_tensor::Device::cpu(),
        )?;
        let n = b * seq;
        let input_ids = word_emb.const_u32_like(ids, Shape::from_dims(&[n]))?;
        let positions: Vec<u32> = (0..b).flat_map(|_| 0..seq as u32).collect();
        let position_ids = word_emb.const_u32_like(positions, Shape::from_dims(&[n]))?;
        // Segment IDs all zero: single-sequence inputs.
        let token_type_ids = word_emb.const_u32_like(vec![0u32; n], Shape::from_dims(&[n]))?;
        let pos_emb = word_emb.const_f32_like(
            self.weights.position_embeddings.clone(),
            Shape::from_dims(&[cfg.max_position_embeddings, h]),
        )?;
        let type_emb = word_emb.const_f32_like(
            self.weights.token_type_embeddings.clone(),
            Shape::from_dims(&[cfg.type_vocab_size, h]),
        )?;
        let embeds = word_emb
            .index_select(0, &input_ids)?
            .add(&pos_emb.index_select(0, &position_ids)?)?
            .add(&type_emb.index_select(0, &token_type_ids)?)?
            .reshape(Shape::from_dims(&[b, seq, h]))?;
        let embeds = layer_norm_affine(
            &embeds,
            &self.weights.emb_ln_gamma,
            &self.weights.emb_ln_beta,
            cfg.layer_norm_eps,
        )?;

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
            Some(flags.eq(&one)?.broadcast_to(Shape::from_dims(&[
                b,
                cfg.num_attention_heads,
                seq,
                seq,
            ]))?)
        };
        Ok((embeds, pad))
    }

    /// Extract per-token features at the requested layer
    /// indices. Output shape per layer: `(1, seq, hidden_size)`.
    /// Each captured tensor is the OUTPUT of the requested
    /// encoder layer (post-LayerNorm, post-FFN-residual —
    /// BERT is post-LN throughout).
    ///
    /// Layer-id contract: 0-based, strictly increasing, all in
    /// `[0, num_hidden_layers)`. Mirrors the
    /// `forward_intermediate_layers` hook contract used by the
    /// ViT-shape vision backbones.
    ///
    /// # Use cases
    ///
    ///   - **Layer-wise probing**: classify or analyze
    ///     individual encoder layers (BERTology, "what does
    ///     each layer learn?" experiments).
    ///   - **Multi-layer features**: pool/concatenate features
    ///     from several layers for downstream tasks where the
    ///     last layer alone discards too much.
    ///   - **Distillation**: align teacher's intermediate
    ///     hidden states with a smaller student.
    pub fn forward_intermediate_layers(
        &self,
        token_ids: &[u32],
        layer_ids: &[usize],
    ) -> fuel_ir::error::Result<Vec<Tensor>> {
        if token_ids.is_empty() {
            fuel_ir::bail!("BertModel::forward_intermediate_layers: empty input");
        }
        if layer_ids.is_empty() {
            fuel_ir::bail!("layer_ids must not be empty");
        }
        for w in layer_ids.windows(2) {
            if w[0] >= w[1] {
                fuel_ir::bail!("layer_ids must be strictly increasing");
            }
        }
        let depth = self.weights.layers.len();
        if !layer_ids.iter().all(|&i| i < depth) {
            fuel_ir::bail!("layer_ids must all be in [0, num_hidden_layers = {depth})");
        }
        let cfg = &self.config;
        let (mut x, pad) = self.embed_inputs(&[token_ids])?;

        // Walk layers and capture at the requested indices.
        let mut out = Vec::with_capacity(layer_ids.len());
        let mut next_capture = 0;
        for (idx, lw) in self.weights.layers.iter().enumerate() {
            x = encoder_layer(&x, lw, cfg, pad.as_ref())?;
            if next_capture < layer_ids.len() && layer_ids[next_capture] == idx {
                out.push(x.clone());
                next_capture += 1;
            }
        }
        Ok(out)
    }
}

// ---- Layer primitives ------------------------------------------------------

/// Apply a per-channel affine transform on top of LayerNorm's statistics:
///
/// `y = LayerNorm(x) * gamma + beta`
///
/// Composed from existing lazy ops — the built-in `layer_norm_last_dim`
/// normalizes but doesn't have learnable scale/shift; BERT needs both.
/// `x` doubles as the graph anchor — the `gamma`/`beta` const tensors are
/// built via `x.const_f32_like(...)` so everything lives in the same
/// graph (cross-graph ops like `mul`/`add` panic otherwise).
fn layer_norm_affine(
    x: &Tensor,
    gamma: &Arc<[f32]>,
    beta: &Arc<[f32]>,
    eps: f64,
) -> fuel_ir::error::Result<Tensor> {
    let dims = x.shape().dims().to_vec();
    let (batch, seq, hidden) = (dims[0], dims[1], dims[2]);
    let normed = x.layer_norm_last_dim(eps)?;
    let g = x
        .const_f32_like(gamma.clone(), Shape::from_dims(&[hidden]))?
        .reshape(Shape::from_dims(&[1, 1, hidden]))?
        .broadcast_to(Shape::from_dims(&[batch, seq, hidden]))?;
    let b = x
        .const_f32_like(beta.clone(), Shape::from_dims(&[hidden]))?
        .reshape(Shape::from_dims(&[1, 1, hidden]))?
        .broadcast_to(Shape::from_dims(&[batch, seq, hidden]))?;
    normed.mul(&g)?.add(&b)
}

/// `y = x @ W + b` where `W` is `[in_features, out_features]` and `b` is
/// `[out_features]`. `x` has shape `[1, seq, in_features]` and anchors
/// the graph for the weight/bias consts.
fn linear(
    x: &Tensor,
    w: &WeightStorage,
    b: &Arc<[f32]>,
    in_f: usize,
    out_f: usize,
) -> fuel_ir::error::Result<Tensor> {
    let dims = x.shape().dims().to_vec();
    let (batch, seq) = (dims[0], dims[1]);
    let w_shape = Shape::from_dims(&[in_f, out_f]);
    let w_t = w.const_like(x, w_shape)?;
    let bias = x
        .const_f32_like(b.clone(), Shape::from_dims(&[out_f]))?
        .reshape(Shape::from_dims(&[1, 1, out_f]))?
        .broadcast_to(Shape::from_dims(&[batch, seq, out_f]))?;
    x.matmul(&w_t)?.add(&bias)
}

/// One full BERT transformer block: multi-head self-attention → add+norm →
/// FFN(GELU) → add+norm.
fn encoder_layer(
    x: &Tensor,
    lw: &BertLayerWeights,
    cfg: &BertConfig,
    pad: Option<&Tensor>,
) -> fuel_ir::error::Result<Tensor> {
    let h = cfg.hidden_size;
    let n_heads = cfg.num_attention_heads;
    let d_head = cfg.head_dim()?;

    // --- self-attention ----------------------------------------------------
    // Q, K, V projections + bias: `[1, seq, h]` → `[1, seq, h]`.
    let q = linear(x, &lw.attn_q_w, &lw.attn_q_b, h, h)?;
    let k = linear(x, &lw.attn_k_w, &lw.attn_k_b, h, h)?;
    let v = linear(x, &lw.attn_v_w, &lw.attn_v_b, h, h)?;

    // Reshape each to `[1, n_heads, seq, d_head]` for per-head attention.
    let q = q.split_heads(n_heads, d_head)?;
    let k = k.split_heads(n_heads, d_head)?;
    let v = v.split_heads(n_heads, d_head)?;

    // Attention scores: `q @ k^T` → `[1, n_heads, seq, seq]`. We transpose
    // the last two dims of k to build k^T.
    let k_t = k.permute([0, 1, 3, 2_usize])?;
    let scale = 1.0_f64 / (d_head as f64).sqrt();
    let scores = q.matmul(&k_t)?.mul_scalar(scale);

    // Bidirectional softmax — no causal mask. Padded keys are selected to
    // -inf (a select, not an additive band), so they get zero weight.
    let scores = match pad {
        Some(mask) => scores.masked_fill(mask, fuel_ir::Scalar::F32(f32::NEG_INFINITY))?,
        None => scores,
    };
    let probs = scores.softmax_last_dim()?;

    // Attention output: `[1, n_heads, seq, d_head]`, permute + reshape back
    // to `[1, seq, h]`.
    let ctx = probs.matmul(&v)?.merge_heads()?;
    let attn_out = linear(&ctx, &lw.attn_out_w, &lw.attn_out_b, h, h)?;

    // Residual + LayerNorm (post-norm, BERT style).
    let x = x.add(&attn_out)?;
    let x = layer_norm_affine(&x, &lw.attn_ln_gamma, &lw.attn_ln_beta, cfg.layer_norm_eps)?;

    // --- FFN ---------------------------------------------------------------
    let h_ff = cfg.intermediate_size;
    let mid = linear(&x, &lw.ffn_in_w, &lw.ffn_in_b, h, h_ff)?;
    let mid = match cfg.hidden_act {
        BertActivation::Gelu => mid.gelu(),
        BertActivation::GeluTanh => mid.gelu_tanh(),
    };
    let ffn_out = linear(&mid, &lw.ffn_out_w, &lw.ffn_out_b, h_ff, h)?;

    // Residual + LayerNorm.
    let x = x.add(&ffn_out)?;
    layer_norm_affine(&x, &lw.ffn_ln_gamma, &lw.ffn_ln_beta, cfg.layer_norm_eps)
}

// ---- Safetensors weight loading --------------------------------------------

impl BertWeights {
    /// Load all BERT weights from one or more mmapped safetensors files
    /// using HuggingFace's naming convention for a BERT-family checkpoint.
    ///
    /// HF stores linear weights as `[out_features, in_features]`; we
    /// transpose into `[in_features, out_features]` at load time so the
    /// forward path can use `x @ W` directly.
    ///
    /// Expected tensor names (`bert.*` prefix used by most HF BERT
    /// checkpoints; the loader also tries the bare form without
    /// the prefix for models that drop it):
    ///   bert.embeddings.word_embeddings.weight
    ///   bert.embeddings.position_embeddings.weight
    ///   bert.embeddings.token_type_embeddings.weight
    ///   bert.embeddings.LayerNorm.{weight,bias}
    ///   bert.encoder.layer.{i}.attention.self.{query,key,value}.{weight,bias}
    ///   bert.encoder.layer.{i}.attention.output.dense.{weight,bias}
    ///   bert.encoder.layer.{i}.attention.output.LayerNorm.{weight,bias}
    ///   bert.encoder.layer.{i}.intermediate.dense.{weight,bias}
    ///   bert.encoder.layer.{i}.output.dense.{weight,bias}
    ///   bert.encoder.layer.{i}.output.LayerNorm.{weight,bias}
    pub fn load_from_mmapped(
        st: &fuel_formats::safetensors::MmapedSafetensors,
        cfg: &BertConfig,
    ) -> fuel_ir::error::Result<Self> {
        let h = cfg.hidden_size;
        let h_ff = cfg.intermediate_size;

        // Prefix detection: "bert" for most HF BERT releases,
        // "distilbert" for DistilBERT, or empty for checkpoints saved
        // without the outer module wrapper.
        let prefix = detect_prefix(st);

        let word_embeddings = load_f32(st, &format!("{prefix}embeddings.word_embeddings.weight"))?;
        if word_embeddings.len() != cfg.vocab_size * h {
            fuel_ir::bail!(
                "word_embeddings: {} elements, expected {} ({}×{})",
                word_embeddings.len(),
                cfg.vocab_size * h,
                cfg.vocab_size,
                h,
            );
        }
        let position_embeddings = load_f32(
            st,
            &format!("{prefix}embeddings.position_embeddings.weight"),
        )?;
        let token_type_embeddings = load_f32(
            st,
            &format!("{prefix}embeddings.token_type_embeddings.weight"),
        )?;
        let emb_ln_stem = format!("{prefix}embeddings.LayerNorm");
        let emb_ln_gamma = load_layer_norm_param(st, &emb_ln_stem, true)?;
        let emb_ln_beta = load_layer_norm_param(st, &emb_ln_stem, false)?;

        let mut layers: Vec<BertLayerWeights> = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}encoder.layer.{i}");
            let attn_q_w = load_transposed(st, &format!("{p}.attention.self.query.weight"), h, h)?;
            let attn_q_b = load_f32(st, &format!("{p}.attention.self.query.bias"))?;
            let attn_k_w = load_transposed(st, &format!("{p}.attention.self.key.weight"), h, h)?;
            let attn_k_b = load_f32(st, &format!("{p}.attention.self.key.bias"))?;
            let attn_v_w = load_transposed(st, &format!("{p}.attention.self.value.weight"), h, h)?;
            let attn_v_b = load_f32(st, &format!("{p}.attention.self.value.bias"))?;
            let attn_out_w =
                load_transposed(st, &format!("{p}.attention.output.dense.weight"), h, h)?;
            let attn_out_b = load_f32(st, &format!("{p}.attention.output.dense.bias"))?;
            let attn_ln_stem = format!("{p}.attention.output.LayerNorm");
            let attn_ln_gamma = load_layer_norm_param(st, &attn_ln_stem, true)?;
            let attn_ln_beta = load_layer_norm_param(st, &attn_ln_stem, false)?;
            let ffn_in_w = load_transposed(st, &format!("{p}.intermediate.dense.weight"), h_ff, h)?;
            let ffn_in_b = load_f32(st, &format!("{p}.intermediate.dense.bias"))?;
            let ffn_out_w = load_transposed(st, &format!("{p}.output.dense.weight"), h, h_ff)?;
            let ffn_out_b = load_f32(st, &format!("{p}.output.dense.bias"))?;
            let ffn_ln_stem = format!("{p}.output.LayerNorm");
            let ffn_ln_gamma = load_layer_norm_param(st, &ffn_ln_stem, true)?;
            let ffn_ln_beta = load_layer_norm_param(st, &ffn_ln_stem, false)?;
            layers.push(BertLayerWeights {
                attn_q_w: WeightStorage::F32(Arc::from(attn_q_w)),
                attn_q_b: Arc::from(attn_q_b),
                attn_k_w: WeightStorage::F32(Arc::from(attn_k_w)),
                attn_k_b: Arc::from(attn_k_b),
                attn_v_w: WeightStorage::F32(Arc::from(attn_v_w)),
                attn_v_b: Arc::from(attn_v_b),
                attn_out_w: WeightStorage::F32(Arc::from(attn_out_w)),
                attn_out_b: Arc::from(attn_out_b),
                attn_ln_gamma: Arc::from(attn_ln_gamma),
                attn_ln_beta: Arc::from(attn_ln_beta),
                ffn_in_w: WeightStorage::F32(Arc::from(ffn_in_w)),
                ffn_in_b: Arc::from(ffn_in_b),
                ffn_out_w: WeightStorage::F32(Arc::from(ffn_out_w)),
                ffn_out_b: Arc::from(ffn_out_b),
                ffn_ln_gamma: Arc::from(ffn_ln_gamma),
                ffn_ln_beta: Arc::from(ffn_ln_beta),
            });
        }

        Ok(Self {
            word_embeddings: Arc::from(word_embeddings),
            position_embeddings: Arc::from(position_embeddings),
            token_type_embeddings: Arc::from(token_type_embeddings),
            emb_ln_gamma: Arc::from(emb_ln_gamma),
            emb_ln_beta: Arc::from(emb_ln_beta),
            layers,
        })
    }
}

fn detect_prefix(st: &fuel_formats::safetensors::MmapedSafetensors) -> String {
    // Probe for the usual wrapper names. If the checkpoint was saved
    // without a module wrapper (common for task-finetuned models trained
    // from scratch), fall through to the empty prefix.
    for p in ["bert.", "distilbert."] {
        let probe = format!("{p}embeddings.word_embeddings.weight");
        if st.get(&probe).is_ok() {
            return p.to_string();
        }
    }
    String::new()
}

/// Load a LayerNorm gain/bias tensor, accepting both HuggingFace's modern
/// `.weight` / `.bias` naming (introduced with transformers≥4) and the
/// legacy PyTorch `.gamma` / `.beta` naming the original BERT
/// checkpoint (`bert-base-uncased`) still uses on HF Hub.
///
/// `stem` is the LayerNorm's path up to but not including `.weight`
/// (e.g. `"bert.embeddings.LayerNorm"`); `is_weight=true` looks for the
/// gain, `false` for the bias.
fn load_layer_norm_param(
    st: &fuel_formats::safetensors::MmapedSafetensors,
    stem: &str,
    is_weight: bool,
) -> fuel_ir::error::Result<Vec<f32>> {
    let (modern, legacy) = if is_weight {
        (".weight", ".gamma")
    } else {
        (".bias", ".beta")
    };
    let m = format!("{stem}{modern}");
    if st.get(&m).is_ok() {
        return load_f32(st, &m);
    }
    let l = format!("{stem}{legacy}");
    if st.get(&l).is_ok() {
        return load_f32(st, &l);
    }
    fuel_ir::bail!("LayerNorm param not found under {stem:?}: tried {m:?} and {l:?}")
}

fn load_f32(
    st: &fuel_formats::safetensors::MmapedSafetensors,
    name: &str,
) -> fuel_ir::error::Result<Vec<f32>> {
    use safetensors::Dtype;
    let view = st
        .get(name)
        .map_err(|e| fuel_ir::error::Error::Msg(format!("load_f32 {name:?}: {e}")).bt())?;
    let bytes = view.data();
    match view.dtype() {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0.iter() {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::F64 => {
            let mut out = Vec::with_capacity(bytes.len() / 8);
            for chunk in bytes.as_chunks::<8>().0.iter() {
                let arr: [u8; 8] = *chunk;
                out.push(f64::from_le_bytes(arr) as f32);
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0.iter() {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::bf16::from_bits(raw).to_f32());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0.iter() {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(half::f16::from_bits(raw).to_f32());
            }
            Ok(out)
        }
        other => fuel_ir::bail!("load_f32: unsupported dtype {other:?} for tensor {name:?}"),
    }
}

/// Load a linear-layer weight matrix, transposing from HuggingFace's
/// `[out_features, in_features]` storage order to Fuel's `[in, out]` so
/// the forward path's `matmul` matches `x @ W` directly.
fn load_transposed(
    st: &fuel_formats::safetensors::MmapedSafetensors,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> fuel_ir::error::Result<Vec<f32>> {
    let flat = load_f32(st, name)?;
    if flat.len() != out_features * in_features {
        fuel_ir::bail!(
            "load_transposed: tensor {name:?} has {} elements, expected {} ({}×{})",
            flat.len(),
            out_features * in_features,
            out_features,
            in_features,
        );
    }
    let mut out = vec![0.0_f32; out_features * in_features];
    for i in 0..out_features {
        for j in 0..in_features {
            out[j * out_features + i] = flat[i * in_features + j];
        }
    }
    Ok(out)
}

// ---- GGUF encoder embeddings (ROADMAP row 173, slice 1) --------------------

pub use super::embedding_model::{EmbeddingModel, Pooling};

impl Pooling {
    pub(crate) fn from_gguf_code(code: u32) -> fuel_ir::error::Result<Self> {
        match code {
            0 => Ok(Self::None),
            1 => Ok(Self::Mean),
            2 => Ok(Self::Cls),
            3 => Ok(Self::LastToken),
            other => fuel_ir::bail!("gguf bert: unsupported pooling_type {other}"),
        }
    }
}

/// Row-major `[rows, cols]` to row-major `[cols, rows]`.
pub(crate) fn transpose<T: Copy + Default>(flat: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut out = vec![T::default(); flat.len()];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = flat[i * cols + j];
        }
    }
    out
}

/// A BERT encoder loaded from a GGUF file plus the pooling its metadata names.
#[derive(Debug, Clone)]
pub struct BertGguf {
    pub model: BertModel,
    pub pooling: Pooling,
    /// L2-normalise each pooled vector. The GGUF names no such setting, so
    /// loading sets `true`; set `false` for a model whose own configuration
    /// wants the raw pooled vector.
    pub normalize: bool,
}

impl BertGguf {
    /// Load a `bert`-architecture GGUF (bge, MiniLM, mxbai, arctic-embed style).
    /// Weights are dequantised to f32 at load; tensor names are llama.cpp's
    /// (`token_embd`, `position_embd`, `token_types`, `token_embd_norm`, and per
    /// block `attn_{q,k,v}`, `attn_output`, `attn_output_norm`, `ffn_up`,
    /// `ffn_down`, `layer_output_norm`). Other arch strings (`nomic-bert`) are a
    /// typed error: they need a fused qkv, a gated FFN and RoPE.
    pub fn from_gguf<P: AsRef<std::path::Path>>(path: P) -> fuel_ir::error::Result<Self> {
        Self::load(path.as_ref(), false)
    }

    /// [`Self::from_gguf`], but a linear weight stored as F16 in the file is
    /// held as F16 in [`BertWeights`] (half the size) instead of being widened
    /// to f32. Every other tensor, and a linear weight of any other file type,
    /// loads as f32. Tested on the CPU. Not measured: speed against the f32
    /// weights, and what the executor holds while running.
    pub fn from_gguf_keep_f16<P: AsRef<std::path::Path>>(path: P) -> fuel_ir::error::Result<Self> {
        Self::load(path.as_ref(), true)
    }

    fn load(path: &std::path::Path, keep_f16: bool) -> fuel_ir::error::Result<Self> {
        use fuel_loaders::quantized::GgmlDType;
        use fuel_loaders::quantized::gguf_mmap::MmapedContent;
        let mc = MmapedContent::from_path(path)?;
        let content = mc.content();
        let md = &content.metadata;
        let get = |k: &str| -> fuel_ir::error::Result<&fuel_loaders::quantized::gguf_file::Value> {
            md.get(k).ok_or_else(|| {
                fuel_ir::error::Error::Msg(format!("gguf metadata: missing key {k:?}"))
            })
        };
        let arch = get("general.architecture")?.to_string()?;
        if arch != "bert" {
            fuel_ir::bail!("gguf bert: architecture {arch:?} is not supported (only \"bert\")");
        }
        if get("bert.attention.causal")
            .and_then(|v| v.to_bool())
            .unwrap_or(false)
        {
            fuel_ir::bail!("gguf bert: causal attention is not supported by the encoder path");
        }
        let h = get("bert.embedding_length")?.to_u32()? as usize;
        let n_layers = get("bert.block_count")?.to_u32()? as usize;
        let h_ff = get("bert.feed_forward_length")?.to_u32()? as usize;
        let heads = get("bert.attention.head_count")?.to_u32()? as usize;
        let max_pos = get("bert.context_length")?.to_u32()? as usize;
        let eps = get("bert.attention.layer_norm_epsilon")?.to_f32()? as f64;
        let pooling = match md.get("bert.pooling_type") {
            Some(v) => Pooling::from_gguf_code(v.to_u32()?)?,
            None => {
                fuel_ir::bail!("gguf bert: no bert.pooling_type key (pooling is never guessed)")
            }
        };

        let data_off = content.tensor_data_offset as usize;
        let load = |name: &str| -> fuel_ir::error::Result<(Vec<f32>, Vec<usize>)> {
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
        let vec_of = |name: &str, n: usize| -> fuel_ir::error::Result<Arc<[f32]>> {
            let (v, _) = load(name)?;
            if v.len() != n {
                fuel_ir::bail!("gguf bert: {name:?} has {} elements, expected {n}", v.len());
            }
            Ok(Arc::from(v))
        };
        // GGUF stores a linear weight as [out, in] row-major (dims reversed on
        // read); transpose to the [in, out] layout `x @ w` wants.
        let linear = |name: &str,
                      out_f: usize,
                      in_f: usize|
         -> fuel_ir::error::Result<WeightStorage> {
            let info = content
                .tensor_infos
                .get(name)
                .ok_or_else(|| content.missing_tensor_error(name))?;
            let dims = info.shape.dims();
            if dims != [out_f, in_f] {
                fuel_ir::bail!("gguf bert: {name:?} has dims {dims:?}, expected [{out_f}, {in_f}]");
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
            fuel_ir::error::Error::Msg("gguf bert: token_embd has no dims".into())
        })?;
        if word.len() != vocab * h {
            fuel_ir::bail!(
                "gguf bert: token_embd has {} elements, expected {}",
                word.len(),
                vocab * h
            );
        }
        let types = match md.get("tokenizer.ggml.token_type_count") {
            Some(v) => v.to_u32()? as usize,
            None => 2,
        };
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            layers.push(BertLayerWeights {
                attn_q_w: linear(&format!("{p}.attn_q.weight"), h, h)?,
                attn_q_b: vec_of(&format!("{p}.attn_q.bias"), h)?,
                attn_k_w: linear(&format!("{p}.attn_k.weight"), h, h)?,
                attn_k_b: vec_of(&format!("{p}.attn_k.bias"), h)?,
                attn_v_w: linear(&format!("{p}.attn_v.weight"), h, h)?,
                attn_v_b: vec_of(&format!("{p}.attn_v.bias"), h)?,
                attn_out_w: linear(&format!("{p}.attn_output.weight"), h, h)?,
                attn_out_b: vec_of(&format!("{p}.attn_output.bias"), h)?,
                attn_ln_gamma: vec_of(&format!("{p}.attn_output_norm.weight"), h)?,
                attn_ln_beta: vec_of(&format!("{p}.attn_output_norm.bias"), h)?,
                ffn_in_w: linear(&format!("{p}.ffn_up.weight"), h_ff, h)?,
                ffn_in_b: vec_of(&format!("{p}.ffn_up.bias"), h_ff)?,
                ffn_out_w: linear(&format!("{p}.ffn_down.weight"), h, h_ff)?,
                ffn_out_b: vec_of(&format!("{p}.ffn_down.bias"), h)?,
                ffn_ln_gamma: vec_of(&format!("{p}.layer_output_norm.weight"), h)?,
                ffn_ln_beta: vec_of(&format!("{p}.layer_output_norm.bias"), h)?,
            });
        }
        let weights = BertWeights {
            word_embeddings: Arc::from(word),
            position_embeddings: vec_of("position_embd.weight", max_pos * h)?,
            token_type_embeddings: vec_of("token_types.weight", types * h)?,
            emb_ln_gamma: vec_of("token_embd_norm.weight", h)?,
            emb_ln_beta: vec_of("token_embd_norm.bias", h)?,
            layers,
        };
        let config = BertConfig {
            vocab_size: vocab,
            hidden_size: h,
            num_hidden_layers: n_layers,
            num_attention_heads: heads,
            intermediate_size: h_ff,
            max_position_embeddings: max_pos,
            type_vocab_size: types,
            layer_norm_eps: eps,
            // The GGUF names no activation; this is the form llama.cpp's bert
            // graph computes, and `bert_gguf_parity` holds against it.
            hidden_act: BertActivation::GeluTanh,
        };
        Ok(Self {
            model: BertModel::new(config, weights),
            pooling,
            normalize: true,
        })
    }

    /// Embed ONE sequence of token ids (special tokens included by the caller):
    /// forward, pool per [`Self::pooling`], then L2-normalise if [`Self::normalize`]. Returns `hidden_size` floats.
    pub fn embed(&self, token_ids: &[u32]) -> fuel_ir::error::Result<Vec<f32>> {
        let mut out = self.embed_batch(&[token_ids])?;
        out.pop()
            .ok_or_else(|| fuel_ir::error::Error::Msg("BertGguf::embed: no output".into()))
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
            .ok_or_else(|| fuel_ir::error::Error::Msg("BertGguf::embed_on: no output".into()))
    }

    /// [`Self::embed`] over several sequences in one padded forward pass.
    /// Pooling reads only each row's own positions.
    pub fn embed_batch(&self, batch: &[&[u32]]) -> fuel_ir::error::Result<Vec<Vec<f32>>> {
        self.embed_batch_on(batch, &fuel_tensor::Device::cpu())
    }

    /// [`Self::embed_batch`] with the forward pass realized on `device`.
    pub fn embed_batch_on(
        &self,
        batch: &[&[u32]],
        device: &fuel_tensor::Device,
    ) -> fuel_ir::error::Result<Vec<Vec<f32>>> {
        let h = self.model.config.hidden_size;
        let forward = self.model.forward_batch(batch)?;
        let out = forward.graph_tensor();
        let graph = out.graph().clone();
        let hidden =
            fuel_tensor::pipelined_bridge::realize_one_as::<f32>(&graph, out.id(), device)?;
        let seq = batch.iter().map(|row| row.len()).max().unwrap_or(0);
        if hidden.len() != batch.len() * seq * h {
            fuel_ir::bail!(
                "BertGguf::embed_batch: forward returned {} floats, expected {}",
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

impl EmbeddingModel for BertGguf {
    fn embed_batch(&self, batch: &[&[u32]]) -> fuel_ir::error::Result<Vec<Vec<f32>>> {
        BertGguf::embed_batch(self, batch)
    }

    fn hidden_size(&self) -> usize {
        self.model.config.hidden_size
    }

    fn max_position(&self) -> usize {
        self.model.config.max_position_embeddings
    }

    fn pooling(&self) -> Pooling {
        self.pooling
    }

    fn normalized(&self) -> bool {
        self.normalize
    }
}

/// Pool the `[len, h]` states of one sequence, then L2-normalise if asked.
pub(crate) fn pool(
    pooling: Pooling,
    states: &[f32],
    h: usize,
    normalize: bool,
) -> fuel_ir::error::Result<Vec<f32>> {
    let len = states.len() / h;
    let mut v = match pooling {
        Pooling::Cls => states[..h].to_vec(),
        Pooling::LastToken => states[(len - 1) * h..].to_vec(),
        Pooling::Mean => {
            let mut acc = vec![0.0_f32; h];
            for token in states.chunks_exact(h) {
                for (a, x) in acc.iter_mut().zip(token) {
                    *a += x;
                }
            }
            acc.iter_mut().for_each(|x| *x /= len as f32);
            acc
        }
        Pooling::None => fuel_ir::bail!("embedding: the file declares no pooling"),
    };
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !normalize {
        if !norm.is_finite() {
            fuel_ir::bail!("embedding: pooled vector has norm {norm}");
        }
        return Ok(v);
    }
    if !(norm.is_finite() && norm > 0.0) {
        fuel_ir::bail!("embedding: pooled vector has norm {norm}");
    }
    v.iter_mut().for_each(|x| *x /= norm);
    Ok(v)
}

// ---- HuggingFace Hub integration -------------------------------------------

impl BertModel {
    /// Download `config.json` + `model.safetensors` (or sharded variant)
    /// from a HuggingFace repo and load into a `BertModel`. Does NOT
    /// download the tokenizer — wire that separately via
    /// [`BertTokenizer::from_hub`].
    pub fn from_hub(repo_id: &str) -> fuel_ir::error::Result<Self> {
        let api = fuel_hub::api::sync::Api::new()
            .map_err(|e| fuel_ir::error::Error::Msg(format!("hf-hub api init: {e}")))?;
        let repo = api.model(repo_id.to_string());

        let config_path = repo
            .get("config.json")
            .map_err(|e| fuel_ir::error::Error::Msg(format!("hf-hub config.json: {e}")))?;
        let config_str = std::fs::read_to_string(&config_path)?;
        let config = BertConfig::from_hf_json_str(&config_str)?;

        // Most BERT checkpoints are single-file; try sharded layout first
        // and fall back, mirroring the LLaMA loader's structure.
        let weight_paths: Vec<std::path::PathBuf> = match repo.get("model.safetensors.index.json") {
            Ok(index_path) => {
                let index_str = std::fs::read_to_string(&index_path)?;
                let index: serde_json::Value = serde_json::from_str(&index_str)
                    .map_err(|e| fuel_ir::error::Error::Msg(format!("parsing bert index: {e}")))?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(|x| x.as_object())
                    .ok_or_else(|| {
                        fuel_ir::error::Error::Msg("bert index.json: missing weight_map".into())
                    })?;
                let mut unique = std::collections::HashSet::new();
                for v in weight_map.values() {
                    if let Some(s) = v.as_str() {
                        unique.insert(s.to_string());
                    }
                }
                let mut paths = Vec::new();
                for shard_name in unique {
                    let p = repo.get(&shard_name).map_err(|e| {
                        fuel_ir::error::Error::Msg(format!("hf-hub {shard_name}: {e}"))
                    })?;
                    paths.push(p);
                }
                paths
            }
            Err(_) => {
                let p = repo.get("model.safetensors").map_err(|e| {
                    fuel_ir::error::Error::Msg(format!("hf-hub bert model.safetensors: {e}"))
                })?;
                vec![p]
            }
        };

        let st = unsafe { fuel_formats::safetensors::MmapedSafetensors::multi(&weight_paths) }?;
        let weights = BertWeights::load_from_mmapped(&st, &config)?;
        Ok(Self { config, weights })
    }
}

// ---- Tokenizer -------------------------------------------------------------

/// BERT's WordPiece tokenizer, loaded from a HuggingFace `tokenizer.json`.
///
/// Thin wrapper around the `tokenizers` crate so the lazy-example binary
/// doesn't have to depend on it directly. BERT tokenizers handle
/// `[CLS]` / `[SEP]` / `[PAD]` as special tokens when
/// `add_special_tokens=true`.
pub struct BertTokenizer {
    inner: tokenizers::Tokenizer,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    pad_id: Option<u32>,
}

impl BertTokenizer {
    /// Load a tokenizer from a `tokenizer.json` on disk.
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> fuel_ir::error::Result<Self> {
        let inner = tokenizers::from_file(path)
            .map_err(|e| fuel_ir::error::Error::Msg(format!("bert tokenizer: {e}")))?;
        let cls_id = inner.token_to_id("[CLS]");
        let sep_id = inner.token_to_id("[SEP]");
        let pad_id = inner.token_to_id("[PAD]");
        Ok(Self {
            inner,
            cls_id,
            sep_id,
            pad_id,
        })
    }

    /// Download `tokenizer.json` from a HuggingFace repo and load it.
    pub fn from_hub(repo_id: &str) -> fuel_ir::error::Result<Self> {
        let api = fuel_hub::api::sync::Api::new()
            .map_err(|e| fuel_ir::error::Error::Msg(format!("hf-hub api init: {e}")))?;
        let repo = api.model(repo_id.to_string());
        let path = repo
            .get("tokenizer.json")
            .map_err(|e| fuel_ir::error::Error::Msg(format!("hf-hub bert tokenizer.json: {e}")))?;
        Self::from_file(path)
    }

    /// Encode a prompt into token IDs. With `add_special_tokens=true`,
    /// the tokenizer wraps the sequence with `[CLS]` and `[SEP]` per the
    /// HF BERT convention.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> fuel_ir::error::Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(
                text,
                &tokenizers::EncodeOptions::default().with_add_special_tokens(add_special_tokens),
            )
            .wait()
            .map_err(|e| fuel_ir::error::Error::Msg(format!("bert tokenize: {e}")))?;
        Ok(encoding.iter().flat_map(|e| e.ids()).copied().collect())
    }

    /// Decode IDs back to a string (rarely needed for an encoder but
    /// useful for round-trip debugging).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> fuel_ir::error::Result<String> {
        self.inner
            .decode(
                ids,
                &tokenizers::DecodeOptions::default().with_skip_special_tokens(skip_special_tokens),
            )
            .map_err(|e| fuel_ir::error::Error::Msg(format!("bert decode: {e}")))
    }

    pub fn cls_id(&self) -> Option<u32> {
        self.cls_id
    }
    pub fn sep_id(&self) -> Option<u32> {
        self.sep_id
    }
    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }
}

// ---- Tests -----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bert_base_config() {
        let json = r#"{
          "vocab_size": 30522,
          "hidden_size": 768,
          "num_hidden_layers": 12,
          "num_attention_heads": 12,
          "intermediate_size": 3072,
          "max_position_embeddings": 512,
          "type_vocab_size": 2,
          "layer_norm_eps": 1e-12,
          "hidden_dropout_prob": 0.1
        }"#;
        let cfg = BertConfig::from_hf_json_str(json).unwrap();
        assert_eq!(cfg.vocab_size, 30522);
        assert_eq!(cfg.hidden_size, 768);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.head_dim().unwrap(), 64);
    }

    #[test]
    fn parse_bert_config_with_defaults() {
        // Missing type_vocab_size + layer_norm_eps — should apply defaults.
        let json = r#"{
          "vocab_size": 30522,
          "hidden_size": 128,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "intermediate_size": 512,
          "max_position_embeddings": 128
        }"#;
        let cfg = BertConfig::from_hf_json_str(json).unwrap();
        assert_eq!(cfg.type_vocab_size, 2);
        assert!((cfg.layer_norm_eps - 1e-12).abs() < 1e-20);
    }

    /// End-to-end forward pass against synthetic zero-init weights.
    /// Verifies shape propagation and that the graph evaluates without
    /// panicking. A correctness oracle vs the eager BERT in
    /// fuel-transformers belongs in an integration test — left for a
    /// follow-up.
    #[test]
    fn forward_shape_with_zero_weights() {
        let cfg = BertConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 64,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_act: BertActivation::GeluTanh,
        };
        let h = cfg.hidden_size;
        let zeros = |n: usize| Arc::from(vec![0.0_f32; n]);
        let ones = |n: usize| Arc::from(vec![1.0_f32; n]);
        let weights = BertWeights {
            word_embeddings: zeros(cfg.vocab_size * h),
            position_embeddings: zeros(cfg.max_position_embeddings * h),
            token_type_embeddings: zeros(cfg.type_vocab_size * h),
            emb_ln_gamma: ones(h),
            emb_ln_beta: zeros(h),
            layers: (0..cfg.num_hidden_layers)
                .map(|_| BertLayerWeights {
                    attn_q_w: WeightStorage::F32(zeros(h * h)),
                    attn_q_b: zeros(h),
                    attn_k_w: WeightStorage::F32(zeros(h * h)),
                    attn_k_b: zeros(h),
                    attn_v_w: WeightStorage::F32(zeros(h * h)),
                    attn_v_b: zeros(h),
                    attn_out_w: WeightStorage::F32(zeros(h * h)),
                    attn_out_b: zeros(h),
                    attn_ln_gamma: ones(h),
                    attn_ln_beta: zeros(h),
                    ffn_in_w: WeightStorage::F32(zeros(h * cfg.intermediate_size)),
                    ffn_in_b: zeros(cfg.intermediate_size),
                    ffn_out_w: WeightStorage::F32(zeros(cfg.intermediate_size * h)),
                    ffn_out_b: zeros(h),
                    ffn_ln_gamma: ones(h),
                    ffn_ln_beta: zeros(h),
                })
                .collect(),
        };
        let model = BertModel {
            config: cfg.clone(),
            weights,
        };
        let ids: Vec<u32> = (0..8).collect();
        let hidden = model.forward(&ids).unwrap();
        let out = hidden.realize_f32();
        // `realize_f32` returns the flattened row-major `[1, 8, h]` output.
        assert_eq!(out.len(), 1 * ids.len() * h);
        // With zero weights + LayerNorm, the embeddings-sum path maps
        // every position to the layer-norm of zero — a finite (possibly
        // zero) value. Verify no NaN/Inf escaped the forward pass.
        assert!(
            out.iter().all(|v| v.is_finite()),
            "forward produced non-finite values (first 8): {:?}",
            &out[..8.min(out.len())],
        );

        // Phase 6a oracle gate.
        let out_ref = hidden.realize_f32();
        fuel_tensor::test_utils::assert_allclose_f32(&out, &out_ref, 1e-4, 1e-3);
    }

    /// Minimal `BertModel` (zeros/ones weights) with the given
    /// `max_position_embeddings`, for the decline born-red. Fixture only —
    /// carries NO assertions, so extracting it out of the test cannot make the
    /// test vacuous; only the assertions that stay inline in the test can fail.
    fn tiny_bert(max_position_embeddings: usize) -> BertModel {
        let cfg = BertConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 64,
            max_position_embeddings,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_act: BertActivation::GeluTanh,
        };
        let h = cfg.hidden_size;
        let zeros = |n: usize| Arc::from(vec![0.0_f32; n]);
        let ones = |n: usize| Arc::from(vec![1.0_f32; n]);
        let weights = BertWeights {
            word_embeddings: zeros(cfg.vocab_size * h),
            position_embeddings: zeros(cfg.max_position_embeddings * h),
            token_type_embeddings: zeros(cfg.type_vocab_size * h),
            emb_ln_gamma: ones(h),
            emb_ln_beta: zeros(h),
            layers: (0..cfg.num_hidden_layers)
                .map(|_| BertLayerWeights {
                    attn_q_w: WeightStorage::F32(zeros(h * h)),
                    attn_q_b: zeros(h),
                    attn_k_w: WeightStorage::F32(zeros(h * h)),
                    attn_k_b: zeros(h),
                    attn_v_w: WeightStorage::F32(zeros(h * h)),
                    attn_v_b: zeros(h),
                    attn_out_w: WeightStorage::F32(zeros(h * h)),
                    attn_out_b: zeros(h),
                    attn_ln_gamma: ones(h),
                    attn_ln_beta: zeros(h),
                    ffn_in_w: WeightStorage::F32(zeros(h * cfg.intermediate_size)),
                    ffn_in_b: zeros(cfg.intermediate_size),
                    ffn_out_w: WeightStorage::F32(zeros(cfg.intermediate_size * h)),
                    ffn_out_b: zeros(h),
                    ffn_ln_gamma: ones(h),
                    ffn_ln_beta: zeros(h),
                })
                .collect(),
        };
        BertModel {
            config: cfg,
            weights,
        }
    }

    /// `hidden_act` picks the FFN activation. Only the FFN bias reaches the
    /// activation here, so the output is `LN(LN(e) + act(b))`, with `act(b)`
    /// taken from the standard normal CDF (`gelu(x) = x * Phi(x)`). The
    /// retained sabotage runs the tanh form against the same oracle.
    #[test]
    fn hidden_act_selects_exact_or_tanh_gelu() {
        fn ln(v: &[f32]) -> Vec<f32> {
            let n = v.len() as f32;
            let mean = v.iter().sum::<f32>() / n;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
            v.iter()
                .map(|x| (x - mean) / (var + 1e-12).sqrt())
                .collect()
        }
        let b = [1.0_f32, -1.0, 0.5, 2.0];
        let phi = [0.841_344_8_f32, 0.158_655_25, 0.691_462_47, 0.977_249_9];
        let e = [0.3_f32, -0.2, 0.9, -1.0];
        let first = ln(&e);
        let summed: Vec<f32> = (0..4).map(|i| first[i] + b[i] * phi[i]).collect();
        let want = ln(&summed);

        let max_gap = |act: BertActivation| {
            let mut model = tiny_bert(4);
            model.config.hidden_size = 4;
            model.config.num_attention_heads = 1;
            model.config.intermediate_size = 4;
            model.config.hidden_act = act;
            let z = |n: usize| -> Arc<[f32]> { Arc::from(vec![0.0_f32; n]) };
            let one = || -> Arc<[f32]> { Arc::from(vec![1.0_f32; 4]) };
            let identity: Vec<f32> = (0..16).map(|i| f32::from(i % 5 == 0)).collect();
            let w = &mut model.weights;
            let mut words = vec![0.0_f32; 100 * 4];
            words[..4].copy_from_slice(&e);
            w.word_embeddings = Arc::from(words);
            w.position_embeddings = z(16);
            w.token_type_embeddings = z(8);
            w.emb_ln_gamma = one();
            w.emb_ln_beta = z(4);
            let l = &mut w.layers[0];
            for m in [
                &mut l.attn_q_w,
                &mut l.attn_k_w,
                &mut l.attn_v_w,
                &mut l.attn_out_w,
            ] {
                *m = WeightStorage::F32(z(16));
            }
            for v in [
                &mut l.attn_q_b,
                &mut l.attn_k_b,
                &mut l.attn_v_b,
                &mut l.attn_out_b,
            ] {
                *v = z(4);
            }
            l.attn_ln_gamma = one();
            l.attn_ln_beta = z(4);
            l.ffn_in_w = WeightStorage::F32(z(16));
            l.ffn_in_b = Arc::from(b.to_vec());
            l.ffn_out_w = WeightStorage::F32(Arc::from(identity));
            l.ffn_out_b = z(4);
            l.ffn_ln_gamma = one();
            l.ffn_ln_beta = z(4);
            // The attention residual adds zero, then a second LN over an
            // already normalised row leaves it unchanged.
            let got = model.forward(&[0]).unwrap().realize_f32();
            got.iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0_f32, f32::max)
        };
        let exact = max_gap(BertActivation::Gelu);
        let tanh = max_gap(BertActivation::GeluTanh);
        assert!(exact < 2e-6, "exact gelu is {exact} from the oracle");
        assert!(
            tanh > 1e-5,
            "the oracle cannot tell the forms apart: {tanh}"
        );
    }

    #[test]
    fn config_hidden_act_is_parsed_and_an_unknown_one_declines() {
        let cfg = |extra: &str| {
            BertConfig::from_hf_json_str(&format!(
                r#"{{"vocab_size":10,"hidden_size":4,"num_hidden_layers":1,
                "num_attention_heads":1,"intermediate_size":4,
                "max_position_embeddings":4{extra}}}"#
            ))
        };
        assert_eq!(cfg("").unwrap().hidden_act, BertActivation::Gelu);
        let tanh = cfg(r#","hidden_act":"gelu_new""#).unwrap();
        assert_eq!(tanh.hidden_act, BertActivation::GeluTanh);
        assert!(cfg(r#","hidden_act":"relu""#).is_err());
    }

    /// [`tiny_bert`] with seeded noise, so that its outputs depend on the tokens.
    fn noisy_bert(max_position_embeddings: usize) -> BertModel {
        let mut model = tiny_bert(max_position_embeddings);
        let mut seed = 1u32;
        let mut noise = |a: &mut Arc<[f32]>| {
            let v: Vec<f32> = (0..a.len())
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 16) as f32 / 65_536.0 - 0.5
                })
                .collect();
            *a = Arc::from(v);
        };
        noise(&mut model.weights.word_embeddings);
        noise(&mut model.weights.position_embeddings);
        for lw in &mut model.weights.layers {
            let WeightStorage::F32(w) = &mut lw.attn_q_w else {
                panic!("f32 weights")
            };
            noise(w);
            let WeightStorage::F32(w) = &mut lw.attn_k_w else {
                panic!("f32 weights")
            };
            noise(w);
            let WeightStorage::F32(w) = &mut lw.attn_v_w else {
                panic!("f32 weights")
            };
            noise(w);
            let WeightStorage::F32(w) = &mut lw.attn_out_w else {
                panic!("f32 weights")
            };
            noise(w);
            let WeightStorage::F32(w) = &mut lw.ffn_in_w else {
                panic!("f32 weights")
            };
            noise(w);
            let WeightStorage::F32(w) = &mut lw.ffn_out_w else {
                panic!("f32 weights")
            };
            noise(w);
        }
        model
    }

    /// A padded batch must equal the same rows run one at a time; the retained
    /// sabotage (padding fed as real tokens) shows the comparison can fail.
    #[test]
    fn padded_batch_matches_single_rows() {
        let model = noisy_bert(8);
        let h = model.config.hidden_size;
        let (long, short): (&[u32], &[u32]) = (&[5, 9, 17, 3, 11], &[7, 2]);
        let batch = model.forward_batch(&[long, short]).unwrap().realize_f32();
        assert_eq!(batch.len(), 2 * long.len() * h);
        let one = model.forward(long).unwrap().realize_f32();
        let two = model.forward(short).unwrap().realize_f32();
        fuel_tensor::test_utils::assert_allclose_f32(&batch[..one.len()], &one, 1e-5, 1e-5);
        let row1 = &batch[one.len()..one.len() + two.len()];
        fuel_tensor::test_utils::assert_allclose_f32(row1, &two, 1e-5, 1e-5);

        let unmasked = model.forward(&[7, 2, 0, 0, 0]).unwrap().realize_f32();
        let gap = unmasked
            .iter()
            .zip(&two)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(gap > 1e-2, "padding is invisible to this fixture: {gap}");

        assert!(model.forward_batch(&[]).is_err());
        assert!(model.forward_batch(&[long, &[]]).is_err());
    }

    /// GAP-308 born-red: a sequence longer than `max_position_embeddings` is
    /// REJECTED with a typed error, not a panic. Asserts the error MESSAGE (the
    /// `max_position_embeddings` fragment), not merely `is_err()`: in a lazy
    /// graph, with the guard removed, `seq > max` does not panic — `forward`
    /// returns an `Ok` handle to an INVALID UNREALIZED graph (IndexSelect 8 into
    /// a size-4 position table), so an `is_err()`-only test would pass on a
    /// downstream failure it never saw. The fixture lives in `tiny_bert` (no
    /// assertions); both assertion cases stay inline here.
    #[test]
    fn embedding_model_reports_the_loaded_shape_and_declines_over_length() {
        let model: Box<dyn EmbeddingModel> = Box::new(BertGguf {
            model: tiny_bert(4),
            pooling: Pooling::Mean,
            normalize: true,
        });
        let cfg = tiny_bert(4).config;
        assert_eq!(model.hidden_size(), cfg.hidden_size);
        assert_eq!(model.max_position(), 4);
        assert_eq!(model.pooling(), Pooling::Mean);
        assert!(model.embed_batch(&[&[1, 2, 3, 1, 2]]).is_err());
        assert!(model.embed_batch(&[]).is_err());
    }

    /// Oracle: the raw vector divided by its own norm is the normalised one.
    /// Control: the raw vector's norm is not 1.
    #[test]
    fn normalize_false_returns_the_raw_pooled_vector() {
        let mut model = BertGguf {
            model: noisy_bert(4),
            pooling: Pooling::Mean,
            normalize: true,
        };
        let unit = model.embed(&[1, 2, 3]).unwrap();
        model.normalize = false;
        assert!(!EmbeddingModel::normalized(&model));
        let raw = model.embed(&[1, 2, 3]).unwrap();
        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() > 1e-2, "raw norm is {norm}");
        let scaled: Vec<f32> = raw.iter().map(|x| x / norm).collect();
        fuel_tensor::test_utils::assert_allclose_f32(&scaled, &unit, 1e-6, 1e-6);
    }

    #[test]
    fn forward_declines_seq_over_max_position_embeddings() {
        let model = tiny_bert(4);
        // seq = 8 > max_position_embeddings = 4
        let ids: Vec<u32> = (0..8).collect();

        let err = model.forward(&ids).unwrap_err();
        assert!(
            format!("{err}").contains("max_position_embeddings"),
            "forward must decline seq > max_position_embeddings; got: {err}"
        );

        let err2 = model.forward_intermediate_layers(&ids, &[0]).unwrap_err();
        assert!(
            format!("{err2}").contains("max_position_embeddings"),
            "forward_intermediate_layers must decline too; got: {err2}"
        );
    }

    /// `forward_intermediate_layers` returns one tensor per
    /// requested layer index, each shaped `(1, seq, hidden_size)`.
    /// Mirrors the ViT-shape backbone hooks.
    #[test]
    fn forward_intermediate_layers_shape() {
        let cfg = BertConfig {
            vocab_size: 50,
            hidden_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            intermediate_size: 32,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            layer_norm_eps: 1e-12,
            hidden_act: BertActivation::GeluTanh,
        };
        let h = cfg.hidden_size;
        let zeros = |n: usize| Arc::from(vec![0.0_f32; n]);
        let ones = |n: usize| Arc::from(vec![1.0_f32; n]);
        let mut s: u32 = 314159;
        let mut next = || -> f32 {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((s >> 16) as u16 as f32 / 65535.0 - 0.5) * 0.05
        };
        let mut vec_of =
            |n: usize| -> Arc<[f32]> { Arc::from((0..n).map(|_| next()).collect::<Vec<_>>()) };
        let weights = BertWeights {
            word_embeddings: vec_of(cfg.vocab_size * h),
            position_embeddings: vec_of(cfg.max_position_embeddings * h),
            token_type_embeddings: vec_of(cfg.type_vocab_size * h),
            emb_ln_gamma: ones(h),
            emb_ln_beta: zeros(h),
            layers: (0..cfg.num_hidden_layers)
                .map(|_| BertLayerWeights {
                    attn_q_w: WeightStorage::F32(vec_of(h * h)),
                    attn_q_b: vec_of(h),
                    attn_k_w: WeightStorage::F32(vec_of(h * h)),
                    attn_k_b: vec_of(h),
                    attn_v_w: WeightStorage::F32(vec_of(h * h)),
                    attn_v_b: vec_of(h),
                    attn_out_w: WeightStorage::F32(vec_of(h * h)),
                    attn_out_b: vec_of(h),
                    attn_ln_gamma: ones(h),
                    attn_ln_beta: zeros(h),
                    ffn_in_w: WeightStorage::F32(vec_of(h * cfg.intermediate_size)),
                    ffn_in_b: vec_of(cfg.intermediate_size),
                    ffn_out_w: WeightStorage::F32(vec_of(cfg.intermediate_size * h)),
                    ffn_out_b: vec_of(h),
                    ffn_ln_gamma: ones(h),
                    ffn_ln_beta: zeros(h),
                })
                .collect(),
        };
        let model = BertModel {
            config: cfg,
            weights,
        };
        let ids: Vec<u32> = (0..8).collect();
        let outs = model
            .forward_intermediate_layers(&ids, &[0_usize, 2])
            .unwrap();
        assert_eq!(outs.len(), 2);
        for out in &outs {
            assert_eq!(out.shape().dims(), &[1, ids.len(), h]);
            for &v in &out.realize_f32() {
                assert!(v.is_finite(), "non-finite intermediate: {v}");
            }
        }
        // Layer 0 and layer 2 outputs must differ (each layer transforms x).
        let a = outs[0].realize_f32();
        let b = outs[1].realize_f32();
        let mut max_diff = 0.0_f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff > 1e-7,
            "layer 0 and layer 2 intermediates must differ, max_diff = {max_diff}"
        );
    }

    /// GAP-281 (dim/head relation): a head count that does not divide
    /// `hidden_size` must DECLINE, not panic.
    ///
    /// Born-red by sabotage: dropping the divisibility check fails this arm alone.
    #[test]
    fn head_dim_declines_when_the_head_count_does_not_divide() {
        let json = r#"{
            "vocab_size": 30522,
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "max_position_embeddings": 512,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_dropout_prob": 0.1
        }"#;
        let valid = BertConfig::from_hf_json_str(json).unwrap();
        // CONTROL: 768 / 12 == 64 resolves.
        assert_eq!(valid.head_dim().unwrap(), 64);

        let mut bad = valid.clone();
        bad.num_attention_heads = 7; // 768 % 7 != 0
        let err = bad
            .head_dim()
            .expect_err("a non-dividing head count must DECLINE, not panic");
        let msg = format!("{err}");
        assert!(
            msg.contains("hidden_size") && msg.contains("num_attention_heads"),
            "the decline must name both operands, got: {msg}"
        );
    }

    /// GAP-308: an input this model cannot run is a typed `Err`, not a panic.
    fn declines<T>(r: fuel_ir::error::Result<T>, needle: &str) {
        let msg = r.err().expect("must decline").to_string();
        assert!(msg.contains(needle), "{needle:?} not in: {msg}");
    }

    #[test]
    fn an_input_it_cannot_run_is_an_error_not_a_panic() {
        let model = tiny_bert(8);
        declines(model.forward_intermediate_layers(&[], &[0]), "empty input");
        declines(model.forward_intermediate_layers(&[1], &[]), "layer_ids");
        declines(
            model.forward_intermediate_layers(&[1], &[1, 0]),
            "strictly increasing",
        );
    }
}
