// SPDX-License-Identifier: MIT OR Apache-2.0
//! The shared text-embedding surface (ROADMAP row 173): what a caller needs from
//! any encoder without knowing which family it is.

/// How a sequence of hidden states is reduced to one vector. Read from the
/// model file (GGUF `<arch>.pooling_type`, llama.cpp encoding: 0 none, 1 mean,
/// 2 CLS, 3 last token), never hard-coded per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// No reduction: the caller wants per-token states.
    None,
    /// Mean over the sequence's own tokens (padding excluded).
    Mean,
    /// The first token (`[CLS]`).
    Cls,
    /// The last token.
    LastToken,
}

/// A text encoder that turns token-id sequences into L2-normalised vectors.
/// The caller tokenizes, and the ids include the model's special tokens.
pub trait EmbeddingModel {
    /// One vector of [`Self::hidden_size`] floats per row, in row order. An
    /// empty batch, an empty row or a row longer than [`Self::max_position`] is
    /// an error; nothing is truncated.
    fn embed_batch(&self, batch: &[&[u32]]) -> fuel_ir::error::Result<Vec<Vec<f32>>>;

    /// Width of each returned vector.
    fn hidden_size(&self) -> usize;

    /// Longest sequence the model accepts, in tokens.
    fn max_position(&self) -> usize;

    /// The pooling the model file declares.
    fn pooling(&self) -> Pooling;
}
