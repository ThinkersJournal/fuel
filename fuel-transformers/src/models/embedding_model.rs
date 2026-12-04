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

/// A text encoder that turns each token-id sequence into one pooled vector,
/// L2-normalised unless [`Self::normalized`] says otherwise.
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

    /// Whether [`Self::embed_batch`] L2-normalises each vector.
    fn normalized(&self) -> bool;
}

/// Shorten a Matryoshka-trained embedding to `dim` values, in the order
/// nomic-embed-text-v1.5 asks for: layer norm over the FULL width, then
/// truncate, then L2-normalise. `vector` may already be L2-normalised: the layer
/// norm's division and any earlier scale are removed by the final L2, so only
/// the full-width mean subtraction changes the direction.
///
/// For models trained for plain truncate-and-renormalise (mxbai) this is the
/// wrong function.
pub fn matryoshka_layer_norm_truncate(
    vector: &[f32],
    dim: usize,
) -> fuel_ir::error::Result<Vec<f32>> {
    if dim == 0 || dim > vector.len() {
        fuel_ir::bail!("matryoshka: dim {dim} is not in 1..={}", vector.len());
    }
    let mean = vector.iter().sum::<f32>() / vector.len() as f32;
    let mut out: Vec<f32> = vector[..dim].iter().map(|x| x - mean).collect();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        fuel_ir::bail!("matryoshka: the first {dim} values have no direction");
    }
    out.iter_mut().for_each(|x| *x /= norm);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Oracle: the three steps written out (layer norm with its variance
    /// divide, truncate, L2). Control: truncate without the layer norm differs.
    #[test]
    fn matryoshka_equals_layer_norm_then_truncate_then_l2() {
        let v = [3.0_f32, 1.0, 2.0, 6.0];
        let l2 = |x: Vec<f32>| {
            let n = x.iter().map(|a| a * a).sum::<f32>().sqrt();
            x.into_iter().map(|a| a / n).collect::<Vec<_>>()
        };
        // mean 3, population variance 3.5
        let ln: Vec<f32> = v.iter().map(|x| (x - 3.0) / 3.5_f32.sqrt()).collect();
        let want = l2(ln[..2].to_vec());
        for input in [v.to_vec(), l2(v.to_vec())] {
            let got = matryoshka_layer_norm_truncate(&input, 2).unwrap();
            fuel_tensor::test_utils::assert_allclose_f32(&got, &want, 1e-6, 1e-6);
        }
        let plain = l2(v[..2].to_vec());
        assert!((plain[1] - want[1]).abs() > 0.1);

        assert!(matryoshka_layer_norm_truncate(&v, 0).is_err());
        assert!(matryoshka_layer_norm_truncate(&v, 5).is_err());
        assert!(matryoshka_layer_norm_truncate(&[1.0, 1.0], 1).is_err());
    }
}
