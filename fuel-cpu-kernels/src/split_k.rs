// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reference matmul over a **caller-stated** split of the contracted axis
//! (ROADMAP row 172 item 4).
//!
//! The caller states `k_slices`. Slice `i` is the fixed range
//! `[i * K / s, (i + 1) * K / s)`, and `K` must be a multiple of `s`. Nothing
//! here picks or balances the count. Slices run one after another; each
//! partial is added in ascending slice order. For `s > 1` the sum is
//! re-associated, so the bits can differ from `s = 1`.

/// `out[m, n] = a[m, k] x b[k, n]`, row-major, summed in `k_slices` partials.
/// `Err` when `k_slices` is zero, does not divide `k`, or a length is wrong.
pub fn matmul_k_slices_f32(
    a: &[f32],
    b: &[f32],
    (m, k, n): (usize, usize, usize),
    k_slices: usize,
    out: &mut [f32],
) -> Result<(), &'static str> {
    if k_slices == 0 || k % k_slices != 0 {
        return Err("k_slices must be positive and divide K");
    }
    if Some(a.len()) != m.checked_mul(k)
        || Some(b.len()) != k.checked_mul(n)
        || Some(out.len()) != m.checked_mul(n)
    {
        return Err("operand length does not match (M, K, N)");
    }
    let len = k / k_slices;
    out.fill(0.0);
    for slice in 0..k_slices {
        for i in 0..m {
            for j in 0..n {
                let mut partial = 0.0f32;
                for p in slice * len..(slice + 1) * len {
                    partial += a[i * k + p] * b[p * n + j];
                }
                out[i * n + j] += partial;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(a: &[f32], b: &[f32], dims: (usize, usize, usize), s: usize) -> Vec<f32> {
        let mut out = vec![f32::NAN; dims.0 * dims.2];
        matmul_k_slices_f32(a, b, dims, s, &mut out).expect("valid split");
        out
    }

    #[test]
    fn every_dividing_split_of_integer_data_gives_the_same_product() {
        let a: Vec<f32> = (0..2 * 12).map(|v| (v % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..12 * 3).map(|v| (v % 5) as f32 - 2.0).collect();
        let want: Vec<f32> = (0..2 * 3)
            .map(|ij| {
                let (i, j) = (ij / 3, ij % 3);
                (0..12).map(|p| a[i * 12 + p] * b[p * 3 + j]).sum()
            })
            .collect();
        for s in [1, 2, 3, 4, 6, 12] {
            assert_eq!(run(&a, &b, (2, 12, 3), s), want, "s = {s}");
        }
    }

    /// The slice boundaries and the combine order are observable: with
    /// `[1e8, 1, -1e8, 1]` one slice sums left to right to 1, two slices give
    /// `1e8 + -1e8 = 0`.
    #[test]
    fn the_stated_split_is_the_one_that_is_summed() {
        let a = [1e8f32, 1.0, -1e8, 1.0];
        let b = [1.0f32; 4];
        assert_eq!(run(&a, &b, (1, 4, 1), 1), [1.0]);
        assert_eq!(run(&a, &b, (1, 4, 1), 2), [0.0]);
    }

    #[test]
    fn a_split_that_does_not_divide_k_is_refused() {
        let mut out = [0.0f32];
        let (a, b) = ([1.0f32; 4], [1.0f32; 4]);
        for s in [0, 3, 8] {
            assert!(matmul_k_slices_f32(&a, &b, (1, 4, 1), s, &mut out).is_err());
        }
        assert!(matmul_k_slices_f32(&a[..3], &b, (1, 4, 1), 2, &mut out).is_err());
    }
}
