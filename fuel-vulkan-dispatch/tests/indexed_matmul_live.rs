// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Vulkan IndexedMatMul shaders (ROADMAP row 180) against a host reference:
//! `out[r] = a[r] @ w[ids[r]]`, with F32, BF16, Q4_K and Q6_K weight stacks. Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-vulkan-dispatch
//! --test indexed_matmul_live`.

use fuel_quantized::{BlockQ4K, BlockQ6K, GgmlType};
use fuel_vulkan_backend::{IndexedWeights, VulkanBackend};
use std::sync::Arc;

const STACK: usize = 5;
const K: usize = 512;
/// Odd, so that a Q6_K weight (210-byte blocks) does not end on a `u32`.
const N: usize = 67;
/// Rows pick every weight, repeat some, and go backwards.
const IDS: [u32; 9] = [4, 0, 3, 3, 1, 2, 0, 4, 2];

fn uniform(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// `a[row] @ dense[ids[row]]` in f64, `dense` being `[STACK, N, K]` (the
/// quantized block order) when `transposed`, else `[STACK, K, N]`.
fn reference(a: &[f32], dense: &[f32], ids: &[u32], transposed: bool) -> Vec<f64> {
    let mut out = Vec::with_capacity(ids.len() * N);
    for (row, &id) in ids.iter().enumerate() {
        let w = &dense[id as usize * K * N..][..K * N];
        for col in 0..N {
            out.push(
                (0..K)
                    .map(|i| {
                        let y = if transposed {
                            w[col * K + i]
                        } else {
                            w[i * N + col]
                        };
                        f64::from(a[row * K + i]) * f64::from(y)
                    })
                    .sum(),
            );
        }
    }
    out
}

fn run(
    backend: &Arc<VulkanBackend>,
    weights: IndexedWeights,
    a: &[f32],
    ids: &[u32],
    w: &[u8],
) -> Vec<f32> {
    let av = backend
        .upload_bytes_handle(bytemuck::cast_slice(a))
        .unwrap();
    let iv = backend
        .upload_bytes_handle(bytemuck::cast_slice(ids))
        .unwrap();
    let mut padded = w.to_vec();
    padded.resize(w.len().next_multiple_of(4), 0);
    let wv = backend.upload_bytes_handle(&padded).unwrap();
    let mut out = backend.alloc_bytes_handle(ids.len() * N * 4).unwrap();
    backend
        .indexed_matmul_bytes(weights, &av, &iv, &wv, &mut out, ids.len(), STACK, K, N)
        .unwrap();
    backend
        .download_bytes(&out)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn assert_close(name: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(g) - w).abs() / w.abs().max(1.0);
        assert!(err < 1e-4, "{name}: element {i} is {g}, want {w}");
        worst = worst.max(err);
    }
    println!("{name}: worst error {worst:e} over {} elements", got.len());
}

/// A stack of `STACK` quantized weights: its bytes and its dequantized values.
fn quantized<T: GgmlType>() -> (Vec<u8>, Vec<f32>) {
    let source = uniform(STACK * N * K, 11);
    let mut blocks = vec![T::zeros(); source.len() / T::BLCK_SIZE];
    fuel_quantized::from_float_checked(&source, &mut blocks).unwrap();
    let mut dense = vec![0.0; source.len()];
    fuel_quantized::to_float_checked(&blocks, &mut dense).unwrap();
    (bytemuck::cast_slice(&blocks).to_vec(), dense)
}

#[test]
fn vulkan_indexed_matmul_f32_matches_the_host() {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let a = uniform(IDS.len() * K, 3);
    let w = uniform(STACK * K * N, 5);
    let got = run(
        &backend,
        IndexedWeights::F32,
        &a,
        &IDS,
        bytemuck::cast_slice(&w),
    );
    assert_close("f32", &got, &reference(&a, &w, &IDS, false));
    // The comparison can fail: against another weight's product, no row is within the tolerance.
    let wrong = IDS.map(|id| (id + 1) % STACK as u32);
    let other = reference(&a, &w, &wrong, false);
    for (row, (g, o)) in got.chunks(N).zip(other.chunks(N)).enumerate() {
        assert!(
            g.iter()
                .zip(o)
                .any(|(&g, &o)| (f64::from(g) - o).abs() / o.abs().max(1.0) > 1e-4),
            "row {row} also matches another weight",
        );
    }
}

#[test]
fn vulkan_indexed_matmul_bf16_matches_the_host() {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let a = uniform(IDS.len() * K, 3);
    // An odd `K * N` per weight, so weights do not all start on a `u32`.
    let halves: Vec<half::bf16> = uniform(STACK * N * K, 7)
        .iter()
        .map(|&v| half::bf16::from_f32(v))
        .collect();
    let dense: Vec<f32> = halves.iter().map(|v| v.to_f32()).collect();
    let got = run(
        &backend,
        IndexedWeights::Bf16,
        &a,
        &IDS,
        bytemuck::cast_slice(&halves),
    );
    assert_close("bf16", &got, &reference(&a, &dense, &IDS, true));
}

#[test]
fn vulkan_indexed_matmul_q4_k_matches_the_host() {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let a = uniform(IDS.len() * K, 3);
    let (bytes, dense) = quantized::<BlockQ4K>();
    let got = run(&backend, IndexedWeights::Q4K, &a, &IDS, &bytes);
    assert_close("q4_k", &got, &reference(&a, &dense, &IDS, true));
}

#[test]
fn vulkan_indexed_matmul_q6_k_matches_the_host() {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let a = uniform(IDS.len() * K, 3);
    let (bytes, dense) = quantized::<BlockQ6K>();
    let got = run(&backend, IndexedWeights::Q6K, &a, &IDS, &bytes);
    assert_close("q6_k", &got, &reference(&a, &dense, &IDS, true));
}

#[test]
fn vulkan_indexed_matmul_id_outside_the_stack_gives_a_row_of_nan() {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let a = uniform(3 * K, 3);
    let w = uniform(STACK * K * N, 5);
    let ids = [1, STACK as u32, 2];
    let got = run(
        &backend,
        IndexedWeights::F32,
        &a,
        &ids,
        bytemuck::cast_slice(&w),
    );
    assert!(
        got[N..2 * N].iter().all(|v| v.is_nan()),
        "the bad row is NaN"
    );
    assert!(
        got[..N].iter().chain(&got[2 * N..]).all(|v| v.is_finite()),
        "its neighbours are not",
    );
}
