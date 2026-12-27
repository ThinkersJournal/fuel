// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `IndexedMatMul` accuracy measurement (ROADMAP row 180): `out[r] = a[r] @ w[ids[r]]`
//! against an `f64` product of the f32 activations and the (dequantized) selected weights, by the
//! same metric and input range as the other claims.

use fuel_ir::DType;
use fuel_ir::dispatch::OpKind;
use fuel_quantized::{BlockQ4K, BlockQ6K, GgmlType};

use super::accuracy_common::{Claim, OpAccuracy, Runner, case, f32_tensor, scaled};
use super::bit_stability::{HostTensor, VerifyError};
use crate::kernel::{BindingEntry, MatmulM, OpParams};
use fuel_graph::QuantType;

/// Weights in the stack.
const STACK: usize = 4;

/// Which weight each row takes: every one, repeated and out of order.
fn ids(rows: usize) -> Vec<u32> {
    (0..rows).map(|r| ((r * 3 + 2) % STACK) as u32).collect()
}

/// `(rows, n, k)`: the gate/up and down projections of Laguna XS (2048 -> 512 -> 2048), a wide
/// `k`, and small ragged ones. Every `k` is a multiple of 256 (the quantized kernels need it).
const SHAPES: [(usize, usize, usize); 6] = [
    (1, 64, 256),
    (8, 512, 2048),
    (40, 2048, 512),
    (3, 67, 512),
    (64, 96, 1024),
    (5, 200, 8192),
];

const SEEDS: [u64; 4] = [1, 2, 3, 4];

fn u32_tensor(data: &[u32]) -> HostTensor {
    HostTensor {
        dtype: DType::U32,
        shape: vec![data.len()],
        bytes: bytemuck::cast_slice(data).to_vec(),
    }
}

/// `x[r] @ w[ids[r]]`, with the stack stored `[E, n, k]`.
fn reference(x: &[f32], stack: &[f32], ids: &[u32], (n, k): (usize, usize)) -> Vec<f64> {
    let mut want = Vec::with_capacity(ids.len() * n);
    for (r, &id) in ids.iter().enumerate() {
        let w = &stack[id as usize * n * k..][..n * k];
        for o in 0..n {
            want.push(
                (0..k)
                    .map(|c| f64::from(x[r * k + c]) * f64::from(w[o * k + c]))
                    .sum(),
            );
        }
    }
    want
}

/// The F32 binding: the stack is stored `[E, k, n]`.
pub(crate) fn measure_indexed_f32(
    run: &Runner,
    entry: &BindingEntry,
    claim: Claim,
) -> Result<OpAccuracy, VerifyError> {
    let mut cases = Vec::new();
    for &(rows, n, k) in &SHAPES {
        for seed in SEEDS {
            let w = scaled(STACK * k * n, 0x5000 + seed, 1.0);
            let x = scaled(rows * k, 0x6000 + seed, 1.0);
            let ids = ids(rows);
            let mut transposed = vec![0.0f32; w.len()];
            for e in 0..STACK {
                for i in 0..k {
                    for o in 0..n {
                        transposed[(e * n + o) * k + i] = w[(e * k + i) * n + o];
                    }
                }
            }
            let params = OpParams::Matmul {
                lhs_batch_dims: vec![],
                rhs_batch_dims: vec![STACK],
                m: rows,
                n,
                k,
                m_compute: MatmulM::All,
            };
            let got = run(
                entry,
                params,
                &[
                    f32_tensor(vec![rows, k], &x),
                    u32_tensor(&ids),
                    f32_tensor(vec![STACK, k, n], &w),
                ],
                vec![rows, n],
            )?;
            let want = reference(&x, &transposed, &ids, (n, k));
            cases.push(case(
                format!("f32 rows={rows} n={n} k={k} seed={seed}"),
                &got,
                &want,
            ));
        }
    }
    Ok(OpAccuracy::new(
        OpKind::IndexedMatMul,
        &[DType::F32, DType::U32, DType::F32, DType::F32],
        claim,
        entry,
        cases,
        "f64 product of the f32 activations and the selected weights",
        "uniform [-1, 1) activations and weights",
    ))
}

/// The stack's bytes, and the f32 weights they stand for, `[E, n, k]`.
fn quantize<T: GgmlType>(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, mut dense) = (Vec::new(), Vec::new());
    for e in 0..STACK {
        let w = scaled(n * k, 0x7000 + seed * 16 + e as u64, 1.0);
        let mut blocks = vec![T::zeros(); n * k / T::BLCK_SIZE];
        fuel_quantized::from_float_checked(&w, &mut blocks).expect("lengths derived from n and k");
        let mut deq = vec![0.0f32; n * k];
        fuel_quantized::to_float_checked(&blocks, &mut deq).expect("lengths derived from n and k");
        bytes.extend_from_slice(bytemuck::cast_slice(&blocks));
        dense.extend(deq);
    }
    (bytes, dense)
}

fn bf16(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let w: Vec<half::bf16> = scaled(STACK * n * k, 0x7800 + seed, 1.0)
        .into_iter()
        .map(half::bf16::from_f32)
        .collect();
    let dense = w.iter().map(|v| v.to_f32()).collect();
    (bytemuck::cast_slice(&w).to_vec(), dense)
}

/// The u32-word binding: Q4_K, Q6_K and BF16 stacks.
pub(crate) fn measure_indexed_words(
    run: &Runner,
    entry: &BindingEntry,
    claim: Claim,
) -> Result<OpAccuracy, VerifyError> {
    let mut cases = Vec::new();
    for &(rows, n, k) in &SHAPES {
        for seed in SEEDS {
            let x = scaled(rows * k, 0x6000 + seed, 1.0);
            let ids = ids(rows);
            let quantized = |quant_type| OpParams::QMatMul {
                quant_type,
                batch_count: STACK,
                m: rows,
                n,
                k,
            };
            let stacks = [
                (
                    "q4_k",
                    quantized(QuantType::Q4_K_M),
                    quantize::<BlockQ4K>(n, k, seed),
                ),
                (
                    "q6_k",
                    quantized(QuantType::Q6K),
                    quantize::<BlockQ6K>(n, k, seed),
                ),
                (
                    "bf16",
                    OpParams::IndexedBf16MatMul {
                        batch_count: STACK,
                        m: rows,
                        n,
                        k,
                    },
                    bf16(n, k, seed),
                ),
            ];
            for (name, params, (mut bytes, dense)) in stacks {
                bytes.resize(bytes.len().next_multiple_of(4), 0);
                let weights = HostTensor {
                    dtype: DType::U32,
                    shape: vec![bytes.len() / 4],
                    bytes,
                };
                let got = run(
                    entry,
                    params,
                    &[f32_tensor(vec![rows, k], &x), u32_tensor(&ids), weights],
                    vec![rows, n],
                )?;
                let want = reference(&x, &dense, &ids, (n, k));
                cases.push(case(
                    format!("{name} rows={rows} n={n} k={k} seed={seed}"),
                    &got,
                    &want,
                ));
            }
        }
    }
    Ok(OpAccuracy::new(
        OpKind::IndexedMatMul,
        &[DType::F32, DType::U32, DType::U32, DType::F32],
        claim,
        entry,
        cases,
        "f64 product of the f32 activations and the selected dequantized weights",
        "uniform [-1, 1) activations and weights (Q4_K, Q6_K, BF16)",
    ))
}
