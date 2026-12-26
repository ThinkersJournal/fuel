// SPDX-License-Identifier: MIT OR Apache-2.0
//! IndexedMatMul (ROADMAP row 180): `out[r] = a[r] @ w[ids[r]]`.

use fuel_graph::QuantType;
use fuel_ir::Shape;
use fuel_quantized::{BlockQ4K, BlockQ6K, GgmlType};
use fuel_tensor::Device;
use fuel_tensor::lazy::Tensor;
use fuel_tensor::pipelined_bridge::realize_one_as;

const ROWS: usize = 5;
const STACK: usize = 3;
const K: usize = 4;
const N: usize = 2;

fn values(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 7 + 3) % 23) as f32 * scale - 1.0)
        .collect()
}

fn operands(ids: &[u32]) -> (Tensor, Tensor, Tensor) {
    let device = Device::cpu();
    let a = Tensor::from_f32(
        values(ROWS * K, 0.25),
        Shape::from_dims(&[ROWS, K]),
        &device,
    )
    .unwrap();
    let ids = a
        .const_u32_like(ids.to_vec(), Shape::from_dims(&[ids.len()]))
        .unwrap();
    let w = a
        .const_f32_like(
            values(STACK * K * N, 0.125),
            Shape::from_dims(&[STACK, K, N]),
        )
        .unwrap();
    (a, ids, w)
}

fn expected(ids: &[u32]) -> Vec<f32> {
    let a = values(ROWS * K, 0.25);
    let w = values(STACK * K * N, 0.125);
    let mut out = vec![0.0_f32; ROWS * N];
    for r in 0..ROWS {
        for k in 0..K {
            for n in 0..N {
                out[r * N + n] += a[r * K + k] * w[(ids[r] as usize * K + k) * N + n];
            }
        }
    }
    out
}

#[test]
fn each_row_uses_the_weight_its_id_names() {
    let ids = [2_u32, 0, 1, 2, 0];
    let (a, i, w) = operands(&ids);
    let out = a.indexed_matmul(&i, &w).unwrap();
    assert_eq!(out.shape().dims(), [ROWS, N]);
    assert_eq!(out.realize_f32(), expected(&ids));
}

/// The comparison above can tell weights apart: other ids give other numbers.
#[test]
fn different_ids_give_a_different_result() {
    assert_ne!(expected(&[2, 0, 1, 2, 0]), expected(&[0, 1, 2, 0, 1]));
}

#[test]
fn an_id_outside_the_stack_is_an_error() {
    let (a, i, w) = operands(&[0, 1, STACK as u32, 0, 1]);
    let out = a.indexed_matmul(&i, &w).unwrap();
    let t = out.graph_tensor();
    let graph = t.graph().clone();
    let error = realize_one_as::<f32>(&graph, t.id(), &Device::cpu()).unwrap_err();
    assert!(error.to_string().contains("of a stack of 3"), "{error}");
}

#[test]
fn mismatched_shapes_are_rejected_when_the_graph_is_built() {
    let (a, i, w) = operands(&[0, 1, 2, 0, 1]);
    assert!(a.indexed_matmul(&w, &i).is_err());
    let short = a
        .const_u32_like(vec![0, 1], Shape::from_dims(&[2]))
        .unwrap();
    assert!(a.indexed_matmul(&short, &w).is_err());
}

// Quantized stacks (row 180, step 2). `k` is one 256-element block; `n` is odd so
// a Q6_K expert is 630 bytes, which is not a multiple of 4.
const QK: usize = 256;
const QN: usize = 3;

fn pack(bytes: &[u8]) -> Vec<u32> {
    let mut bytes = bytes.to_vec();
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// The block bytes of a `STACK`-weight stack, each `[QN, QK]`.
fn quantized_stack<T: GgmlType>() -> Vec<u8> {
    let dense: Vec<f32> = (0..STACK * QN * QK)
        .map(|i| ((i as f32) * 0.021).sin() * 0.7)
        .collect();
    let mut blocks = vec![T::zeros(); STACK * QN * QK / T::BLCK_SIZE];
    fuel_quantized::from_float_checked(&dense, &mut blocks).unwrap();
    bytemuck::cast_slice(&blocks).to_vec()
}

fn activations() -> Tensor {
    let data: Vec<f32> = (0..ROWS * QK).map(|i| ((i as f32) * 0.013).cos()).collect();
    Tensor::from_f32(data, Shape::from_dims(&[ROWS, QK]), &Device::cpu()).unwrap()
}

fn quantized_matches_one_qmatmul_per_row<T: GgmlType>(quant: QuantType) {
    let ids = [2_u32, 0, 1, 2, 0];
    let bytes = quantized_stack::<T>();
    let per_weight = bytes.len() / STACK;
    let a = activations();
    let i = a
        .const_u32_like(ids.to_vec(), Shape::from_dims(&[ROWS]))
        .unwrap();
    let words = pack(&bytes);
    let len = words.len();
    let w = a.const_u32_like(words, Shape::from_dims(&[len])).unwrap();
    let out = a.indexed_qmatmul(&i, &w, quant, STACK, QK, QN).unwrap();
    assert_eq!(out.shape().dims(), [ROWS, QN]);
    let got = out.realize_f32();

    let rows = a.realize_f32();
    let mut per_id = Vec::new();
    for (r, &id) in ids.iter().enumerate() {
        let x = Tensor::from_f32(
            rows[r * QK..(r + 1) * QK].to_vec(),
            Shape::from_dims(&[1, QK]),
            &Device::cpu(),
        )
        .unwrap();
        let words = pack(&bytes[id as usize * per_weight..][..per_weight]);
        let len = words.len();
        let one = x.const_u32_like(words, Shape::from_dims(&[len])).unwrap();
        per_id.extend(x.qmatmul(&one, quant, QK, QN).unwrap().realize_f32());
    }
    assert_eq!(got, per_id);
}

#[test]
fn a_q4_k_stack_matches_one_qmatmul_per_row() {
    quantized_matches_one_qmatmul_per_row::<BlockQ4K>(QuantType::Q4_K_M);
}

#[test]
fn a_q6_k_stack_matches_one_qmatmul_per_row() {
    quantized_matches_one_qmatmul_per_row::<BlockQ6K>(QuantType::Q6K);
}

#[test]
fn a_quantized_id_outside_the_stack_is_an_error() {
    let a = activations();
    let i = a
        .const_u32_like(vec![0, 1, STACK as u32, 0, 1], Shape::from_dims(&[ROWS]))
        .unwrap();
    let words = pack(&quantized_stack::<BlockQ4K>());
    let len = words.len();
    let w = a.const_u32_like(words, Shape::from_dims(&[len])).unwrap();
    let out = a
        .indexed_qmatmul(&i, &w, QuantType::Q4_K_M, STACK, QK, QN)
        .unwrap();
    let t = out.graph_tensor();
    let graph = t.graph().clone();
    let error = realize_one_as::<f32>(&graph, t.id(), &Device::cpu()).unwrap_err();
    assert!(error.to_string().contains("of a stack of 3"), "{error}");
}

#[test]
fn a_quantized_stack_of_the_wrong_size_or_format_is_rejected_when_built() {
    let a = activations();
    let i = a
        .const_u32_like(vec![0; ROWS], Shape::from_dims(&[ROWS]))
        .unwrap();
    let words = pack(&quantized_stack::<BlockQ4K>());
    let len = words.len();
    let w = a.const_u32_like(words, Shape::from_dims(&[len])).unwrap();
    let build = |quant, stack, k, n| a.indexed_qmatmul(&i, &w, quant, stack, k, n);
    assert!(build(QuantType::Q4_K_M, STACK, QK, QN).is_ok());
    assert!(build(QuantType::Q4_K_M, STACK + 1, QK, QN).is_err());
    assert!(build(QuantType::Q4_K_M, STACK, QK, QN + 1).is_err());
    assert!(build(QuantType::Q4_0, STACK, QK, QN).is_err());
}

// BF16 stacks (row 181, step 2): each weight is `[n, k]`, as a checkpoint stores
// an expert. Odd extents, so the stack is not a whole number of `u32`s.
const BK: usize = 5;
const BN: usize = 3;

fn bf16_weights() -> Vec<half::bf16> {
    (0..STACK * BN * BK)
        .map(|i| half::bf16::from_f32(((i * 11 + 5) % 29) as f32 * 0.125 - 1.5))
        .collect()
}

fn bf16_operands(ids: &[u32]) -> (Tensor, Tensor, Tensor) {
    let a = Tensor::from_f32(
        values(ROWS * BK, 0.25),
        Shape::from_dims(&[ROWS, BK]),
        &Device::cpu(),
    )
    .unwrap();
    let ids = a
        .const_u32_like(ids.to_vec(), Shape::from_dims(&[ids.len()]))
        .unwrap();
    let words = pack(bytemuck::cast_slice(&bf16_weights()));
    let len = words.len();
    let w = a.const_u32_like(words, Shape::from_dims(&[len])).unwrap();
    (a, ids, w)
}

#[test]
fn a_bf16_stack_multiplies_each_row_by_the_weight_its_id_names() {
    let ids = [2_u32, 0, 1, 2, 0];
    let (a, i, w) = bf16_operands(&ids);
    let out = a.indexed_bf16_matmul(&i, &w, STACK, BK, BN).unwrap();
    assert_eq!(out.shape().dims(), [ROWS, BN]);

    let (x, weights) = (values(ROWS * BK, 0.25), bf16_weights());
    let mut want = vec![0.0_f32; ROWS * BN];
    for r in 0..ROWS {
        for n in 0..BN {
            let row = (ids[r] as usize * BN + n) * BK;
            for k in 0..BK {
                want[r * BN + n] += x[r * BK + k] * weights[row + k].to_f32();
            }
        }
    }
    assert_eq!(out.realize_f32(), want);
}

#[test]
fn a_bf16_id_outside_the_stack_is_an_error() {
    let (a, i, w) = bf16_operands(&[0, 1, STACK as u32, 0, 1]);
    let out = a.indexed_bf16_matmul(&i, &w, STACK, BK, BN).unwrap();
    let t = out.graph_tensor();
    let graph = t.graph().clone();
    let error = realize_one_as::<f32>(&graph, t.id(), &Device::cpu()).unwrap_err();
    assert!(error.to_string().contains("of a stack of 3"), "{error}");
}

#[test]
fn a_bf16_stack_of_the_wrong_size_is_rejected_when_built() {
    let (a, i, w) = bf16_operands(&[0; ROWS]);
    let build = |stack, k, n| a.indexed_bf16_matmul(&i, &w, stack, k, n);
    assert!(build(STACK, BK, BN).is_ok());
    assert!(build(STACK + 1, BK, BN).is_err());
    assert!(build(STACK, BK + 1, BN).is_err());
    assert!(build(STACK, BK, BN + 1).is_err());
}
