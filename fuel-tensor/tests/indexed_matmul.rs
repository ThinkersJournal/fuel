// SPDX-License-Identifier: MIT OR Apache-2.0
//! IndexedMatMul (ROADMAP row 180): `out[r] = a[r] @ w[ids[r]]`.

use fuel_ir::Shape;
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
