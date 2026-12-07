// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 172 item 4: a matmul over a caller-stated split of K, composed from
//! slice, matmul and add. The count is the caller's; a count that does not
//! divide K is refused at build time.

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;

fn t(v: Vec<f32>, dims: &[usize]) -> Tensor {
    Tensor::from_f32(v, Shape::from_dims(dims), &fuel_tensor::Device::cpu()).unwrap()
}

// Built on `like`'s graph: operands of one matmul must share a graph.
fn t_on(like: &Tensor, v: Vec<f32>, dims: &[usize]) -> Tensor {
    Tensor::from_f32_on(
        like.graph(),
        v,
        Shape::from_dims(dims),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap()
}

// Small integers: every partial sum is exact, so every split must agree bit for bit.
fn operands() -> (Tensor, Tensor, usize, usize, usize) {
    let (m, k, n) = (3, 12, 4);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
    let a = t(a, &[m, k]);
    let b = t_on(&a, b, &[k, n]);
    (a, b, m, k, n)
}

#[test]
fn every_dividing_split_matches_the_unsplit_product() {
    let (a, b, ..) = operands();
    let want = a.matmul(&b).unwrap().realize_f32();
    for s in [1usize, 2, 3, 4, 6, 12] {
        let got = a.matmul_k_split(&b, s).unwrap().realize_f32();
        assert_eq!(got, want, "k_slices={s}");
    }
}

#[test]
fn the_stated_split_is_the_one_that_is_summed() {
    // [1e8, 1, -1e8, 1] . [1, 1, 1, 1]: unsplit f32 sum gives 1.0 here, two
    // slices give 0.0 (1e8 + 1 rounds to 1e8 in the first slice).
    let a = t(vec![1e8, 1.0, -1e8, 1.0], &[1, 4]);
    let b = t_on(&a, vec![1.0; 4], &[4, 1]);
    let one = a.matmul_k_split(&b, 1).unwrap().realize_f32();
    let two = a.matmul_k_split(&b, 2).unwrap().realize_f32();
    assert_eq!(one, vec![1.0]);
    assert_eq!(two, vec![0.0]);
}

#[test]
fn a_split_that_does_not_divide_k_is_refused_at_build() {
    let (a, b, ..) = operands();
    for s in [0usize, 5, 7, 13] {
        let e = a.matmul_k_split(&b, s).unwrap_err();
        assert!(format!("{e}").contains("k_slices"), "k_slices={s}: {e}");
    }
}
