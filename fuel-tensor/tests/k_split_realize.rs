// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 172 item 4, end to end: a skinny product with a long contracted axis is offered the
//! sliced contraction by the production optimize path, the arm wins its branch, and the
//! realized values stay within a few epsilon of the unsplit matmul. A product outside the
//! measured region is left alone.

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;

fn fill(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(12_345);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// `neg(a @ b)`: the `neg` is the matmul's one consumer, where the two arms reconverge.
fn product(m: usize, n: usize, k: usize) -> (Tensor, Vec<f32>, Vec<f32>) {
    let (av, bv) = (fill(m * k, 1), fill(k * n, 2));
    let a = Tensor::from_f32(
        av.clone(),
        Shape::from_dims(&[m, k]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap();
    let b = a
        .const_f32_like(bv.clone(), Shape::from_dims(&[k, n]))
        .unwrap();
    (a.matmul(&b).unwrap().neg(), av, bv)
}

/// Worst `|got - want|` over the sum of absolute products, in units of f32 epsilon.
fn worst_eps(
    got: &[f32],
    want: &[f32],
    av: &[f32],
    bv: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..m {
        for j in 0..n {
            let scale: f64 = (0..k)
                .map(|t| (av[i * k + t] as f64 * bv[t * n + j] as f64).abs())
                .sum();
            let d = (got[i * n + j] as f64 - want[i * n + j] as f64).abs();
            worst = worst.max(d / scale / f32::EPSILON as f64);
        }
    }
    worst
}

#[test]
fn an_offered_product_runs_the_sliced_arm_and_matches_the_unsplit_values() {
    let (m, n, k) = (4usize, 64usize, 8192usize);
    let (t, av, bv) = product(m, n, k);
    let before = fuel_dispatch::variant_bake::variant_bakes_thread_local();
    let got = t.realize_f32();
    let baked = fuel_dispatch::variant_bake::variant_bakes_thread_local() - before;
    let want = t.realize_f32_reference();
    assert_eq!(baked, 1, "the sliced arm won its branch");
    let worst = worst_eps(&got, &want, &av, &bv, m, n, k);
    assert!(worst <= 8.0, "worst difference {worst} eps");
}

#[test]
fn a_product_outside_the_measured_region_is_left_unsplit() {
    // 512 x 512 x 512 measured 0.12x split; 64 x 64 x 64 is under the work floor.
    for (m, n, k) in [(512usize, 512usize, 512usize), (8, 8, 64)] {
        let (t, _, _) = product(m, n, k);
        let before = fuel_dispatch::variant_bake::variant_bakes_thread_local();
        let got = t.realize_f32();
        let baked = fuel_dispatch::variant_bake::variant_bakes_thread_local() - before;
        assert_eq!(baked, 0, "({m}, {n}, {k}) gets no sliced arm");
        assert_eq!(got, t.realize_f32_reference(), "({m}, {n}, {k})");
    }
}
