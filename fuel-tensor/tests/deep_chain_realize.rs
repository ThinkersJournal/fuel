// SPDX-License-Identifier: MIT OR Apache-2.0
//! A long elementwise chain must realize on an ordinary thread stack.
//!
//! A 256-stage chain of three ops each (768 nodes) is the shape pinned here, realized on the CPU
//! on a thread with the default 2 MiB test stack, at depths well past it. The conv-epilogue region
//! cap bounds the walk's depth and cost, which is what lets these chains realize.

use fuel_ir::Shape;
use fuel_tensor::lazy::Tensor;

fn chain(len: usize) -> Tensor {
    let mut x = Tensor::from_f32(
        vec![1.0; 4],
        Shape::from_dims(&[4]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap();
    for _ in 0..len {
        x = x.mul_scalar(1.0).add_scalar(0.0).relu();
    }
    x
}

fn on_small_stack(len: usize) -> Vec<f32> {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || chain(len).realize_f32())
        .unwrap()
        .join()
        .unwrap_or_else(|_| panic!("a {len}-stage chain did not realize on a 2 MiB stack"))
}

#[test]
fn a_shallow_chain_realizes_on_a_two_mib_stack() {
    assert_eq!(
        on_small_stack(32),
        vec![1.0; 4],
        "control: the harness works"
    );
}

#[test]
fn a_256_stage_chain_realizes_on_a_two_mib_stack() {
    assert_eq!(on_small_stack(256), vec![1.0; 4]);
}

#[test]
fn a_4096_stage_chain_realizes_on_a_two_mib_stack() {
    assert_eq!(on_small_stack(4096), vec![1.0; 4]);
}
