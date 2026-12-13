// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tensors built from host data on a Vulkan device (ROADMAP row 185). Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-vulkan-backend
//! --test host_upload_live`.

use std::sync::Arc;

use fuel_tensor::lazy::Tensor;
use fuel_tensor::vulkan_backend::{as_device, new_device};

#[test]
fn vulkan_host_upload_from_a_borrowed_and_a_kept_array() {
    fuel_test_support::require_gpu_run_lock();
    let dev = new_device().expect("a Vulkan device");
    let backend = as_device(&dev).expect("a Vulkan backend");
    let data: [f32; 4] = [1.0, -2.5, 3.0, 4.25];
    let doubled = [2.0, -5.0, 6.0, 8.5];

    let t = Tensor::from_f32(&data[..], (2, 2), &dev).expect("copied host data");
    assert_eq!(t.add(&t).unwrap().realize_f32_vulkan(&backend), doubled);
    assert_eq!(t.realize_f32_vulkan(&backend), data);

    // The caller keeps the array, so the constant reads it instead of copying it.
    let kept: Arc<[f32]> = data.to_vec().into();
    let t = Tensor::from_f32(Arc::clone(&kept), (2, 2), &dev).expect("shared host data");
    assert_eq!(t.add(&t).unwrap().realize_f32_vulkan(&backend), doubled);
}

#[test]
fn vulkan_host_upload_of_u32_ids() {
    fuel_test_support::require_gpu_run_lock();
    let dev = new_device().expect("a Vulkan device");
    let backend = as_device(&dev).expect("a Vulkan backend");
    let table = Tensor::from_f32(vec![10.0f32, 20.0, 30.0], 3, &dev).expect("f32 host data");
    let ids = Tensor::from_u32_on(table.graph_handle(), vec![2u32, 0, 2], 3, &dev)
        .expect("u32 host data");
    let picked = table.index_select(0, &ids).expect("index_select");
    assert_eq!(picked.realize_f32_vulkan(&backend), [30.0, 10.0, 30.0]);
}
