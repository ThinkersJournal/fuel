// SPDX-License-Identifier: MIT OR Apache-2.0
//! GAP-427: a prefill run attends as one row of `n` queries. On a GPU that graph holds nodes a
//! one-query decode step never builds, so it is compared with the row-per-token form on the card.
//!
//! Run: `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-tensor --features cuda,vulkan
//! --test paged_one_row_prefill_live -- --test-threads=1`.

#![cfg(any(feature = "cuda", feature = "vulkan"))]

use std::sync::Arc;

use fuel_dispatch::pipelined::StorageCache;
use fuel_ir::{DType, Shape};
use fuel_kv_pool::KvGeometry;
use fuel_tensor::Device;
use fuel_tensor::kv_block_pool_device::DeviceKvPool;
use fuel_tensor::lazy::Tensor;

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            (s >> 16) as f32 / 65535.0 - 0.5
        })
        .collect()
}

/// Attention of a run of 7 tokens after 3 resident ones, in blocks of 4.
fn run_arm(device: &Device, one_row: bool) -> Vec<f32> {
    let (hq, hkv, d, block_size) = (4usize, 2usize, 8usize, 4usize);
    let (resident, n) = (3usize, 7usize);
    let geometry = KvGeometry {
        n_layers: 1,
        num_blocks: 8,
        block_size,
        n_kv_heads: hkv,
        head_dim: d,
        elem_size: 4,
    };
    let mut pool = DeviceKvPool::new(geometry, DType::F32, device).expect("pool");
    let session = pool.core_mut().open();
    pool.reserve_run("test", session, resident)
        .expect("resident");
    let run = pool.reserve_run("test", session, n).expect("run");
    let pt = if one_row {
        run.pt.last_row()
    } else {
        run.pt.clone()
    };

    let q = Tensor::from_f32(
        values(n * hq * d, 1),
        Shape::from_dims(&[n, hq, 1, d]),
        device,
    )
    .expect("q");
    let kv = |seed| {
        q.const_f32_like(values(n * hkv * d, seed), Shape::from_dims(&[n, hkv, 1, d]))
            .expect("kv")
    };
    let kc = q.const_placeholder_like(pool.pool_shape().clone(), DType::F32);
    let vc = q.const_placeholder_like(pool.pool_shape().clone(), DType::F32);
    let bt = q
        .const_u32_like(pt.block_table.clone(), pt.block_table_shape())
        .expect("block table");
    let cl = q
        .const_u32_like(pt.context_lens.clone(), pt.context_lens_shape())
        .expect("context lens");
    let scale = 1.0f32 / (d as f32).sqrt();
    let out = pool
        .build_decode_attn_batched(&kc, &vc, &q, &kv(2), &kv(3), &bt, &cl, &run.writes, scale)
        .expect("attention");
    let mut cache = StorageCache::new();
    cache.insert(
        kc.graph_tensor().id(),
        Arc::clone(pool.k_pool(0).expect("k pool")),
    );
    cache.insert(
        vc.graph_tensor().id(),
        Arc::clone(pool.v_pool(0).expect("v pool")),
    );
    fuel_tensor::pipelined_bridge::realize_one_as_with_initial::<f32>(
        out.graph_tensor().graph(),
        out.graph_tensor().id(),
        device,
        cache,
    )
    .expect("realize")
}

fn assert_arms_agree(device: &Device) {
    let per_token = run_arm(device, false);
    let one_row = run_arm(device, true);
    assert_eq!(per_token.len(), one_row.len());
    for (i, (a, b)) in per_token.iter().zip(&one_row).enumerate() {
        assert!((a - b).abs() < 1e-5, "element {i}: {a} vs {b}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_one_row_prefill_matches_a_row_per_token() {
    fuel_test_support::require_gpu_run_lock();
    let cuda = fuel_cuda_backend::CudaDevice::new(0).expect("cuda device");
    assert_arms_agree(&cuda.into());
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_one_row_prefill_matches_a_row_per_token() {
    fuel_test_support::require_gpu_run_lock();
    let device = fuel_tensor::vulkan_backend::new_device().expect("vulkan device");
    assert_arms_agree(&device);
}
