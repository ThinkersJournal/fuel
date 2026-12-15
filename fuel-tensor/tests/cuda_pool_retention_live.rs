// SPDX-License-Identifier: MIT OR Apache-2.0
//! How much of the CUDA default memory pool stays reserved after a realize.
//!
//! `CudaDevice::new_with_stream` raises the pool's release threshold to `u64::MAX`, so the pool
//! keeps every freed block. This test realizes the same elementwise chain several times on one
//! device and prints the pool's `used` and `reserved` bytes after each realize, then after
//! `trim_to(0)`. It is a measurement: the only asserts are that a realize returns finite values
//! and that `used` falls back below `reserved` once nothing is live.
//!
//! ```text
//! pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-tensor --features cuda \
//!   --test cuda_pool_retention_live -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(feature = "cuda")]

use fuel_cuda_backend::CudaDevice;

use fuel_ir::{DeviceLocation, Shape};
use fuel_tensor::lazy::Tensor;

const N: usize = 1 << 22;

fn chain(len: usize, loc: DeviceLocation) -> Tensor {
    let mut x = Tensor::from_f32(
        vec![1.0; N],
        Shape::from_dims(&[N]),
        &fuel_tensor::Device::cpu(),
    )
    .unwrap();
    for _ in 0..len {
        let m = x.mul_scalar(0.9999);
        let a = m.add_scalar(0.0001);
        let r = a.relu();
        for t in [&m, &a, &r] {
            let gt = t.graph_tensor();
            gt.graph().write().unwrap().set_placement(gt.id(), loc);
        }
        x = r;
    }
    x
}

#[test]
#[ignore = "requires a live CUDA device"]
fn the_pool_keeps_what_a_realize_freed() {
    let cuda = CudaDevice::new(0).expect("a CUDA device");
    let device = baracuda_driver::Device::get(0).unwrap();
    let pool = baracuda_driver::mempool::default_pool(cuda.context_ref(), &device).unwrap();
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    let loc = DeviceLocation::Cuda { gpu_id: 0 };
    println!(
        "release_threshold={} (u64::MAX={})",
        pool.release_threshold().unwrap(),
        u64::MAX
    );
    // A finite threshold: the driver gives back what is above it at each sync.
    if let Ok(v) = std::env::var("POOL_THRESHOLD_MIB") {
        let bytes = v.parse::<u64>().unwrap() * 1024 * 1024;
        pool.set_release_threshold(bytes).unwrap();
        println!("release_threshold set to {v} MiB");
    }
    for len in [32usize, 64, 128, 128] {
        let out = chain(len, loc).realize_f32_cuda(&cuda);
        assert!(out[0].is_finite());
        let (used, reserved) = (pool.used_bytes().unwrap(), pool.reserved_bytes().unwrap());
        println!(
            "chain len {len:>3}: used {:>8.1} MiB  reserved {:>8.1} MiB",
            mib(used),
            mib(reserved)
        );
        assert!(used <= reserved);
    }
    // Frees are stream-ordered: a block returns to the pool's free list once the stream has
    // passed its free, and only a free block can be trimmed.
    cuda.stream().synchronize().unwrap();
    println!(
        "after sync:       used {:.1} MiB  reserved {:.1} MiB",
        mib(pool.used_bytes().unwrap()),
        mib(pool.reserved_bytes().unwrap())
    );
    pool.trim_to(0).unwrap();
    println!(
        "after trim_to(0): used {:.1} MiB  reserved {:.1} MiB",
        mib(pool.used_bytes().unwrap()),
        mib(pool.reserved_bytes().unwrap())
    );
}
