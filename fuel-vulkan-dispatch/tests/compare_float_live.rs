// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Vulkan f16, bf16 and f64 comparisons against Rust's own operators, on
//! NaN, signed zero, subnormals, infinities and an odd length. Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-vulkan-dispatch
//! --test compare_float_live`.

use fuel_ir::DType;
use fuel_vulkan_backend::VulkanBackend;
use std::sync::Arc;

type Op = fn(f64, f64) -> bool;

/// Every ordered pair of `values`, compared on the device and on the host. The
/// host side widens to f64, which keeps order, equality and NaN.
fn check(dtype: DType, width: usize, values: &[u64], to_f64: fn(u64) -> f64) {
    let backend = Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let (mut a, mut b, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
    for &x in values {
        for &y in values {
            a.extend_from_slice(&x.to_le_bytes()[..width]);
            b.extend_from_slice(&y.to_le_bytes()[..width]);
            pairs.push((to_f64(x), to_f64(y)));
        }
    }
    assert_eq!(pairs.len() % 4, 1, "the last mask word is partial");
    let ops: [Op; 6] = [
        |x, y| x == y,
        |x, y| x != y,
        |x, y| x < y,
        |x, y| x <= y,
        |x, y| x > y,
        |x, y| x >= y,
    ];
    let av = backend.upload_bytes_handle(&a).unwrap();
    let bv = backend.upload_bytes_handle(&b).unwrap();
    for (op_id, op) in ops.iter().enumerate() {
        let mut out = backend.alloc_bytes_handle(pairs.len()).unwrap();
        backend
            .compare_float_bytes(dtype, op_id as u32, "compare_test", &av, &bv, &mut out)
            .unwrap();
        let got = backend.download_bytes(&out).unwrap();
        let want: Vec<u8> = pairs.iter().map(|&(x, y)| u8::from(op(x, y))).collect();
        assert_eq!(got, want, "{dtype:?} op_id {op_id}");
    }
}

#[test]
fn f16_comparisons_match_the_host_operators() {
    fuel_test_support::require_gpu_run_lock();
    // +-0, +-1, +-smallest subnormal, +-inf, +-NaN, +-max, 2.0
    let values = [
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x7e00, 0xfc01, 0x7bff,
        0xfbff, 0x4000,
    ];
    check(DType::F16, 2, &values, |u| {
        half::f16::from_bits(u as u16).to_f64()
    });
}

#[test]
fn bf16_comparisons_match_the_host_operators() {
    fuel_test_support::require_gpu_run_lock();
    let values = [
        0x0000, 0x8000, 0x3f80, 0xbf80, 0x0001, 0x8001, 0x7f80, 0xff80, 0x7fc0, 0xff81, 0x7f7f,
        0xff7f, 0x4000,
    ];
    check(DType::BF16, 2, &values, |u| {
        half::bf16::from_bits(u as u16).to_f64()
    });
}

#[test]
fn f64_comparisons_match_the_host_operators() {
    fuel_test_support::require_gpu_run_lock();
    // The last three differ from 1.0 / infinity only in the low word.
    let values = [
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        1.0_f64.to_bits(),
        (-1.0_f64).to_bits(),
        1,
        0x8000_0000_0000_0001,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::NAN.to_bits(),
        f64::MAX.to_bits(),
        1.0_f64.to_bits() + 1,
        (-1.0_f64).to_bits() + 1,
        f64::INFINITY.to_bits() + 1,
    ];
    check(DType::F64, 8, &values, f64::from_bits);
}
