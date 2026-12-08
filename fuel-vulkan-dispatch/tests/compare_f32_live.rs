// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Vulkan f32 comparisons against Rust's own operators, on the values where
//! a shader can differ: NaN, signed zero, subnormals, infinities, and a length
//! that is not a multiple of four. Run with
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-vulkan-dispatch
//! --test compare_f32_live`.

use fuel_vulkan_backend::VulkanBackend;

type Op = fn(f32, f32) -> bool;

#[test]
fn f32_comparisons_match_the_host_operators() {
    fuel_test_support::require_gpu_run_lock();
    let backend = std::sync::Arc::new(VulkanBackend::new().expect("a Vulkan device"));
    let tiny = f32::from_bits(1);
    let specials = [
        0.0_f32,
        -0.0,
        1.0,
        -1.0,
        tiny,
        -tiny,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::MAX,
        f32::MIN,
    ];
    let mut a = Vec::new();
    let mut b = Vec::new();
    for &x in &specials {
        for &y in &specials {
            a.push(x);
            b.push(y);
        }
    }
    assert_eq!(a.len() % 4, 1, "the last word is partial");
    let ops: [Op; 6] = [
        |x, y| x == y,
        |x, y| x != y,
        |x, y| x < y,
        |x, y| x <= y,
        |x, y| x > y,
        |x, y| x >= y,
    ];
    let av = backend
        .upload_bytes_handle(bytemuck::cast_slice(&a))
        .unwrap();
    let bv = backend
        .upload_bytes_handle(bytemuck::cast_slice(&b))
        .unwrap();
    for (op_id, op) in ops.iter().enumerate() {
        let mut out = backend.alloc_bytes_handle(a.len()).unwrap();
        backend
            .compare_f32_bytes(op_id as u32, "compare_test", &av, &bv, &mut out)
            .unwrap();
        let got = backend.download_bytes(&out).unwrap();
        let want: Vec<u8> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| u8::from(op(x, y)))
            .collect();
        assert_eq!(got, want, "op_id {op_id}");
    }
}
