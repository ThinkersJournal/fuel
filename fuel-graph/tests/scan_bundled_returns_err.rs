// SPDX-License-Identifier: MIT OR Apache-2.0
//! The bundled scan builders return `Result`, so a wrong dtype or shape is an
//! `Err`, not a panic (GAP-309).

use std::sync::Arc;

use fuel_backend_contract::DynBackendDevice;
use fuel_graph::NodeHandle;

/// Zeros on `base`'s graph.
fn f32s(base: &NodeHandle, dims: &[usize]) -> NodeHandle {
    let n: usize = dims.iter().product();
    base.const_f32_like(vec![0.0f32; n], dims.to_vec()).unwrap()
}

fn root(dims: &[usize]) -> NodeHandle {
    let d: Arc<dyn DynBackendDevice> = Arc::new(fuel_cpu_backend::dyn_impl::CpuBackendDevice);
    let n: usize = dims.iter().product();
    NodeHandle::from_f32(vec![0.0f32; n], dims.to_vec(), &d).unwrap()
}

fn assert_err<T>(r: Result<T, fuel_ir::Error>, needle: &str) {
    let e = r.err().expect("expected an Err").to_string();
    assert!(e.contains(needle), "{needle:?} not in {e:?}");
}

#[test]
fn selective_scan_bundled_rejects_bad_dtype_and_shapes() {
    let (b, l, n, s) = (1, 3, 2, 4);
    let u = root(&[b, l, n]);
    let good = f32s(&u, &[b, l, n]);
    let a = f32s(&u, &[n, s]);
    let bc = f32s(&u, &[b, l, s]);
    let int = u
        .const_u32_like(vec![0u32; b * l * n], vec![b, l, n])
        .unwrap();

    u.selective_scan_bundled(&good, &a, &bc, &bc, false)
        .unwrap();
    assert_err(
        int.selective_scan_bundled(&good, &a, &bc, &bc, false),
        "u must be",
    );
    assert_err(
        u.selective_scan_bundled(&int, &a, &bc, &bc, false),
        "delta dtype",
    );
    let flat = f32s(&u, &[l, n]);
    assert_err(
        flat.selective_scan_bundled(&flat, &a, &bc, &bc, false),
        "rank 3",
    );
    assert_err(
        u.selective_scan_bundled(&flat, &a, &bc, &bc, false),
        "must match u",
    );
    assert_err(
        u.selective_scan_bundled(&good, &flat, &bc, &bc, false),
        "a's first dim",
    );
    let rank3 = f32s(&u, &[1, n, s]);
    assert_err(
        u.selective_scan_bundled(&good, &rank3, &bc, &bc, false),
        "a must be rank 2",
    );
    assert_err(
        u.selective_scan_bundled(&good, &a, &good, &bc, false),
        "b [",
    );
    assert_err(
        u.selective_scan_bundled(&good, &a, &bc, &good, false),
        "c [",
    );
}

#[test]
fn ssd_chunk_scan_bundled_rejects_bad_dtype_and_shapes() {
    let (b, l, h, n, s) = (1, 4, 2, 3, 5);
    let x = root(&[b, l, h, n]);
    let dt = f32s(&x, &[b, l, h]);
    let a = f32s(&x, &[h]);
    let bc = f32s(&x, &[b, l, h, s]);
    let int = x
        .const_u32_like(vec![0u32; b * l * h * n], vec![b, l, h, n])
        .unwrap();

    x.ssd_chunk_scan_bundled(&dt, &a, &bc, &bc, 2).unwrap();
    assert_err(
        int.ssd_chunk_scan_bundled(&dt, &a, &bc, &bc, 2),
        "x must be",
    );
    assert_err(x.ssd_chunk_scan_bundled(&int, &a, &bc, &bc, 2), "dt dtype");
    assert_err(dt.ssd_chunk_scan_bundled(&dt, &a, &bc, &bc, 2), "rank 4");
    assert_err(
        x.ssd_chunk_scan_bundled(&a, &a, &bc, &bc, 2),
        "must be [batch",
    );
    assert_err(x.ssd_chunk_scan_bundled(&dt, &dt, &bc, &bc, 2), "a [");
    assert_err(
        x.ssd_chunk_scan_bundled(&dt, &a, &dt, &bc, 2),
        "b must be rank 4",
    );
    let wrong = f32s(&x, &[b, l + 1, h, s]);
    assert_err(x.ssd_chunk_scan_bundled(&dt, &a, &wrong, &bc, 2), "b [");
    assert_err(x.ssd_chunk_scan_bundled(&dt, &a, &bc, &wrong, 2), "c [");
}
