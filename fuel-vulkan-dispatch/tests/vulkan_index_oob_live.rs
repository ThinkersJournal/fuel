// SPDX-License-Identifier: MIT OR Apache-2.0
// HOSTED-CI NOTE: this test needs a live Vulkan adapter, so the hosted `rust-ci.yml` test steps skip it BY NAME
// (`--skip` list); a rename of any test here MUST be mirrored there. The GPU runner (`device-tests.yml`) runs it.
//! GAP-415: an out-of-range `index_select` / `gather` read through the Vulkan kernels is a typed
//! `InvalidIndex` error, decided before anything is dispatched (KISS-OPS-6.11-0004/-0015). Each case has
//! an in-range control. Runs on every non-CPU adapter and prints which one it used.
//!
//! Gate: `require_gpu_run_lock`; a missing adapter is a FAILURE (GAP-157). Run:
//! `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-vulkan-dispatch --test vulkan_index_oob_live`.

use std::sync::{Arc, RwLock};

use fuel_dispatch::kernel::{KernelBindingTable, OpParams};
use fuel_ir::{DType, Layout, Shape, dispatch::OpKind, probe::BackendId};
use fuel_memory::{BackendStorage, Storage};
use fuel_vulkan_backend::{DeviceSelection, VulkanBackend};
use fuel_vulkan_dispatch::vulkan_dispatch::register_vulkan_kernels;

fn upload(be: &Arc<VulkanBackend>, bytes: &[u8], dtype: DType) -> Arc<RwLock<Storage>> {
    let h = be.upload_bytes_handle(bytes).expect("upload");
    Arc::new(RwLock::new(Storage::new(BackendStorage::Vulkan(h), dtype)))
}

fn expect_declined<T: std::fmt::Debug>(
    got: fuel_ir::Result<T>,
    op: &str,
    index: u32,
    size: usize,
    adapter: &str,
) {
    let text = got
        .expect_err(&format!(
            "{adapter}: {op} index {index} of {size} must be declined"
        ))
        .to_string();
    let want = format!("{op} invalid index {index} with dim size {size}");
    assert!(text.contains(&want), "{adapter}: {text}");
}

/// `index_select` along dim 0 of a 4x3 f32 matrix holding 1..=12.
fn select_rows(be: &Arc<VulkanBackend>, ids: &[u32]) -> fuel_ir::Result<Vec<f32>> {
    let mut table = KernelBindingTable::new();
    register_vulkan_kernels(&mut table);
    let kernel = table.lookup_alternatives(
        OpKind::IndexSelect,
        &[DType::F32, DType::U32, DType::F32],
        BackendId::Vulkan,
    )[0]
    .kernel;
    let src: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    let out = be.alloc_bytes_handle(ids.len() * 3 * 4).expect("alloc");
    let out = Arc::new(RwLock::new(Storage::new(
        BackendStorage::Vulkan(out),
        DType::F32,
    )));
    let layouts = [
        Layout::contiguous(Shape::from_dims(&[4, 3])),
        Layout::contiguous(Shape::from_dims(&[ids.len()])),
        Layout::contiguous(Shape::from_dims(&[ids.len(), 3])),
    ];
    kernel(
        &[
            upload(be, bytemuck::cast_slice(&src), DType::F32),
            upload(be, bytemuck::cast_slice(ids), DType::U32),
        ],
        &mut [Arc::clone(&out)],
        &layouts,
        &OpParams::IndexSelect {
            outer_count: 1,
            source_dim_size: 4,
            n_indices: ids.len(),
            inner_count: 3,
        },
    )?;
    let bytes = match &out.read().unwrap().inner {
        BackendStorage::Vulkan(v) => be.download_bytes(v).expect("d2h"),
        _ => panic!("not on Vulkan"),
    };
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[test]
fn vulkan_index_select_f32_oob_is_declined() {
    fuel_test_support::require_gpu_run_lock();
    let mut ran = 0;
    for (idx, name, kind) in &VulkanBackend::list_devices().expect("list_devices") {
        if kind == "cpu" {
            continue;
        }
        let be = Arc::new(
            VulkanBackend::with_selection(DeviceSelection::Index(*idx))
                .unwrap_or_else(|e| panic!("open adapter {name:?}: {e:?}")),
        );
        assert_eq!(
            select_rows(&be, &[0, 3]).expect("in-range control"),
            [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            "{name}"
        );
        for bad in [4, u32::MAX] {
            expect_declined(select_rows(&be, &[0, bad]), "index_select", bad, 4, name);
        }
        println!("OOB adapter {name:?} index_select F32: declined");
        ran += 1;
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}

/// `index_select` of 4x4 rows (`src` is the matrix's little-endian bytes) for any element width.
fn select_row_bytes(
    be: &Arc<VulkanBackend>,
    dtype: DType,
    src: &[u8],
    ids: &[u32],
) -> fuel_ir::Result<Vec<u8>> {
    let mut table = KernelBindingTable::new();
    register_vulkan_kernels(&mut table);
    let kernel = table.lookup_alternatives(
        OpKind::IndexSelect,
        &[dtype, DType::U32, dtype],
        BackendId::Vulkan,
    )[0]
    .kernel;
    let width = src.len() / 16;
    let out = be.alloc_bytes_handle(ids.len() * 4 * width).expect("alloc");
    let out = Arc::new(RwLock::new(Storage::new(
        BackendStorage::Vulkan(out),
        dtype,
    )));
    let layouts = [
        Layout::contiguous(Shape::from_dims(&[4, 4])),
        Layout::contiguous(Shape::from_dims(&[ids.len()])),
        Layout::contiguous(Shape::from_dims(&[ids.len(), 4])),
    ];
    kernel(
        &[
            upload(be, src, dtype),
            upload(be, bytemuck::cast_slice(ids), DType::U32),
        ],
        &mut [Arc::clone(&out)],
        &layouts,
        &OpParams::IndexSelect {
            outer_count: 1,
            source_dim_size: 4,
            n_indices: ids.len(),
            inner_count: 4,
        },
    )?;
    match &out.read().unwrap().inner {
        BackendStorage::Vulkan(v) => Ok(be.download_bytes(v).expect("d2h")),
        _ => panic!("not on Vulkan"),
    }
}

#[test]
fn vulkan_index_select_half_double_oob_is_declined() {
    fuel_test_support::require_gpu_run_lock();
    let values = (1..=16).map(f64::from);
    let cases: [(DType, Vec<u8>); 3] = [
        (
            DType::F16,
            values
                .clone()
                .flat_map(|v| half::f16::from_f64(v).to_le_bytes())
                .collect(),
        ),
        (
            DType::BF16,
            values
                .clone()
                .flat_map(|v| half::bf16::from_f64(v).to_le_bytes())
                .collect(),
        ),
        (DType::F64, values.flat_map(f64::to_le_bytes).collect()),
    ];
    let mut ran = 0;
    for (idx, name, kind) in &VulkanBackend::list_devices().expect("list_devices") {
        if kind == "cpu" {
            continue;
        }
        let be = Arc::new(
            VulkanBackend::with_selection(DeviceSelection::Index(*idx))
                .unwrap_or_else(|e| panic!("open adapter {name:?}: {e:?}")),
        );
        for (dtype, src) in &cases {
            let row = src.len() / 4;
            let nth = |r: usize| &src[r * row..(r + 1) * row];
            assert_eq!(
                select_row_bytes(&be, *dtype, src, &[0, 3]).expect("in-range control"),
                [nth(0), nth(3)].concat(),
                "{name} {dtype:?}"
            );
            for bad in [4, u32::MAX] {
                let got = select_row_bytes(&be, *dtype, src, &[0, bad]);
                expect_declined(got, "index_select", bad, 4, name);
            }
            println!("OOB adapter {name:?} index_select {dtype:?}: declined");
            ran += 1;
        }
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}

/// `gather` along dim 0 of a source DECLARED as 3 elements inside a buffer of 4, so that index 3 is out
/// of range for the op but inside the allocation.
fn gather4(
    be: &Arc<VulkanBackend>,
    dtype: DType,
    src: &[u8],
    ids: [u32; 4],
) -> fuel_ir::Result<Vec<u8>> {
    let mut table = KernelBindingTable::new();
    register_vulkan_kernels(&mut table);
    let kernel = table.lookup_alternatives(
        OpKind::Gather,
        &[dtype, DType::U32, dtype],
        BackendId::Vulkan,
    )[0]
    .kernel;
    let out = be.alloc_bytes_handle(src.len()).expect("alloc");
    let out = Arc::new(RwLock::new(Storage::new(
        BackendStorage::Vulkan(out),
        dtype,
    )));
    let layouts = [
        Layout::contiguous(Shape::from_dims(&[3])),
        Layout::contiguous(Shape::from_dims(&[4])),
        Layout::contiguous(Shape::from_dims(&[4])),
    ];
    kernel(
        &[
            upload(be, src, dtype),
            upload(be, bytemuck::cast_slice(&ids), DType::U32),
        ],
        &mut [Arc::clone(&out)],
        &layouts,
        &OpParams::Gather {
            source_shape: vec![3],
            output_shape: vec![4],
            dim: 0,
        },
    )?;
    match &out.read().unwrap().inner {
        BackendStorage::Vulkan(v) => Ok(be.download_bytes(v).expect("d2h")),
        _ => panic!("not on Vulkan"),
    }
}

#[test]
fn vulkan_gather_oob_is_declined() {
    fuel_test_support::require_gpu_run_lock();
    let cases: [(DType, Vec<u8>); 4] = [
        (DType::U8, vec![1, 2, 3, 4]),
        (DType::F16, (1..=8).collect()),
        (DType::F32, (1..=16).collect()),
        (DType::F64, (1..=32).collect()),
    ];
    let mut ran = 0;
    for (idx, name, kind) in &VulkanBackend::list_devices().expect("list_devices") {
        if kind == "cpu" {
            continue;
        }
        let be = Arc::new(
            VulkanBackend::with_selection(DeviceSelection::Index(*idx))
                .unwrap_or_else(|e| panic!("open adapter {name:?}: {e:?}")),
        );
        for (dtype, src) in &cases {
            let w = src.len() / 4;
            let nth = |r: usize| &src[r * w..(r + 1) * w];
            assert_eq!(
                gather4(&be, *dtype, src, [2, 0, 1, 2]).expect("in-range control"),
                [nth(2), nth(0), nth(1), nth(2)].concat(),
                "{name} {dtype:?}"
            );
            let got = gather4(&be, *dtype, src, [0, 1, 3, 2]);
            expect_declined(got, "gather", 3, 3, name);
            println!("OOB adapter {name:?} gather {dtype:?}: declined");
            ran += 1;
        }
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}

/// Out-of-range WRITES are skipped (KISS-OPS-6.11-0005): the destination keeps `base` and nothing else
/// is written.
///
/// CONTAINMENT: `out` is a disposable allocation of 4 elements and the op is told the destination holds
/// 3, so index 3, the only out-of-range value used, can reach at most the 4th element of this test's own
/// buffer. That element is a sentinel and must come back unchanged. No larger index is ever dispatched.
#[test]
fn vulkan_index_add_and_scatter_add_skip_an_oob_write() {
    fuel_test_support::require_gpu_run_lock();
    let enc = |dtype: DType, v: &[f64]| -> Vec<u8> {
        match dtype {
            DType::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
            DType::F64 => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
            DType::F16 => v
                .iter()
                .flat_map(|&x| half::f16::from_f64(x).to_le_bytes())
                .collect(),
            _ => v
                .iter()
                .flat_map(|&x| half::bf16::from_f64(x).to_le_bytes())
                .collect(),
        }
    };
    let mut ran = 0;
    for (idx, name, kind) in &VulkanBackend::list_devices().expect("list_devices") {
        if kind == "cpu" {
            continue;
        }
        let be = Arc::new(
            VulkanBackend::with_selection(DeviceSelection::Index(*idx))
                .unwrap_or_else(|e| panic!("open adapter {name:?}: {e:?}")),
        );
        for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
            let up = |b: &[u8]| be.upload_bytes_handle(b).expect("upload");
            let base = up(&enc(dtype, &[1.0, 2.0, 3.0]));
            let src = up(&enc(dtype, &[10.0, 20.0, 30.0, 40.0]));
            let ids = up(bytemuck::cast_slice(&[0u32, 3, 2, 3]));
            let sentinel = enc(dtype, &[0.0, 0.0, 0.0, 7.0]);
            let want = enc(dtype, &[11.0, 2.0, 33.0, 7.0]);
            for op in ["index_add", "scatter_add"] {
                let mut out = up(&sentinel);
                let r = match (op, dtype) {
                    ("index_add", DType::F32) => {
                        be.index_add_f32_bytes(&base, &ids, &src, &mut out, 1, 3, 4, 1)
                    }
                    ("index_add", DType::F64) => {
                        be.index_add_f64_bytes(&base, &ids, &src, &mut out, 1, 3, 4, 1)
                    }
                    ("index_add", DType::F16) => {
                        be.index_add_f16_bytes(&base, &ids, &src, &mut out, 1, 3, 4, 1)
                    }
                    ("index_add", _) => {
                        be.index_add_bf16_bytes(&base, &ids, &src, &mut out, 1, 3, 4, 1)
                    }
                    (_, DType::F32) => {
                        be.scatter_add_f32_bytes(&base, &ids, &src, &mut out, &[3], &[4], 0)
                    }
                    (_, DType::F64) => {
                        be.scatter_add_f64_bytes(&base, &ids, &src, &mut out, &[3], &[4], 0)
                    }
                    (_, DType::F16) => {
                        be.scatter_add_f16_bytes(&base, &ids, &src, &mut out, &[3], &[4], 0)
                    }
                    _ => be.scatter_add_bf16_bytes(&base, &ids, &src, &mut out, &[3], &[4], 0),
                };
                r.unwrap_or_else(|e| panic!("{name} {op} {dtype:?}: {e:?}"));
                assert_eq!(
                    be.download_bytes(&out).expect("d2h"),
                    want,
                    "{name} {op} {dtype:?}"
                );
                println!("OOB adapter {name:?} {op} {dtype:?}: skipped");
                ran += 1;
            }
            // Rank > 1, where the surviving entries are remapped. Each destination is again declared
            // shorter than its allocation, and the sentinels after it must come back unchanged.
            let base = up(&enc(dtype, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
            let ids = up(bytemuck::cast_slice(&[0u32, 3, 2, 3]));
            let mut out = up(&enc(dtype, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 7.0]));
            match dtype {
                DType::F32 => {
                    be.scatter_add_f32_bytes(&base, &ids, &src, &mut out, &[2, 3], &[2, 2], 1)
                }
                DType::F64 => {
                    be.scatter_add_f64_bytes(&base, &ids, &src, &mut out, &[2, 3], &[2, 2], 1)
                }
                DType::F16 => {
                    be.scatter_add_f16_bytes(&base, &ids, &src, &mut out, &[2, 3], &[2, 2], 1)
                }
                _ => be.scatter_add_bf16_bytes(&base, &ids, &src, &mut out, &[2, 3], &[2, 2], 1),
            }
            .unwrap_or_else(|e| panic!("{name} scatter_add rank 2 {dtype:?}: {e:?}"));
            assert_eq!(
                be.download_bytes(&out).expect("d2h"),
                enc(dtype, &[11.0, 2.0, 3.0, 4.0, 5.0, 36.0, 7.0, 7.0]),
                "{name} scatter_add rank 2 {dtype:?}"
            );
            // index_add with outer 2, inner 2: index 3 of 3 would land at elements 12 and 13 of 14.
            let twelve: Vec<f64> = (1..=12).map(f64::from).collect();
            let base = up(&enc(dtype, &twelve));
            let src8 = up(&enc(
                dtype,
                &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            ));
            for (ids, want) in [
                (
                    [3u32, 1],
                    [
                        1.0, 2.0, 33.0, 44.0, 5.0, 6.0, 7.0, 8.0, 79.0, 90.0, 11.0, 12.0,
                    ],
                ),
                (
                    [3u32, 3],
                    [
                        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                    ],
                ),
            ] {
                let ids_buf = up(bytemuck::cast_slice(&ids));
                let mut out = up(&enc(
                    dtype,
                    &[0.0; 12]
                        .iter()
                        .copied()
                        .chain([7.0, 7.0])
                        .collect::<Vec<_>>(),
                ));
                match dtype {
                    DType::F32 => {
                        be.index_add_f32_bytes(&base, &ids_buf, &src8, &mut out, 2, 3, 2, 2)
                    }
                    DType::F64 => {
                        be.index_add_f64_bytes(&base, &ids_buf, &src8, &mut out, 2, 3, 2, 2)
                    }
                    DType::F16 => {
                        be.index_add_f16_bytes(&base, &ids_buf, &src8, &mut out, 2, 3, 2, 2)
                    }
                    _ => be.index_add_bf16_bytes(&base, &ids_buf, &src8, &mut out, 2, 3, 2, 2),
                }
                .unwrap_or_else(|e| panic!("{name} index_add {ids:?} {dtype:?}: {e:?}"));
                assert_eq!(
                    be.download_bytes(&out).expect("d2h"),
                    enc(dtype, &[want.as_slice(), &[7.0, 7.0]].concat()),
                    "{name} index_add {ids:?} {dtype:?}"
                );
            }
        }
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}

/// The backend methods themselves decline an out-of-range READ, so calling them without the dispatch
/// table behaves the same. `gather` uses a source declared as 3 elements inside an allocation of 4.
#[test]
fn vulkan_backend_read_methods_decline_oob() {
    fuel_test_support::require_gpu_run_lock();
    let mut ran = 0;
    for (idx, name, kind) in &VulkanBackend::list_devices().expect("list_devices") {
        if kind == "cpu" {
            continue;
        }
        let be = Arc::new(
            VulkanBackend::with_selection(DeviceSelection::Index(*idx))
                .unwrap_or_else(|e| panic!("open adapter {name:?}: {e:?}")),
        );
        let up = |b: &[u8]| be.upload_bytes_handle(b).expect("upload");
        let src = up(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0, 4.0]));
        let ids = up(bytemuck::cast_slice(&[0u32, 1, 3, 2]));
        let out = || be.alloc_bytes_handle(32).expect("alloc");
        expect_declined(
            be.gather_bytes(&src, &ids, &mut out(), &[3], &[4], 0, 4),
            "gather",
            3,
            3,
            name,
        );
        expect_declined(
            be.index_select_f32_bytes(&src, &ids, &mut out(), 1, 3, 4, 1),
            "index_select",
            3,
            3,
            name,
        );
        let half = up(&[0u8; 12]);
        expect_declined(
            be.index_select_f16_bytes(&half, &ids, &mut out(), 1, 3, 4, 1),
            "index_select",
            3,
            3,
            name,
        );
        expect_declined(
            be.index_select_bf16_bytes(&half, &ids, &mut out(), 1, 3, 4, 2),
            "index_select",
            3,
            3,
            name,
        );
        let double = up(&[0u8; 32]);
        expect_declined(
            be.index_select_f64_bytes(&double, &ids, &mut out(), 1, 3, 4, 1),
            "index_select",
            3,
            3,
            name,
        );
        println!("OOB adapter {name:?} backend reads: declined");
        ran += 1;
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}
