// SPDX-License-Identifier: MIT OR Apache-2.0
// HOSTED-CI NOTE: this test needs a live Vulkan adapter, so the hosted `rust-ci.yml` test steps skip it BY NAME
// (`--skip` list); a rename of any test here MUST be mirrored there. The GPU runner (`device-tests.yml`) runs it.
//! KNOWN DIVERGENCE (GAP-415): the shipped Vulkan f32 `index_select` CLAMPS an out-of-range index to the
//! last row instead of the typed decline KISS-OPS-6.11-0015 asks for. This pins today's behaviour on every
//! non-CPU adapter, so the change that adds the decline must rewrite this test.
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

/// `index_select` along dim 0 of a 4x3 f32 matrix holding 1..=12.
fn select_rows(be: &Arc<VulkanBackend>, ids: &[u32]) -> Vec<f32> {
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
    )
    .expect("index_select dispatch");
    let bytes = match &out.read().unwrap().inner {
        BackendStorage::Vulkan(v) => be.download_bytes(v).expect("d2h"),
        _ => panic!("not on Vulkan"),
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn vulkan_index_select_f32_oob_clamps_known_divergence() {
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
        // The in-range lane reads row 0; both out-of-range lanes read row 3, the last.
        assert_eq!(
            select_rows(&be, &[0, 4, u32::MAX]),
            [1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 10.0, 11.0, 12.0],
            "{name}"
        );
        println!("OOBPIN adapter {name:?}: clamps");
        ran += 1;
    }
    assert!(
        ran > 0,
        "no non-CPU Vulkan adapter found (GAP-157: absence is a failure, not a pass)"
    );
}
