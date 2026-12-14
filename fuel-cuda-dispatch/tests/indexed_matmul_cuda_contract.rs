// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-side check of the CUDA IndexedMatMul contract (ROADMAP row 181). The registration is
//! `cuda`-gated, so no CI leg builds it; this imports the same contract text through the real
//! importer with a stub link registry and reads the binding back.

use std::sync::{Arc, RwLock};

use fuel_dispatch::fkc::{LinkRegistry, import_bundle_str};
use fuel_dispatch::fused::FusedKernelRegistry;
use fuel_dispatch::kernel::{KernelBindingTable, KernelRef, OpParams};
use fuel_ir::dispatch::OpKind;
use fuel_ir::probe::BackendId;
use fuel_ir::{DType, Layout, Result};
use fuel_memory::Storage;

const CONTRACT: &str = include_str!("../kernel-contracts/cuda/indexed_matmul.fkc.md");
const SYMBOL: &str = "fuel_cuda_backend::fkc::indexed_qmatmul_f32";
const KEY: [DType; 4] = [DType::F32, DType::U32, DType::U32, DType::F32];

fn stub_kernel(
    _: &[Arc<RwLock<Storage>>],
    _: &mut [Arc<RwLock<Storage>>],
    _: &[Layout],
    _: &OpParams,
) -> Result<()> {
    Ok(())
}

struct Link(&'static str);
impl LinkRegistry for Link {
    fn resolve_primitive(&self, symbol: &str) -> Option<KernelRef> {
        (symbol == self.0).then_some(stub_kernel as KernelRef)
    }
    fn resolve_fused(&self, _symbol: &str) -> Option<KernelRef> {
        None
    }
}

#[test]
fn the_contract_registers_one_cuda_binding_under_the_indexed_key() {
    let provider = import_bundle_str(CONTRACT, &Link(SYMBOL)).expect("contract must import");
    let mut table = KernelBindingTable::new();
    let mut fused = FusedKernelRegistry::new();
    provider
        .register_into(&mut table, &mut fused)
        .expect("contract must register");
    let keys: Vec<_> = table
        .iter_keys()
        .map(|(op, dtypes, backend)| (op, dtypes.to_vec(), backend))
        .collect();
    assert_eq!(
        keys,
        vec![(OpKind::IndexedMatMul, KEY.to_vec(), BackendId::Cuda)],
    );
}

#[test]
fn a_misspelled_entry_point_is_refused() {
    let err = import_bundle_str(
        CONTRACT,
        &Link("fuel_cuda_backend::fkc::indexed_qmatmul_f16"),
    )
    .expect_err("an unresolved entry point must be an error");
    assert!(format!("{err}").contains("indexed_qmatmul_f32"), "{err}");
}
