// SPDX-License-Identifier: MIT OR Apache-2.0
//! GAP-415: an out-of-range `index_select` / `gather` read realized on CUDA is a typed error,
//! not a result with silently untouched cells. The in-range twin of each case is the control.
//!
//! Run: `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-tensor --features cuda --test cuda_oob_index_read_live -- --test-threads=1`.

#![cfg(feature = "cuda")]

use fuel_cuda_backend::CudaDevice;
use fuel_ir::{DeviceLocation, Shape};
use fuel_tensor::lazy::Tensor;

fn realize_on_cuda(root: &Tensor, cuda: &CudaDevice) -> fuel_ir::Result<Vec<f32>> {
    let gt = root.graph_tensor();
    let graph = gt.graph().clone();
    let ids = fuel_graph::topo_order(&graph.read().expect("graph lock"), gt.id());
    {
        let mut g = graph.write().expect("graph lock");
        for id in ids {
            if !g.node(id).inputs.is_empty() {
                g.set_placement(id, DeviceLocation::Cuda { gpu_id: 0 });
            }
        }
    }
    let device: fuel_tensor::Device = cuda.clone().into();
    fuel_tensor::pipelined_bridge::realize_one_as::<f32>(&graph, gt.id(), &device)
}

fn case(ids: [u32; 2], gather: bool, cuda: &CudaDevice) -> fuel_ir::Result<Vec<f32>> {
    let cpu = fuel_tensor::Device::cpu();
    let src = Tensor::from_f32(vec![10.0, 20.0, 30.0], Shape::from_dims(&[3]), &cpu).unwrap();
    let idx = src
        .const_u32_like(ids.to_vec(), Shape::from_dims(&[2]))
        .unwrap();
    let out = if gather {
        src.gather(0usize, &idx).unwrap()
    } else {
        src.index_select(0usize, &idx).unwrap()
    };
    realize_on_cuda(&out, cuda)
}

#[test]
fn out_of_range_index_reads_are_typed_errors_on_cuda() {
    fuel_test_support::require_gpu_run_lock();
    let cuda = CudaDevice::new(0).expect("cuda device (a missing device is a failure)");
    for gather in [false, true] {
        let ok = case([2, 0], gather, &cuda).expect("in-range control");
        assert_eq!(ok, vec![30.0, 10.0], "gather={gather}");

        let err = case([1, 7], gather, &cuda).expect_err("index 7 of 3 must be declined");
        let text = err.to_string();
        let op = if gather { "gather" } else { "index_select" };
        assert!(
            text.contains(&format!("{op} invalid index 7 with dim size 3")),
            "gather={gather}: {text}"
        );
    }
}
