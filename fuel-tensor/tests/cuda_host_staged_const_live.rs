// SPDX-License-Identifier: MIT OR Apache-2.0
//! GAP-428: a constant built on a CUDA device from an array the caller keeps is not uploaded when
//! the graph is built. It stays on the host until a realize reads it.
//!
//! Run: `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-tensor --features cuda --test cuda_host_staged_const_live -- --test-threads=1`.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use fuel_cuda_backend::CudaDevice;
use fuel_ir::{DeviceLocation, Shape};
use fuel_tensor::lazy::Tensor;

#[test]
fn a_shared_array_const_stays_on_the_host_until_realize_on_cuda() {
    fuel_test_support::require_gpu_run_lock();
    let cuda = CudaDevice::new(0).expect("cuda device (a missing device is a failure)");
    let device: fuel_tensor::Device = cuda.into();

    let weights: Arc<[f32]> = vec![1.0, 2.0, 3.0].into();
    let base = Tensor::from_f32(vec![10.0, 20.0, 30.0], Shape::from_dims(&[3]), &device).unwrap();
    let shared = base
        .const_f32_like(Arc::clone(&weights), Shape::from_dims(&[3]))
        .unwrap();
    let out = base.add(&shared).unwrap();

    let graph = out.graph_tensor().graph().clone();
    {
        let g = graph.read().expect("graph lock");
        let slot = g.storage_for(shared.graph_tensor().id()).expect("slot");
        let slot = slot.read().expect("slot lock");
        assert!(
            slot.as_dyn().shared_host_array().is_some(),
            "the build uploaded the shared array instead of keeping it on the host",
        );
    }

    let id = out.graph_tensor().id();
    let ids = fuel_graph::topo_order(&graph.read().expect("graph lock"), id);
    {
        let mut g = graph.write().expect("graph lock");
        for node in ids {
            if !g.node(node).inputs.is_empty() {
                g.set_placement(node, DeviceLocation::Cuda { gpu_id: 0 });
            }
        }
    }
    let got = fuel_tensor::pipelined_bridge::realize_one_as::<f32>(&graph, id, &device).unwrap();
    assert_eq!(got, vec![11.0, 22.0, 33.0]);
}
