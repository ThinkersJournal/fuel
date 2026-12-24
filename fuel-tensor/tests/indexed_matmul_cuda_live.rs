// SPDX-License-Identifier: MIT OR Apache-2.0
//! IndexedMatMul on CUDA (ROADMAP row 181), through a lazy realize: Q4_K and Q6_K stacks on the
//! baracuda batched kernels, BF16 stacks on the host route, each against an f64 reference built
//! from the dequantized weights.
//!
//! Run: `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-tensor --features cuda
//! --test indexed_matmul_cuda_live -- --test-threads=1`.

#![cfg(feature = "cuda")]

use std::sync::atomic::Ordering::Relaxed;

use fuel_cuda_backend::CudaDevice;
use fuel_cuda_dispatch::baracuda_dispatch::indexed_matmul::{DEVICE_CALLS, HOST_CALLS};
use fuel_graph::QuantType;
use fuel_ir::{DeviceLocation, Shape};
use fuel_quantized::{BlockQ4K, BlockQ6K, GgmlType};
use fuel_tensor::Device;
use fuel_tensor::lazy::Tensor;
use fuel_tensor::pipelined_bridge::realize_one_as;

const STACK: usize = 5;
const K: usize = 512;
/// Odd, so that a Q6_K weight (210-byte blocks) does not end on a `u32`.
const N: usize = 67;
/// Rows pick every weight but 2, repeat some, and go backwards.
const IDS: [u32; 9] = [4, 0, 3, 3, 1, 0, 0, 4, 1];

/// The route counters are process-wide, so the cases take turns.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn data(len: usize, shift: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + shift * 17) % 97) as f32 - 48.0) / 48.0)
        .collect()
}

/// `a[row] @ dense[ids[row]]` in f64, `dense` being `[stack, n, k]`.
fn reference(a: &[f32], dense: &[f32], ids: &[u32], (n, k): (usize, usize)) -> Vec<f64> {
    let mut out = Vec::with_capacity(ids.len() * n);
    for (row, &id) in ids.iter().enumerate() {
        for o in 0..n {
            let w = &dense[(id as usize * n + o) * k..][..k];
            out.push(
                a[row * k..][..k]
                    .iter()
                    .zip(w)
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum(),
            );
        }
    }
    out
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(4), 0);
    padded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

enum Stack {
    Quant(QuantType),
    Bf16,
}

/// Realize on CUDA device 0; returns the result and the (device, host) calls it added.
fn realize(
    form: Stack,
    weights: &[u8],
    a: &[f32],
    ids: &[u32],
    (stack, n, k): (usize, usize, usize),
) -> Result<(Vec<f32>, (u64, u64)), String> {
    fuel_test_support::require_gpu_run_lock();
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cuda = CudaDevice::new(0).expect("cuda device (a missing device is a failure)");
    let device: Device = cuda.into();
    let a = Tensor::from_f32(
        a.to_vec(),
        Shape::from_dims(&[ids.len(), k]),
        &Device::cpu(),
    )
    .unwrap();
    let iv = a
        .const_u32_like(ids.to_vec(), Shape::from_dims(&[ids.len()]))
        .unwrap();
    let w = words(weights);
    let shape = Shape::from_dims(&[w.len()]);
    let w = a.const_u32_like(w, shape).unwrap();
    let out = match form {
        Stack::Quant(q) => a.indexed_qmatmul(&iv, &w, q, stack, k, n),
        Stack::Bf16 => a.indexed_bf16_matmul(&iv, &w, stack, k, n),
    }
    .unwrap();
    let before = (DEVICE_CALLS.load(Relaxed), HOST_CALLS.load(Relaxed));
    let t = out.graph_tensor();
    let graph = t.graph().clone();
    let order = fuel_graph::topo_order(&graph.read().expect("graph lock"), t.id());
    {
        let mut g = graph.write().expect("graph lock");
        for id in order {
            if !g.node(id).inputs.is_empty() {
                g.set_placement(id, DeviceLocation::Cuda { gpu_id: 0 });
            }
        }
    }
    let got = realize_one_as::<f32>(&graph, t.id(), &device).map_err(|e| e.to_string())?;
    let routes = (
        DEVICE_CALLS.load(Relaxed) - before.0,
        HOST_CALLS.load(Relaxed) - before.1,
    );
    Ok((got, routes))
}

fn assert_close(name: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(1.0f64, |a, v| a.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (f64::from(g) - w).abs())
        .fold(0.0, f64::max);
    println!("{name}: worst error / scale {:.3e}", worst / scale);
    assert!(
        worst <= 1e-5 * scale,
        "{name}: {worst} against scale {scale}"
    );
    // The comparison can fail: the reference rotated by one element is far.
    let mut wrong = want.to_vec();
    wrong.rotate_left(1);
    assert!(
        got.iter()
            .zip(&wrong)
            .any(|(&g, &w)| (f64::from(g) - w).abs() > 1e-5 * scale),
        "{name}: tolerance too loose"
    );
}

/// A stack of quantized weights: its bytes and its dequantized values.
fn quantized<T: GgmlType>(stack: usize, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let source = data(stack * n * k, 11);
    let mut blocks = vec![T::zeros(); source.len() / T::BLCK_SIZE];
    fuel_quantized::from_float_checked(&source, &mut blocks).unwrap();
    let mut dense = vec![0.0; source.len()];
    fuel_quantized::to_float_checked(&blocks, &mut dense).unwrap();
    (bytemuck::cast_slice(&blocks).to_vec(), dense)
}

fn quant_case<T: GgmlType>(name: &str, q: QuantType) {
    let a = data(IDS.len() * K, 3);
    let (bytes, dense) = quantized::<T>(STACK, N, K);
    let (got, routes) = realize(Stack::Quant(q), &bytes, &a, &IDS, (STACK, N, K)).unwrap();
    assert_eq!(routes, (1, 0), "{name}: (device, host) calls");
    assert_close(name, &got, &reference(&a, &dense, &IDS, (N, K)));
}

#[test]
fn q4_k_stack_runs_on_the_device() {
    quant_case::<BlockQ4K>("q4_k", QuantType::Q4_K_M);
}

#[test]
fn q6_k_stack_runs_on_the_device() {
    quant_case::<BlockQ6K>("q6_k", QuantType::Q6K);
}

/// More rows than one CUDA grid holds, so the launcher splits them.
#[test]
fn rows_past_one_grid_are_split_and_all_computed() {
    let (stack, n, k) = (3usize, 1usize, 256usize);
    let ids: Vec<u32> = (0..70_000u32).map(|r| (r * 7 + r / 11) % 3).collect();
    let a = data(ids.len() * k, 3);
    let (bytes, dense) = quantized::<BlockQ4K>(stack, n, k);
    let (got, routes) = realize(
        Stack::Quant(QuantType::Q4_K_M),
        &bytes,
        &a,
        &ids,
        (stack, n, k),
    )
    .unwrap();
    assert_eq!(routes, (1, 0));
    assert_close(
        "q4_k 70000 rows",
        &got,
        &reference(&a, &dense, &ids, (n, k)),
    );
}

#[test]
fn bf16_stack_takes_the_host_route() {
    let a = data(IDS.len() * K, 3);
    let halves: Vec<half::bf16> = data(STACK * N * K, 7)
        .iter()
        .map(|&v| half::bf16::from_f32(v))
        .collect();
    let dense: Vec<f32> = halves.iter().map(|v| v.to_f32()).collect();
    let (got, routes) = realize(
        Stack::Bf16,
        bytemuck::cast_slice(&halves),
        &a,
        &IDS,
        (STACK, N, K),
    )
    .unwrap();
    assert_eq!(routes, (0, 1), "(device, host) calls");
    assert_close("bf16", &got, &reference(&a, &dense, &IDS, (N, K)));
}

#[test]
fn an_id_outside_the_stack_is_an_error_on_both_routes() {
    let ids = [0, STACK as u32];
    let a = data(2 * K, 3);
    let (bytes, _) = quantized::<BlockQ4K>(STACK, N, K);
    let err = realize(
        Stack::Quant(QuantType::Q4_K_M),
        &bytes,
        &a,
        &ids,
        (STACK, N, K),
    )
    .unwrap_err();
    assert!(err.contains("of a stack of 5"), "{err}");
    let halves = vec![0u8; STACK * N * K * 2];
    let err = realize(Stack::Bf16, &halves, &a, &ids, (STACK, N, K)).unwrap_err();
    assert!(err.contains("of a stack of 5"), "{err}");
}
