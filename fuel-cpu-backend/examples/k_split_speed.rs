// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 172 item 4: wall time of the CPU f32 matmul against the same product summed over
//! `s` slices of K that run concurrently (each slice one single-threaded `gemm` call into its own
//! partial, the partials then added in ascending slice order). Same shapes, same process.
//! Design: `docs/design-notes/2026-12-22-row172-item4-plan-level-k-split.md`.
//! Run with `cargo run --release -p fuel-cpu-backend --example k_split_speed`.

use fuel_cpu_backend::CpuStorageBytes;
use fuel_cpu_backend::byte_kernels::matmul_f32;
use rayon::prelude::*;
use std::time::Instant;

/// `(m, n, k)`: decode-like rows against a wide K, then squarer shapes as the control.
const SHAPES: &[(usize, usize, usize)] = &[
    (1, 64, 8192),
    (1, 256, 8192),
    (1, 1024, 8192),
    (4, 64, 16384),
    (8, 128, 16384),
    (16, 256, 8192),
    (64, 64, 8192),
    (256, 256, 2048),
    (512, 512, 512),
];
const RUNS: usize = 15;

fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut t: Vec<f64> = (0..RUNS)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    t[RUNS / 2]
}

/// The largest divisor of `k` that is at most `cap` (1 when none is larger).
fn largest_divisor_up_to(k: usize, cap: usize) -> usize {
    (1..=cap.min(k))
        .rev()
        .find(|d| k.is_multiple_of(*d))
        .unwrap_or(1)
}

/// `a[m, k] x b[k, n]` as `s` concurrent slices; partials added in ascending slice order.
fn split(a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize), s: usize, out: &mut [f32]) {
    let len = k / s;
    let partials: Vec<Vec<f32>> = (0..s)
        .into_par_iter()
        .map(|i| {
            let mut part = vec![0.0f32; m * n];
            // SAFETY: slice `i` reads `a[r * k + i * len ..][..len]` for each row `r < m` and
            // `b[i * len * n ..][..len * n]`, both inside the operands, and writes the
            // `m * n` elements of its own `part`, which aliases neither input.
            unsafe {
                gemm::gemm(
                    m,
                    n,
                    len,
                    part.as_mut_ptr(),
                    1,
                    n as isize,
                    false,
                    a[i * len..].as_ptr(),
                    1,
                    k as isize,
                    b[i * len * n..].as_ptr(),
                    1,
                    n as isize,
                    0.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }
            part
        })
        .collect();
    out.copy_from_slice(&partials[0]);
    for part in &partials[1..] {
        for (o, p) in out.iter_mut().zip(part) {
            *o += *p;
        }
    }
}

fn bytes(v: &[f32]) -> CpuStorageBytes {
    CpuStorageBytes::from_slice(v)
}

fn main() {
    let threads = rayon::current_num_threads();
    println!("rayon threads: {threads}");
    println!(
        "{:>5} {:>5} {:>6} {:>3} {:>10} {:>10} {:>7} {:>10}",
        "m", "n", "k", "s", "whole ms", "split ms", "ratio", "max rel"
    );
    for &(m, n, k) in SHAPES {
        let a: Vec<f32> = (0..m * k)
            .map(|v| ((v * 7 + 3) % 31) as f32 * 0.05 - 0.7)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|v| ((v * 5 + 1) % 29) as f32 * 0.04 - 0.5)
            .collect();
        let s = largest_divisor_up_to(k, threads);
        let (la, lb) = (bytes(&a), bytes(&b));
        let mut whole_out = CpuStorageBytes::from_zero_bytes(m * n * 4);
        let whole = median_ms(|| {
            matmul_f32(&la, &lb, &mut whole_out, &[], &[], m, n, k).expect("whole matmul");
        });
        let mut got = vec![0.0f32; m * n];
        let split_ms = median_ms(|| split(&a, &b, (m, n, k), s, &mut got));
        let want: Vec<f32> = whole_out
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let max_rel = want
            .iter()
            .zip(&got)
            .map(|(w, g)| (w - g).abs() / w.abs().max(1.0))
            .fold(0.0f32, f32::max);
        println!(
            "{m:>5} {n:>5} {k:>6} {s:>3} {whole:>10.3} {split_ms:>10.3} {:>7.2} {max_rel:>10.2e}",
            whole / split_ms
        );
    }
}
