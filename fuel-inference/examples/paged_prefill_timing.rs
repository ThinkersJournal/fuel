// SPDX-License-Identifier: MIT OR Apache-2.0
//! Row 174 step 0: time ONE isolated paged prefill through `PagedSessionScheduler`, token by
//! token against chunked, on the same build, model and prompt.
//!
//! ```text
//! pwsh scripts/gpu-run.ps1 -Project fuel -- cargo run -j 4 --release \
//!     -p fuel-inference --features dev-tools,cuda --example paged_prefill_timing \
//!     -- [prompt_tokens=104] [reps=3] [chunks=0,16,32,104]
//! ```
//!
//! Chunk `0` is token by token (the default route); any other value is
//! `set_prefill_chunk(chunk)`. Each rep builds a new scheduler, admits one session with a
//! synthetic prompt of `prompt_tokens` ids (the content does not change the work done), and times
//! the first `step()` (the whole prefill plus the first sample). Arms are interleaved per rep, so
//! every arm gets the same count and the same box conditions. The sampled token must be identical
//! across every arm and rep, or the run reports a mismatch and exits non-zero.
//!
//! Needs the Hugging Face cache (or network) for the Qwen3-0.6B Q4_K_M GGUF, as
//! `qwen3_yardstick_tool` does. A program, not an `#[ignore]` test.

use fuel::Device;
use fuel::lazy::SamplingStrategy;
use fuel_inference::multi_session::{KvBudget, PagedSessionScheduler};
use fuel_ir::DType;
use fuel_transformers::dev_tools::qwen3_yardstick::load_model;
use std::time::Instant;

fn new_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        let dev = fuel::cuda_backend::new_device(0).expect("cuda device");
        println!("adapter: CUDA device 0");
        dev
    }
    #[cfg(not(feature = "cuda"))]
    {
        println!("adapter: CPU (build with --features cuda for a GPU run)");
        Device::cpu()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let prompt_tokens: usize = args
        .next()
        .map_or(104, |a| a.parse().expect("prompt_tokens"));
    let reps: usize = args.next().map_or(3, |a| a.parse().expect("reps"));
    let chunks: Vec<usize> = args.next().map_or_else(
        || vec![0, 16, 32, prompt_tokens],
        |a| a.split(',').map(|c| c.parse().expect("chunk")).collect(),
    );

    let (model, _tokenizer, cfg) = load_model().expect("load Qwen3-0.6B GGUF");
    let device = new_device();
    // Ids well inside every vocabulary; a fixed cycle so every arm sees the same prompt.
    let prompt: Vec<u32> = (0..prompt_tokens as u32)
        .map(|i| 1000 + (i * 7) % 5000)
        .collect();
    let block_size = 16usize;
    let budget = KvBudget {
        block_size,
        num_blocks: prompt_tokens.div_ceil(block_size) + 8,
    };
    println!(
        "model: Qwen3-0.6B Q4_K_M ({} layers), prompt {prompt_tokens} tokens, block {block_size}, {reps} reps, chunks {chunks:?}",
        cfg.num_hidden_layers
    );

    let mut times: Vec<Vec<f64>> = vec![Vec::new(); chunks.len()];
    let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); chunks.len()];
    for rep in 0..reps {
        for (a, &chunk) in chunks.iter().enumerate() {
            let mut s =
                PagedSessionScheduler::new(&model, budget, DType::F32, &device).expect("scheduler");
            s.set_prefill_chunk(chunk);
            s.add_session(&prompt, SamplingStrategy::Greedy, None, 1)
                .expect("admit");
            let t0 = Instant::now();
            let report = s.step();
            let dt = t0.elapsed().as_secs_f64();
            assert!(
                report.errored.is_empty(),
                "step errored: {:?}",
                report.errored
            );
            let out = s.run_to_completion();
            let toks = out.into_iter().next().map(|(_, t)| t).unwrap_or_default();
            println!("rep {rep} chunk {chunk:>4}: first step {dt:>8.3} s, tokens {toks:?}");
            times[a].push(dt);
            tokens[a].push(toks.last().copied().unwrap_or(u32::MAX));
        }
    }

    println!("\nchunk  median_s    min_s    max_s   (n={reps} each)");
    for (a, &chunk) in chunks.iter().enumerate() {
        let mut t = times[a].clone();
        let (mn, mx) = (
            t.iter().cloned().fold(f64::MAX, f64::min),
            t.iter().cloned().fold(0.0, f64::max),
        );
        println!("{chunk:>5}  {:>8.3}  {mn:>7.3}  {mx:>7.3}", median(&mut t));
    }
    let first = tokens[0][0];
    let all_same = tokens.iter().all(|v| v.iter().all(|&t| t == first));
    println!("sampled token identical across all arms and reps: {all_same} (token {first})");
    if !all_same {
        std::process::exit(1);
    }
}
