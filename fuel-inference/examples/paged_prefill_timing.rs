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
//! `equal` mode (`-- equal [max_new=128] [chunks=16,32,104]`): for prompts of 3, 17, 33, 64, 104,
//! 105 and 150 tokens, greedy-decode `max_new` tokens with chunking off and with each chunk, on
//! the same binary and device, and require the full token sequences to be equal. Exits non-zero on
//! the first difference.
//!
//! `logprobs` mode (`-- logprobs [chunks=16,32,104] [tolerance=0.005] [lens=3,17,33,104,150]`): the row 186 per-token
//! prompt logprobs, host-scored (chunk 0) against device-scored (each chunk), same positions and
//! values within the tolerance. Exits non-zero on any disagreement.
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

fn equal_mode(max_new: usize, chunks: &[usize]) {
    let (model, _tokenizer, _cfg) = load_model().expect("load Qwen3-0.6B GGUF");
    let device = new_device();
    let mut different = 0usize;
    let mut compared = 0usize;
    for &len in &[3usize, 17, 33, 64, 104, 105, 150] {
        let prompt: Vec<u32> = (0..len as u32).map(|i| 1000 + (i * 7) % 5000).collect();
        let budget = KvBudget {
            block_size: 16,
            num_blocks: (len + max_new).div_ceil(16) + 8,
        };
        let run = |chunk: usize| -> Vec<u32> {
            let mut s =
                PagedSessionScheduler::new(&model, budget, DType::F32, &device).expect("scheduler");
            s.set_prefill_chunk(chunk);
            s.add_session(&prompt, SamplingStrategy::Greedy, None, max_new)
                .expect("admit");
            let out = s.run_to_completion();
            let all = out.into_iter().next().map(|(_, t)| t).unwrap_or_default();
            all[len.min(all.len())..].to_vec()
        };
        let base = run(0);
        println!("prompt {len:>3}: off -> {} new tokens", base.len());
        for &c in chunks {
            let got = run(c);
            compared += 1;
            let same = got == base;
            if !same {
                different += 1;
                let at = got.iter().zip(&base).position(|(a, b)| a != b);
                println!(
                    "prompt {len:>3}: chunk {c:>3} DIFFERS (len {} vs {}, first at {at:?})",
                    got.len(),
                    base.len()
                );
            } else {
                println!(
                    "prompt {len:>3}: chunk {c:>3} equal over {} tokens",
                    got.len()
                );
            }
        }
    }
    println!("{compared} comparisons, {different} different");
    if different > 0 || compared == 0 {
        std::process::exit(1);
    }
}

/// `logprobs` mode (`-- logprobs [chunks=16,32,104] [tolerance=0.005] [lens=3,17,33,104,150]`): the per-token prompt
/// logprobs of row 186, once with the prompt fed token by token (every row scored on the host)
/// and once per chunk size (a chunk of more than one token scores on the device). Both must name
/// the same positions and agree to the tolerance. Exits non-zero on any disagreement.
fn logprobs_mode(chunks: &[usize], tol: f32, lens: &[usize]) {
    let (model, _tokenizer, _cfg) = load_model().expect("load Qwen3-0.6B GGUF");
    let device = new_device();
    let mut bad = 0usize;
    let mut compared = 0usize;
    for &len in lens {
        let prompt: Vec<u32> = (0..len as u32).map(|i| 1000 + (i * 7) % 5000).collect();
        let budget = KvBudget {
            block_size: 16,
            num_blocks: (len + 1).div_ceil(16) + 8,
        };
        let run = |chunk: usize| -> Vec<Option<f32>> {
            let mut s =
                PagedSessionScheduler::new(&model, budget, DType::F32, &device).expect("scheduler");
            s.set_prefill_chunk(chunk);
            let id = s
                .add_session(&prompt, SamplingStrategy::Greedy, None, 1)
                .expect("admit");
            s.capture_prompt_logprobs(id).expect("opt in");
            // One step is the whole prefill plus the one sampled token. A prefill error ends the
            // session without scores, so say so instead of reporting an all-empty result.
            let report = s.step();
            for (_, msg) in &report.errored {
                eprintln!("prompt {len:>3}: chunk {chunk:>3} session error: {msg}");
            }
            s.take_prompt_logprobs(id).expect("logprobs")
        };
        let base = run(0);
        let scored = base.iter().filter(|x| x.is_some()).count();
        println!(
            "prompt {len:>3}: host-scored {} entries, {scored} scored, sum {:.4}",
            base.len(),
            base.iter().flatten().sum::<f32>()
        );
        for &c in chunks {
            let got = run(c);
            compared += 1;
            let same_shape = got.len() == base.len()
                && got
                    .iter()
                    .zip(&base)
                    .all(|(a, b)| a.is_some() == b.is_some())
                && got.first().is_some_and(Option::is_none)
                && scored == len - 1;
            let max_diff = got
                .iter()
                .zip(&base)
                .filter_map(|(a, b)| Some((a.as_ref()? - b.as_ref()?).abs()))
                .fold(0.0f32, f32::max);
            let ok = same_shape && max_diff <= tol;
            if !ok {
                bad += 1;
            }
            println!(
                "prompt {len:>3}: chunk {c:>3} {} (same positions {same_shape}, max |diff| {max_diff:.2e}, sum {:.4})",
                if ok { "agrees" } else { "DISAGREES" },
                got.iter().flatten().sum::<f32>()
            );
        }
    }
    println!("{compared} comparisons, {bad} disagree (tolerance {tol})");
    if bad > 0 || compared == 0 {
        std::process::exit(1);
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("logprobs") {
        args.next();
        let chunks: Vec<usize> = args.next().map_or_else(
            || vec![16, 32, 104],
            |a| a.split(',').map(|c| c.parse().expect("chunk")).collect(),
        );
        let tol: f32 = args.next().map_or(0.005, |a| a.parse().expect("tolerance"));
        let lens: Vec<usize> = args.next().map_or_else(
            || vec![3, 17, 33, 104, 150],
            |a| {
                a.split(',')
                    .map(|c| c.parse().expect("prompt length"))
                    .collect()
            },
        );
        logprobs_mode(&chunks, tol, &lens);
        return;
    }
    if args.peek().map(String::as_str) == Some("equal") {
        args.next();
        let max_new: usize = args.next().map_or(128, |a| a.parse().expect("max_new"));
        let chunks: Vec<usize> = args.next().map_or_else(
            || vec![16, 32, 104],
            |a| a.split(',').map(|c| c.parse().expect("chunk")).collect(),
        );
        equal_mode(max_new, &chunks);
        return;
    }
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
