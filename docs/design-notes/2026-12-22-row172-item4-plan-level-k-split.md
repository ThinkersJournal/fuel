# Row 172 item 4: the planner offers a split of the contracted axis (design)

Status: DESIGN, 2026-12-22, lane Fuel 1, branch `fuel-r172-ksplit`. Nothing here is built.
Source: Unpopped `docs/ir-union-asks.md` item 4 (split-K / stream-K as an axis of the contraction).
pm-kernels TASK `resume-row-172-item-4`: a plan-level `k_split` the planner offers, test first,
`k_split` not key-affecting unless told otherwise, stop at a key-affecting axis without KISS first.

## What exists at `647dbfb3`

- `fuel_cpu_kernels::split_k::matmul_k_slices_f32`: a serial reference. The caller states
  `k_slices`; slice `i` is `[i*K/s, (i+1)*K/s)`; `K % s == 0` is required; partials are added in
  ascending slice order. For `s > 1` the sum is re-associated, so bits can differ from `s = 1`.
- `Tensor::matmul_k_split(other, k_slices)` (`fuel-tensor/src/lazy.rs`): the same split built from
  `narrow` / `matmul` / `add`. It takes the caller's number and never picks one.
- No planner site offers a split. `git grep -n 'k_split\|k_slices'` over `fuel-dispatch`,
  `fuel-graph` and `fuel-ir` `src/` finds nothing, so the number today only comes from a caller.
- The pathfinder pattern to copy: `ConvEpiloguePathfinder` (`fuel-dispatch/src/conv_epilogue_pathfinder.rs`)
  records one `Op::Branch` per region, arm 0 the graph's own route, arm 1 the fused node.
- `Op::MatMul` declares its roles in `fuel-dispatch/src/telemetry/contraction_facts.rs` (M, N, K, batch).

## Decisions

1. **A sibling fused op, not a rewrite into primitives.** `FusedOps::MATMUL_K_SPLIT`
   (next free id), `FusedOpParams::MatMulKSplit { k_slices: usize }`, inputs `(a, b)`, output the
   matmul's. The composed `narrow`/`matmul`/`add` form is the DECOMPOSE (total, never-panic, the
   correctness reference), exactly `Tensor::matmul_k_split`. Reason: arm 1 built from the same
   primitives as arm 0 is the same work plus adds; only a kernel that runs the slices concurrently
   can be faster, and that kernel needs an op to bind to.
2. **The planner picks the number; the kernel never does.** A `Pathfinder` (`KSplitArm`) offers
   `Op::Branch` arm 1 = `MATMUL_K_SPLIT` only for a `MatMul` on the CPU whose `M * N` is small and
   `K` large. The choice is a pure function of `(M, N, K, batch, worker count)`:
   `k_slices` = the largest divisor of `K` that is at most the worker count and leaves each slice at
   least a minimum length. No divisor above 1 means no arm. The thresholds are NOT guessed in this
   note: step 3 below measures them, and the cost estimate on the candidate comes from that
   measurement.
3. **Order is part of the op's identity.** Slice `i` covers `[i*K/s, (i+1)*K/s)`; partials combine in
   ascending slice order, always, whatever order the slices finish in. The result is therefore the
   same bits on every run for a given `(op, s)` (no thread-order nondeterminism).
4. **Not key-affecting.** `k_slices` is carried in `FusedOpParams` (so it is part of the node's
   CSE identity: two nodes with different `s` are different nodes) and is NOT added to the
   `StructureKey` token: the contraction roles (M, N, K, batch) are the matmul's own and are
   unchanged by a split. If KISS decides the split must be a declared key fact, this lane STOPS
   and asks KISS first (pm-kernels' stop line); nothing here encodes it.
5. **Numerics.** A split sum is not bit-equal to the unsplit one. The claim carried on the candidate
   is a bound, not equality: each output element is within a few ULP of the unsplit f32 matmul,
   with the bound set by sabotage-calibration (a test that reverses the slice order or drops a
   slice must redden it), not inherited.

## What binds

- **CPU**: a kernel that runs the `s` slices on `s` workers (each slice a serial dot loop in
  ascending `k`), then adds the partials in ascending slice order into the output. Contract, probe,
  ledger append and predicted pin deltas as items 1 to 3. f32 first; the other float dtypes follow
  the item 1 pattern after the f32 numbers exist.
- **CUDA**: Baracuda's split-K / stream-K is the performance path. Its entry point and ABI are NOT
  read here (sibling repo, read-only); read in one pass with item 2's CUDA half before any binding.
  Until then CUDA runs the decompose.
- Vulkan/Metal: the decompose serves them.

## Order of work (each its own commit, red first)

1. Red tests: (a) the op declines `k_slices == 0` and a `k_slices` that does not divide `K` at graph
   build time (typed `Err`); (b) bits within the pinned ULP bound of the unsplit matmul over data
   whose partial sums actually round differently; (c) ascending slice order pinned by a sabotage
   sibling that reverses it and must differ on non-associative data; (d) the decompose equals
   `Tensor::matmul_k_split` bit for bit.
2. Entry, params, id, decompose, round-trip.
3. MEASURE serial vs concurrent slices on this box over a grid of `(M, N, K)`; record the grid and
   the break-even in this note. If no shape wins, the arm is not registered and the note says so.
4. The CPU kernel, contract, probe, ledger, pins.
5. The `KSplitArm` pathfinder, with the thresholds from step 3.

## Measured (2026-12-23, step 3)

`cargo run --release -p fuel-cpu-backend --example k_split_speed` at `3f450e389` plus the example:
32 rayon threads, f32, median of 15 runs, 32 slices, whole = `matmul_f32` (`gemm` over Rayon above
`2^20` work), split = 32 concurrent single-thread `gemm` slices into their own partials, added in
ascending order (partial allocation included). `max rel` = max `|whole - split| / max(|whole|, 1)`.

| m | n | k | whole ms | split ms | whole / split | max rel |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 8192 | 0.067 | 0.089 | 0.75 | 9.0e-7 |
| 1 | 256 | 8192 | 0.271 | 0.106 | 2.55 | 1.2e-6 |
| 1 | 1024 | 8192 | 1.603 | 0.948 | 1.69 | 9.1e-7 |
| 4 | 64 | 16384 | 0.257 | 0.089 | 2.90 | 0 |
| 8 | 128 | 16384 | 0.882 | 0.356 | 2.48 | 0 |
| 16 | 256 | 8192 | 0.861 | 0.595 | 1.45 | 4.2e-7 |
| 64 | 64 | 8192 | 0.828 | 0.477 | 1.74 | 5.7e-7 |
| 256 | 256 | 2048 | 1.684 | 4.366 | 0.39 | 7.9e-7 |
| 512 | 512 | 512 | 1.238 | 9.954 | 0.12 | 2.3e-6 |

Reading: seven of the nine shapes have `M * N <= 4096`. Six of those seven also have
`M * N * K >= 2^20`, and all six win (1.45x to 2.90x). The seventh (`1 x 64 x 8192`) has
`M * N * K` of only about `2^19`, below the size where the whole matmul is itself threaded, and it
loses (0.75x). Both shapes with `M * N >= 65536` lose (0.39x, 0.12x). The break-even between `M * N = 4096` and `65536` was NOT measured, and only `s = 32`
was measured.

Limits of this reading: one run on a shared box that other lanes build on (the numbers move with
load); one dtype; one slice count. So the first rule is conservative and every number in it is one
of the measured points:

- offer the arm only when `M * N <= 4096`, `M * N * K >= 2^20` and a divisor `s` of `K` exists
  with `2 <= s <= workers` and `K / s >= 256` (the shortest slice measured);
- `s` = the largest such divisor.

Widening the rule needs a new measurement at the new point. The cost estimate on the candidate is
taken from this table, not guessed.

## Open questions

- Worker count: which runtime knob names the CPU workers the planner may assume? To be read at
  `fuel-dispatch` before step 5, not assumed.
- Batched matmul: slices split `K` per batch element; whether to also parallelise over batch first
  (the existing kernel may already) decides whether a split ever pays for `batch > 1`.
- Whether f16/bf16 inputs accumulate partials in f32 (the declared accumulator) or narrow each
  partial: the declared accumulator in `contraction_facts.rs` says f32, so f32, to be confirmed in
  the test.
