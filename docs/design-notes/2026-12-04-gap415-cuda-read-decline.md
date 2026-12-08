# GAP-415: a typed decline for out-of-range CUDA `index_select` / `gather` reads

Status: BUILT in the CUDA `index_select` / `gather` dispatch wrappers (2026-12-07, see "Moved into the wrapper"), for direct and graph callers; skipped during graph capture. Remaining scope: GAP-415 in `docs/gaps.md`. Date: 2026-12-04. Owner: Fuel 1.

## Facts (read at branch head, baracuda alpha.249)
- The published `baracuda-kernels` has `IndexBoundsPlan`: `run` enqueues a count of indices outside `[0, bound)` into a device `u32`; `check` synchronises the stream, reads it and returns `Error::IndexOutOfRange`. It reads only the index buffer.
- Fuel's CUDA index drivers (`fuel-cuda-backend/src/baracuda/indexing.rs`) launch and return without a host sync. `index_select` also has a write-into form used under graph capture, where a sync is not allowed.
- The contract (GAP-415 row): a read decline is a typed error delivered before the result is consumed.

## Options
A. Check at once (`run` then `check` inside the driver). Each result is attributed correctly. Costs one stream drain per index op, including the embedding lookup on the decode path. Not usable under capture.
B. One sticky word per device, read at host readback. No added drain. Attribution is wrong with two readers: the first readback takes the error and a later readback of the affected result succeeds. Not clearing the word poisons the device for good.
C. A word per execution (one graph run): index ops accumulate into it, the executor checks it once before it hands out any output. Attribution is exact, one check per run, capture can replay the `run` launch. Needs the executor to own the word and pass it to the kernel wrappers, which take only `(inputs, outputs, layouts, params)` today.

## Recommendation
C. B is rejected (a silent result is the defect being fixed). A is the fallback if C's wrapper seam is refused; measure its cost on the decode loop first.

## Next
1. Find where the executor can hold per-run state that a CUDA wrapper can reach, without a thread-local.
2. Born-red: the pinned out-of-range tests in `fuel-cuda-dispatch/tests/baracuda_half_index_live.rs` change from "returns a value" to "returns the typed error".

## Seam, first read
- `execute_compiled_with_wait_hint` (`fuel-dispatch/src/compiled.rs`) calls the `KernelRef` with `(inputs, outputs, layouts, params)`; nothing per-run reaches it.
- The pipelined executor already has one realize-end drain over active CUDA devices (`pipelined::sync_active_cuda_devices`): the natural place for C's check. Mid-walk cross-device `Copy`/`Move` also consume results and need the same check.
- Two threads realizing on one device share its stream, so the word must belong to the run, not the device.

## Moved into the wrapper (2026-12-07, ROADMAP row 177)
The CUDA `index_select` / `gather` dispatch wrappers own the check: they call `index_read_check::check_launched` after each launch, so direct and graph callers get the same typed error. A direct call drains the stream at once (option A). The executor keeps the per-run check described below (option C): it launches inside `IndexReadChecks::defer`, a thread-local scope in which the wrapper only notes the read. It is skipped while the thread is capturing.

## Built (2026-12-04, superseded)
No `KernelRef` change was needed: the executor (`fuel-dispatch/src/pipelined.rs`) owns an `IndexReadChecks` per run (`fuel-cuda-backend/src/index_read_check.rs`) and notes the index operand after launching a CUDA kernel whose params are `IndexSelect` or `Gather`. `check` drains the stream once per run that had such a node, and once before a cross-device copy. That drain duplicates the run-end sync; its cost on decode is not measured.
