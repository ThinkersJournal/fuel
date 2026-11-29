# One CUDA context per ordinal, or one per `CudaDevice::new` (design note, no code)

Status: question + measured plan. Nothing here is built. Facts read at `origin/main` 17d7e7c36 (grep, controls named); anything not measured is labelled UNTESTED.

## Why now
Captured decode in a process that has already created 8 or more CUDA contexts can fail. The relevant fact on fuel's side is that every `CudaDevice::new` mints a new context, and baracuda's GEMM handle pool is keyed by context and has 8 slots that are never released. The details of the failure are kept in the lane's private notes until the fixing release is published; this note is about the context-ownership choice only.

## Facts
1. `CudaDevice::new(ordinal)` -> `new_with_stream` -> `baracuda_driver::Context::new(&device)` (`fuel-cuda-backend/src/device.rs`): a NEW context every call. Not a primary-context retain.
2. A `CudaDevice` clone shares the context, stream, cuBLAS handle and device id (`#[derive(Clone)]`, fields are `Arc`s; `same_device` compares `id`).
3. The only non-test factory is `fuel-tensor/src/cuda_backend/mod.rs` (`new_device`, `new_device_by_identity`, `new_device_with_stream`). fuel-inference and fuel-tensor internals mint none (grep `CudaDevice::new|Context::new|new_with_stream` over fuel-inference, fuel-tensor/src, fuel-memory; control: the same grep finds the factory).
4. Callers: about 230 construction lines in about 90 files (`CudaDevice::new(|new_device(`, all .rs at 17d7e7c36; by crate: fuel-cuda-dispatch 94, fuel-tensor 40, fuel-model-llama 24, fuel-dispatch 21, fuel-cuda-backend 20, fuel-test-support 11, fuel-transformers 10, other 11). Most are tests. This is a count of lines, not of tests that depend on isolation (not measured).
5. Lightbulb (its own read, not mine): two contexts per chat-model load (the loader's `try_select` and `BatchedServeConfig::new` build separate devices) +1 per embedder, +1-2 at startup, none per request; both per-model opens run on one engine thread.
6. `CudaDevice` field order encodes teardown: stream, cuBLAS handle, cuRAND, modules are destroyed before the owning `Context`, "otherwise the driver access-violates on process exit" (`device.rs`). A retained primary context changes who owns that last drop.
7. Storage ops check `same_device` by id (`fuel-backend-contract/src/storage.rs`): buffers from two `CudaDevice::new` calls cannot be mixed today; with one device per ordinal they could.

## Options
- A. Status quo (a context per `new`). Isolation per test and per model; 8 slots end after 8 `new` calls ever; teardown per context.
- B. Process-wide cache of one `CudaDevice` per ordinal (what Lightbulb once prototyped, not on main). Contexts never die; the count is 1 per ordinal; VRAM is never released at model unload; tests share one context (shared allocator state, shared handle, no isolation).
- C. Per-model shared device: the caller opens once and clones into loader and KV pool; dropped with the model. Count = 1 per model load instead of 2; no change to fuel.
- D. Primary-context retain (`cuDevicePrimaryCtxRetain`) inside `Context::new`-equivalent: every `new` shares one context per ordinal, refcounted by the driver, released when the last device drops. Needs baracuda support (read-only sibling; ask first) or a fuel-side wrapper.

## Risks
- B/D change what "a fresh device" means: every test that expects clean allocator/stream/capture state could see a neighbour's. UNMEASURED how many depend on it; the plan below measures it instead of guessing.
- D changes teardown: the Drop-order rule (fact 6) is the likeliest place a process-exit failure appears; any change needs a drop-order test under a debugger, not a green run.
- Thread safety of a device across threads is UNESTABLISHED (CUDA's current context is per thread; the only `set_current` grep finds is `Event::no_timing`). Lightbulb's two opens share one thread today, so a cross-thread device is new behaviour.
- Fewer contexts only moves the threshold; the fix for the failure itself is on baracuda's side (refuse, or make safe, a call inside a capture), not in this note.

## Measured plan (in order, each a number)
1. Context-count threshold: done and recorded privately (n=5 per row); the premise holds.
2. Count tests that need isolation: run the CUDA suites with a process-wide cached device (option B as an experiment branch, never merged) and list which fail by name; control: the unmodified suite.
3. Shared device across two threads (two threads, one device: alloc, launch, copy; control: the same on two devices).
4. Drop-order under cdb for option D at process exit, n=30.
Decision after 1-4: A + a baracuda fix, or C (Lightbulb), or D with baracuda's agreement. Not before.
