# Changelog
This documents the main changes to the `fuel` workspace.

> **0.42.0 is not a `main` version.** It is reserved for a seam-only crates.io release (`fuel-kernel-seam-types` and `fuel-kernel-seam` on `unpopped-vocab` ^0.43.2) cut from the branch `seam-vocab-043`. Versions on `main` go 0.41.x, then 0.43.0 (the vocabulary bump); do not stamp 0.42.0 on `main`.

## Unreleased

- Changed (`fuel-transformers`): the Mimi weight-norm loader, the RWKV5 and Stable Diffusion VAE group norms and the DAC snake activation return an error that names the problem when given lengths or channel counts they cannot use.
- Changed (`fuel-transformers`): PaliGemma and Pixtral (an odd head width), EVA-02 (an odd head width, a patch grid or block width that does not match the config) the PaddleOCR-VL vision position table (a table of the wrong size) and the Stable Diffusion UNet attention head width (zero or not dividing the channel width) return an error that names the problem instead of panicking.
- Changed (`fuel-transformers`): the Gemma4 vision position table (a table of the wrong size), RWKV7 (a later layer without `v0`, `v1` or `v2`) and the Z-Image transformer (a latent that is not 5-dimensional, an axis list not of length 3, or zero heads) return an error that names the problem instead of panicking.
- Changed (`fuel-transformers`): the DDIM and Euler ancestral schedulers refuse more inference steps than training timesteps, the Euler ancestral scheduler needs at least 2 training timesteps, and the DDPM step returns an error for a timestep outside the training range.
- Changed (`fuel-transformers`): the UniPC scheduler (an unsupported or changed solver order, a sigma schedule that decreases), the LLaVA pixel input and the Z-Image VAE (an input that is not 4-dimensional) return an error that names the problem instead of panicking.

## 0.105.0 — **BREAKING**: dependency updates (allocated by pm-assist 2026-12-28)

- Breaking: the `baracuda` family is now 0.1.0-alpha.313, `baracuda-cuda-seam` 0.166.9, `fireline-grammar` and `fireline-synth` 0.32 and `unpopped-vocab` 0.166. Their types appear in public signatures, so depend on the same versions. The JIT adoption path declines the new `S1Z4M11` element kind by name.

## 0.104.0 — **BREAKING**: dependency updates (allocated by pm-assist 2026-12-27)

- Breaking: `unpopped-vocab` 0.157, `fireline-grammar` and `fireline-synth` 0.30, `baracuda-cuda-seam` 0.157, the `kiss-*` crates 0.10 and the `mlmf-*` crates 0.13. Their types appear in public signatures, so depend on the same versions.
- The other direct dependencies are updated to their latest compatible releases, including the `baracuda` family at 0.1.0-alpha.310.

## 0.103.3 — checked entry points for quantized conversions

- Added (`fuel-quantized`): `to_float_checked`, `from_float_checked`, `from_float_imatrix_checked`, and `QuantizedType::try_from_float` / `try_from_float_imatrix` return an error that names the problem when given input they cannot use. The CPU, CUDA and Metal quantize and dequantize paths use them.
- Changed (`fuel-tensor-tools`): requantizing a tensor that is not a whole number of target blocks now returns an error.

## 0.103.2 — Q6K quantize refuses a short slice

- `fuel-quantized`: Q6K `from_float` and `from_float_imatrix` now refuse a slice that is too short.

## 0.103.1 — additive: the sliced-contraction matmul fused op, a CPU f32 kernel and a planner arm

- Additive (`fuel-graph`, `fuel-dispatch`, `fuel-cpu-backend`, `fuel-ir`): a fused sliced-contraction matmul op with a CPU f32 kernel and a planner arm with measured thresholds; the price rule for the op is a fixed ordering.

## 0.103.0 — **BREAKING**: typed errors for conv2d_direct, set_layout, retain_indices and more public functions

- Breaking (`fuel-conv`, `fuel-graph`, `fuel-dispatch`, `fuel-ir`, `fuel-transformers`): the public functions named in the PR return a `Result` and give an error that names the problem when given input they cannot use; `ConvError` and `FdxValidationError::ShapeStridesLengthMismatch` are new.

## 0.102.5 — typed errors for Storage::with_bundle (backend contract) and offer_runtime_fused_arm

- Changed (`fuel-backend-contract`, `fuel-dispatch`): `Storage::with_bundle` and `offer_runtime_fused_arm` return an error that names the problem when given input they cannot use.

## 0.102.4 — typed errors for stride_dimsN, layer_norm_affine and Storage::with_bundle

- Changed (`fuel-ir`, `fuel-tensor`, `fuel-memory`): the stride destructure helpers, `layer_norm_affine` and `Storage::with_bundle` return an error that names the problem when given input they cannot use.

## 0.102.3 — typed errors in the SD UNet forward and the ConvNeXt loader

- Changed (`fuel-transformers`): `SdUnet::forward` returns a typed error for a latent or text encoding of an unusable length, and the ConvNeXt loader returns one when the config's stage widths and depths differ in count.

## 0.102.2 — typed errors for unusable lengths in YOLOv8, the SD VAE, the SAM MLP, Segformer and Voxtral

- Changed (`fuel-transformers`): YOLOv8 `forward` and the Stable Diffusion VAE `decode` return a typed error for an input of an unusable length; the SAM mask-decoder MLP and Segformer return a typed error when their weight lists disagree in length with each other or with the config; Voxtral returns a typed error for an audio length whose projector reshape does not divide.

## 0.102.1 — Vulkan bf16 cast shader from fishstringer-kernels-source 0.34.0

- `fuel-vulkan-kernels`: the bf16 cast shader is taken from the published `fishstringer-kernels-source` 0.34.0.

## 0.102.0 — typed errors from the BatchNorm helpers, decode_and_nms, partition_image and aspect_ratio_chooser

- Breaking (`fuel-transformers`): these now return `Result` and decline with a typed error instead of a value: `lazy_yolov8::CbsWeights::fuse_bn`, `lazy_yolov3::CbnWeights::fuse_bn`, `lazy_convmixer::BatchNormParams::from_raw` (batch-norm tables of different lengths); `lazy_yolov8::decode_and_nms` and `lazy_yolov3::decode_and_nms` (a class count or buffer length that disagrees with the raw output); `lazy_paddleocr_vl_vision::partition_image` (a zero tile grid, an image of the wrong length, a tile that collapses to nothing) and `aspect_ratio_chooser` (a zero tile cap), both re-exported by `lazy_paddleocr_vl`.

## 0.101.2 — typed errors for unusable inputs across 23 models and SNAC decode_codes

- `fuel-transformers`: LSTM, VGG, RWKV5, RWKV6, Whisper, Voxtral, MusicGen, Parler TTS, MetaVoice speaker encoder, NV-Embed v2, Stella v5, CLIP, NomicBERT, TrOCR, BEiT, ConvNeXt, PaddleOCR vision, Gemma 4 vision, SAM, DAC, EnCodec, CSM, DeBERTa v2 and DeepSeek 2 return a typed error naming the input for a batch, channel count, input length, mask, token list, layer id, table length, expert count or merge size they cannot use. SNAC `decode_codes` returns a typed error for an empty list of code streams.

## 0.101.1 — typed errors for out-of-range layer ids, table lengths, rotary widths and empty prompts across 15 models

- `fuel-transformers`: typed errors for out-of-range layer ids, table lengths, rotary widths and empty prompts across 15 models.

## 0.101.0 — typed errors for RepVGG, MobileOne, Hiera, SNAC and Mimi; batched paged step opt-out (breaking)

- **Breaking** (`fuel-transformers`): `fuse_repvgg_block` in `models::lazy_repvgg` returns `Result<(Vec<f32>, Vec<f32>)>` instead of `(Vec<f32>, Vec<f32>)`, and returns `Err` for a vector of the wrong length; callers add `?` or handle the `Err`.
- `fuel-transformers`: BEiT, BLIP vision, CLIP, DINOv2, LLaVA, Pixtral, SAM, SigLIP and ViT return a typed error for a zero patch size or head count (GAP-308).
- `fuel-transformers`: the forward and weight-load paths of BigCode, Falcon, GLM4, Granite, Granite MoE Hybrid, MPT, Phi3 and Qwen2 return a typed error for a zero head count (GAP-308).
- `fuel-transformers`: the forward paths of Jina BERT, MixFormer, ModernBERT, MusicGen, Nomic BERT and XLM-RoBERTa return a typed error for a zero head count (GAP-308).
- `fuel-transformers`: the forward paths of BLIP text, DeBERTa-v2, DistilBERT, Mimi transformer and OpenCLIP text return a typed error for a zero head count (GAP-308).
- `fuel-transformers`: RepVGG, MobileOne, Hiera, SNAC and Mimi quantization decline a wrong-length or wrong-shaped input with a typed error (GAP-308).
- `fuel-inference`: `PagedDecodeModel::supports_batched_paged_step` (default `true`) lets a model opt out of the batched step; Laguna opts out (GAP-426).
- Dependencies: vulkane and vulkane-kernels-source 0.53.0; kiss-ref-core, kiss-ops-vocab and kiss-classify-vocab 0.9.0; tracing 0.1.45.

## 0.100.2 — per-token prompt logprobs from a paged prefill

- **Added** (`fuel-inference`): per-token prompt logprobs from a paged prefill (ROADMAP row 186). `scripts/cuda-build.ps1` passes the nvcc host-compiler define. Additive; no behaviour change for existing callers.

## 0.100.1 — bf16 conversion rounding aligned with the CPU path

- bf16-conversion-rounding-aligned-with-the-CPU-path

## 0.100.0 — the paged scheduler prefills in chunks of 32 by default (breaking)

- **Breaking (behaviour)** (`fuel-inference`): `PagedSessionScheduler` prefills `DEFAULT_PREFILL_CHUNK` = 32 tokens per pass on the Llama and Qwen3 families; `set_prefill_chunk(0)` restores token by token. A 104-token first step went from 13.2 s to 1.5 s on one CUDA card with identical greedy output (21/21 CUDA and 7/7 CPU greedy equal). This supersedes the 0.95.0 line saying batched CUDA prefill is still slower than token by token (GAP-427).

## 0.99.1 — CI: cargo-deny jobs on the repinned composite action

CI: the two cargo-deny jobs use the composite action repinned to coderipper 0.52.7 (the `--all-features` default, the Docker action's argument order); arguments, commands, job names and deny.toml are unchanged.

## 0.99.0 — shared-memory limit check (breaking)

- **Breaking** (`fuel-vulkan-backend`): `KernelUnavailable` gains a `shared_memory` field and `OptionalFeatureSupport` gains `max_compute_shared_memory_size`; a kernel whose shared memory exceeds the device limit is declined by name.
- `fuel-inference`: the T5 batched-flash CUDA test runs on the GPU runner instead of being ignored.
- `deny.toml`: the three unmaintained-crate advisory ignores are renewed to 2027-01-16.

## 0.98.0 — finite CUDA pool release threshold, logit_bias (breaking), conv-epilogue region limit

- **Breaking** (`fuel-tensor`): `SamplingParams` gains a `logit_bias` field, `(token, bias)` pairs added to the logits before temperature and the top-k/top-p/min-p filters (OpenAI `logit_bias`); a `SamplingParams` struct literal without `..Default::default()` no longer compiles.
- Behaviour change (`fuel-cuda-backend`): the default CUDA memory pool now keeps at most 256 MiB reserved across a sync; memory a realize frees beyond that is returned to the driver. `FUEL_CUDA_POOL_RELEASE_BYTES` overrides the threshold (`18446744073709551615` keeps everything, as before) (#695).
- `fuel-graph`: a conv-epilogue region is limited to 64 elementwise nodes; a larger region is declined and its ops stay unfused.

## 0.97.1 — typed errors for an empty encoder input and for batch, sequence and layer-id guards

- An empty input, and a batch, sequence length or layer-id list that does not fit, now return a typed error from the model encoder guards. Only inputs that previously ended in a panic change; valid inputs behave as before.

## v0.97.0 - 2026-12-15 (PM-allocated; written by pm-assist from the PR body)

- **Breaking** (`fuel-graph`): two bundled scan builders return `Result<NodeHandle, fuel_ir::Error>` instead of `NodeHandle`, and return `Err` for a wrong dtype or shape (GAP-309).
- Config and empty-input checks in BLIP, ConvMixer, Depth Anything V2, LLaVA, Marian, Moondream, PaliGemma, Pixtral and T5 return errors instead of panicking (GAP-308, part; it stays open).
- Docs and comments that contradicted the code are corrected (ROADMAP row 100).

## v0.96.0 - 2026-12-14 (PM-allocated; written by pm-assist from the PR body)

- **Breaking:** baracuda moves to `0.1.0-alpha.278`, and `fuel-cuda-backend` exposes baracuda types in its public API.
- Vulkan `IndexedMatMul` carries measured accuracy claims (ROADMAP row 180), so its bindings can win default placement: stacked experts that ran only on CPU now run on Vulkan. Paged attention still runs on CPU.
- New test: paged Laguna decode with its KV pool on a Vulkan device, checked against the CPU forward; it runs on the self-hosted GPU runner.
- CI: the self-hosted Vulkan job now builds and runs `fuel-transformers`.

## v0.95.4 - 2026-12-14 (PM-allocated; written by pm-assist from the PR body)

- Batched paged prefill (Llama and Qwen3 families) attends a session's run as one batch row, so the KV context is gathered once per run instead of once per token (GAP-427, part). `set_prefill_chunk` stays off by default.
- New public item: `PageTableHost::last_row`; `build_decode_attn_batched` and `build_decode_attn_windowed` accept a one-row page table with several queries.
- GAP-428 is closed.
- CI: self-hosted checkpoint fetch steps set `HF_HUB_DISABLE_XET=1`.

## v0.95.3 - 2026-12-14 (PM-allocated; written by pm-assist from the PR body)

- CUDA keeps a shared-array constant on the host until a realize, so admitting a held decode session no longer costs a transient copy of the weights on the card (GAP-428).
- New public item: `fuel_backend_contract::HostStagedStorage`, used by the Vulkan and CUDA backends.
- CUDA clippy is clean again; the CUDA binding census golden gains the `IndexedMatMul` entry.

## v0.95.2 - 2026-12-14 (PM-allocated; written by pm-assist from the PR body)

- CUDA `IndexedMatMul` binding (`indexed_qmatmul_f32`) for Q4_K, Q6_K and BF16 expert stacks, so a Laguna decode can place expert matmuls on a CUDA pool; BF16 stacks are computed on the host (row 181).

## v0.95.1 - 2026-12-14 (PM-allocated; written by pm-assist from the PR body)

- `Op::View` / `Op::ViewOwned` take their producer's placement, so any device copy goes after them.

## v0.95.0 - 2026-12-14 (PM-allocated; BREAKING: Laguna stacked-weight types and new IndexedMatMul variants (row 181); written by pm-assist from the PR body)

- **Breaking:** `LagunaStackedWeight::words` is a `SharedHostArray` with a `words()` accessor, and `quant_type` is now `format` (`LagunaStackFormat`); `FusedOpParams`, `OpParams` and `IndexedWeights` each gain a variant.
- Laguna expert stacks (Q4_K, Q6_K, BF16) are borrowed from the file mapping. New Vulkan shader `indexed_matvec_bf16`; no CUDA kernel for BF16.
- A held decode plan releases its build-time copy of each weight (GAP-428, partial).
- Batched prefill copies contiguous runs; batched CUDA prefill is still slower than token by token (GAP-427).
- CI: the self-hosted CUDA jobs set `NVCC_APPEND_FLAGS` so CUTLASS kernels compile.

## v0.94.2 - 2026-12-13 (PM-allocated; written by pm-assist from the PR body)

- Batched paged prefill for Qwen3, including quantized Qwen3 (`Qwen3Model::forward_paged_prefill`), used by the paged scheduler under `set_prefill_chunk` (opt-in, off by default).
- Paged decode in the Llama, Qwen3 and Laguna families takes weights from the per-device residency (`seed_resident_weights`).
- New public items: `forward_paged_prefill`, `DeviceKvPool::reserve_run`, `PagedRun`, `seed_resident_weights`.
- Vulkan and prefill speed not measured.

## v0.94.1 - 2026-12-13 (PM-allocated; written by pm-assist from the PR body)

- Separate live `Device::cpu()` values share one weight registry (row 183).
- A Vulkan device holds a constant's host data and the realize uploads it (row 185).
- Docs: internal review records moved out of the repository.

## v0.94.0 - 2026-12-13 (PM-allocated; BREAKING: CpuStorageBytes::align() is 8 while it reads a shared array (row 183); written by pm-assist from the PR body)

- **Breaking:** `CpuStorageBytes::align()` returns 8, not 64, while the storage reads a shared array (64 again once a write has copied it).
- On the CPU, a `Tensor` realize and the `InferenceContext` weight residency read a constant's shared array in place; `realize_many_as` and `realize_split_as` use the residency.
- `DynBackendStorage` gains `shared_host_array`, with a default. New `CpuStorageBytes::from_shared`.
- Not run on CUDA or Vulkan.

## v0.93.0 - 2026-12-13 (PM-allocated; BREAKING: PagedAttn gains a window (rows 178-180); written by pm-assist from the PR body)

- **Breaking:** `FusedOpParams::PagedAttn` and `OpParams::PagedAttn` gain a `window` field. New `paged_attn_windowed`.
- **Fix:** CPU paged attention given a `context_len` shorter than the number of queries in the row now returns an error. Before, the query position underflowed: a build with overflow checks panicked, and one without them let the affected queries attend to every key in the context.
- **Fix:** the portable paged-attention decomposition, with several queries per row, now masks keys after each query, as the CPU kernel does. Before, it masked only keys past `context_len`.
- `LagunaModel` paged decode with a sliding window; the Laguna GGUF loader reads tensors from the file instead of the mapping.
- Not run on CUDA or Vulkan; no real-weight Laguna run.

## v0.92.0 - 2026-12-12 (PM-allocated; BREAKING: LagunaWeights gains a public field (rows 132, 180); written by pm-assist from the PR body)

- **Breaking:** `LagunaWeights` gains the public field `instance`. Also adds `RopePlan::from_frequencies` and `RopeVariant`.
- `DeepSeek2Model::export_latent_cache` / `restore_latent_cache`; BF16 round-trip test for the KV and latent cache states.
- Vulkan `IndexedMatMul` kernels for F32, Q4_K and Q6_K stacks.
- KV-cache decode for `LagunaModel` on the persistent-decode path.
- Not checked: real Laguna or DeepSeek weights, GPU-resident caches, Laguna end to end on Vulkan.

## v0.91.0 - 2026-12-12 (PM-allocated; BREAKING: LatentKvCache export and restore (row 132); written by pm-assist from the PR body)

- New `StateLayer::Latent { slots }` variant and `LatentKvCache::export_state` / `restore_state`. **Breaking:** `StateLayer` is an exhaustive public enum, so a `match` on it needs a `Latent` arm. The byte format version stays 1; older readers refuse the new layer kind.
- Tested on CPU f32. A DeepSeek-V2 model-level export, bf16, GPU-resident caches and real models are not done.

## v0.90.2 - 2026-12-12 (PM-allocated; not breaking: serial and hybrid schedulers save and admit decode state (row 132); written by pm-assist from the PR body)

- `SessionScheduler` and `HybridSessionScheduler` gain `export_session_state` and `add_session_from_state`, capacity-gated like `add_session`. `HybridDecodeModel` gains `export_state` / `restore_state`, which refuse by default, so existing implementors are unchanged; `Qwen3_5Model` implements them.
- Tested on CPU f32 with tiny models. `LatentKvCache` (MLA), bf16, GPU and real-model runs are not done.

## v0.90.1 - 2026-12-12 (PM-allocated; not breaking: save and restore decode state for Lightbulb checkpoints (row 132); written by pm-assist from the PR body)

- Row 132: `fuel_tensor::decode_state_bytes::DecodeState`, a versioned, checksummed byte form of decode state (model tag, position, per-layer f32/bf16 tensors, FNV-1a checksum; truncated, altered or other-version input is refused), and export and restore on every cache the paged and contiguous paths use: `KvCache::export_state`/`restore_state`, `Qwen3_5Model::export_cache`/`restore_cache`, `DeviceKvPool::export_session_state`/`restore_session_state`, `PagedSessionScheduler::export_session_state`/`add_session_from_state`. Additive only.
- Tested on CPU f32 with tiny models; bf16 and GPU read paths are written but never run; `LatentKvCache` (MLA) and admit-from-state on `SessionScheduler` and `HybridSessionScheduler` are not done.

## v0.90.0 - 2026-12-12 (PM-allocated; BREAKING: IndexedMatMul and selected-expert Laguna MoE, QMatMul gemm tiles; written by pm-assist from the PR body)

- New graph op `IndexedMatMul` (a matmul that picks its weight per row) with CPU kernels over Q4_K and Q6_K weight stacks; `LagunaModel` now runs only the experts each token selects. **Breaking:** new `OpKind` / `FusedOpParams` variants (an exhaustive match needs an arm) and a different type for `LagunaFfn::Moe::experts`.
- `QMatMul` dequantizes weight tiles into gemm from 256 rows (row 103).
- Real Laguna weights have not been loaded, BF16 has not been run, and the CUDA consumer of the new variants is not compiled.

## v0.89.6 - 2026-12-11 (PM-allocated; not breaking: Laguna loaders and tokenizer, shared CPU weight storage; written by pm-assist from the PR body)

- `LagunaWeights::load_from_mmapped` (safetensors, sharded or not) and `LagunaModel::from_gguf` load Laguna checkpoints; Q4_0 and K-quant weights stay quantized. Tested on tiny synthetic files; real weights have not been loaded and BF16 has not been run.
- `fuel-loaders`: `laguna` GGUF tokenizer pre-type.
- `InferenceContext` contexts on one CPU `Device` read one copy of each weight, each through its own copy-on-write handle (`FUEL_WEIGHT_RESIDENCY=0` turns it off). On the CPU, a `Const` built from an array the caller still holds reads that array.
- New: `SharedHostArray` and `DynBackendDevice::storage_from_shared_host_dyn` (defaults to `None`). `fuel-backend-contract` now depends on `half`.

## v0.89.5 - 2026-12-10 (PM-allocated; not breaking: LagunaModel prefill on CPU and a serde update; written by pm-assist from the PR body)

- **Added:** `fuel-transformers` LagunaModel prefill on CPU (row 178, second slice), matched against the reference code on a tiny synthetic config. Real Laguna weights have not been loaded and BF16 has not been run.
- **Changed:** `serde_json` floor 1.0.99 -> 1.0.157, the patched version for RUSTSEC-2026-0649, -0650 and -0659; `serde` floor 1.0.171 -> 1.0.230.

## v0.89.4 - 2026-12-10 (PM-allocated; not breaking: YaRN rotary frequencies and top_k_last_dim; written by pm-assist from the PR body)

- **Added:** `fuel-transformers` `models::rope_yarn` (`YarnRopeParams`, `RopeFrequencies`, `yarn_rope_frequencies`) gives YaRN rotary frequencies, including partial rotary, with Transformers credit in `THIRD-PARTY-NOTICES.md`; `fuel-tensor` gains `Tensor::top_k_last_dim`, usable with `gather` for F32 and BF16 values.
- **Changed:** the `fuel-dispatch` executor sizes and tags a contiguous operand copy of a bundled slot with the reader's graph dtype.

## v0.89.3 - 2026-12-10 (PM-allocated; not breaking: CUDA lint cleanup and roadmap rows; written by pm-assist from the PR body)

- Clippy fixes for building with CUDA and without `dev-tools`; the removed items are inside private modules.
- ROADMAP rows 178 to 182 (Laguna).

## v0.89.2 - 2026-12-09 (PM-allocated; not breaking: CUDA lint cleanup; written by pm-assist from the PR body)

- CUDA: clears the clippy warnings on the CUDA dispatch gate (redundant casts, unused imports, dead helpers, doc indentation; some internal verify items are now gated to the builds that use them). No behaviour change intended.

## v0.89.1 - 2026-12-09 (PM-allocated; not breaking: accuracy claims and an adapter-id rule; written by pm-assist from the PR body)

- CUDA: accuracy claims for f16, bf16 and f64 `LayerNormLastDim`, GAP-424.
- `fuel-inference`: a session tagged with a never-loaded `AdapterId` decodes on the base model, and `load_adapter` now refuses an id that was used that way, so an id keeps naming one set of weights.

## v0.89.0 - 2026-12-09 (PM-allocated; **BREAKING**: `fuel-vulkan-backend` exposes vulkane 0.44.0 types; written by pm-assist from the PR body)

- **BREAKING:** vulkane 0.42 -> 0.44.0. `fuel-vulkan-backend` exposes its types in the public API (`VkComponentTypeKHR`, `CooperativeMatrixProperties`, `FitStatus`, `PressureCallbackId`, `PoolHandle`, `DefragmentationPlan`).
- **BREAKING:** the 12 `flash_attn` GLSL kernels are removed from `fuel-kernels-source` and now come from `vulkane-kernels-source` (SPIR-V byte-identical). ROADMAP row 143 part 2.

## v0.88.0 - 2026-12-09 (PM-allocated; **BREAKING**: `fuel-kernels-source` no longer carries 15 shared GLSL sources; written by pm-assist from the PR body)

- **BREAKING:** 15 of the 27 GLSL kernels shared with `vulkane-kernels-source` (the `conv2d_im2col_bf16`, `matmul_*` and `matvec*` files) are removed from `fuel-kernels-source`; `kernels/shared.txt` lists them and `kernels/compile.sh` reads them from `vulkane-kernels-source =0.43.5` (dev-dependency; not in any public item). The 12 `flash_attn_*` files follow. No `.spv` changed.
- ROADMAP row 143 part 1.

## v0.87.0 - 2026-12-09 (PM-allocated; **BREAKING**: return type of a hidden dev tool; written by pm-assist from the PR body)

- **BREAKING:** the hidden `fuel_dispatch::dev_tools::vulkan_f32_accuracy_claims` returns 9 entries instead of 6.
- Vulkan: accuracy claims for f16, bf16 and f64 `LayerNormLastDim` (contract text, verified-ledger records), GAP-424.

## v0.86.1 - 2026-12-09 (PM-allocated; not breaking: additive Vulkan kernel; written by pm-assist from the PR body)

- Vulkan: f16, bf16 and f64 comparisons into a Bool mask (`compare_float` kernel, `compare_float_bytes`), GAP-424. The live-GPU test is skipped on hosted runners.
- GAP-424 note on the unledgered vulkan-slang keys.

## v0.86.0 - 2026-12-09 (PM-allocated; **BREAKING**: `PagedSessionScheduler` is `Send` only for `M: Send + Sync`; written by pm-assist from the PR body)

- **BREAKING:** `PagedSessionScheduler` holds `Arc<M>` views, so it is `Send` only where `M: Send + Sync`.
- Row 152 step one: load a PEFT LoRA adapter as a model view (`with_peft_adapter`, `PeftError`) and select views per session on the paged scheduler. Not tried against a real PEFT file.
- Row 174a: opt-in batched paged prefill (off by default; speed not measured).
- GAP-425: self-hosted job for bge-small and nomic GGUF parity (runs on pushes to `main`).

## v0.85.1 - 2026-12-09 (PM-allocated; not breaking: additive scheduler and Vulkan API; written by pm-assist from the PR body)

- Paged scheduler: prefix reuse at admit keyed by content and adapter, and `fork_session` sharing blocks copy-on-write (CPU only; no consumer wired).
- Vulkan: f32 comparisons into a Bool mask (`compare_f32_bytes`, `compare_f32` kernel). Behaviour change: Vulkan `alloc_bytes` rounds the allocation up to a multiple of 4 bytes.
- ROADMAP rows 150 and 151, GAP-424.

## v0.85.0 - 2026-12-08 (PM-allocated; **BREAKING**: return type of a hidden dev tool; additive device embedding API; written by pm-assist from the PR body)

- **BREAKING:** the hidden `fuel_dispatch::dev_tools::vulkan_f32_accuracy_claims` returns 6 entries instead of 5.
- Row 173 / GAP-424: `embed_on` / `embed_batch_on` on the BERT and nomic GGUF encoders; Vulkan and CUDA parity tests (not run in CI).
- Fused RoPE with no matching CUDA kernel is lowered to primitives; LayerNormLastDim can place on Vulkan and CUDA.

## v0.84.3 - 2026-12-08 (PM-allocated; not breaking: GGUF loader, scripts and tests; written by pm-assist from the PR body)

- Row 173: `BertGguf` reads `tokenizer.ggml.token_type_count` instead of assuming 2, so the bge-m3 GGUF loads; its parity test returns early where the model file is absent (GAP-425).
- `scripts/gpu-run*.ps1` and their tests recopied from gpu-run v5 (holder metadata in `%ProgramData%\gpu-run`).

## v0.84.2 - 2026-12-08 (PM-allocated; not breaking: CPU kernel update, parity tests and docs; written by pm-assist from the PR body)

- CPU: the reduce-max-to backward kernel takes the same maximum as the forward kernel (f32, f64, f16, bf16).
- Row 173: GGUF embedding parity tests for bge-large-en-v1.5 and snowflake-arctic-embed-l; they return early where the model blob is absent.

## v0.84.1 - 2026-12-08 (PM-allocated; not breaking: test support, parity tests and docs; written by pm-assist from the PR body)

- `fuel-test-support`: the GPU-lock guard reads the `gpu-run` lockfile from `%ProgramData%\gpu-run` or `%TEMP%`; a file naming our process id wins over a leftover in the other place. No public API change.
- Row 173: `BertGguf` CPU parity tests against Ollama for all-MiniLM-L6-v2 and mxbai-embed-large-v1 (F16); they skip where the model files are absent. No loader change.
- Docs: ROADMAP row 177 header and the GAP-415 design note status.

## v0.84.0 - 2026-12-08 (PM-allocated; **BREAKING**: CUDA index_select and gather dispatch wrappers return InvalidIndex; written by pm-assist from the PR body)

- **BREAKING:** the CUDA `index_select` and `gather` dispatch wrappers return `InvalidIndex` for an out-of-range index, so a direct dispatch-table call behaves as a graph realize does (GAP-415, ROADMAP row 177). Direct calls check at once and drain the device stream; under the executor the check runs where it did before. The check is skipped inside a graph capture.

## v0.83.0 - 2026-12-07 (PM-allocated; **BREAKING**: DeBERTa FFN uses exact GELU; written by pm-assist from the PR)

- **BREAKING:** `fuel-transformers` DeBERTa FFN computes the exact (erf) GELU, so outputs of every DeBERTa head change; `from_hf_json_str` refuses a `hidden_act` other than `gelu`. Checked on fixtures only.
- DeBERTa-v2 masked-LM head (`DebertaV2ForMaskedLM`, `DebertaV2MaskedLMWeights`) and `--task fill-mask` in the example.
- GAP-357/358: long loader and forward methods split behind unchanged signatures.
- `filelock` 4.3.0 in the marian-mt Python example requirements.

## v0.82.0 - 2026-12-07 (PM-allocated; **BREAKING**: baracuda, vulkane and onemkl types appear in public items; written by pm-assist from the PR body)

- **Dependencies (BREAKING):** baracuda alpha.255 to alpha.256, vulkane 0.40 to 0.42, onemkl 0.8 to 0.9, aocl-blas/aocl-types 0.6 to 0.9, windows-sys 0.61 to 0.101, byteorder 1.5.1, zip 9.9; lock: unpopped 0.75.9, serde_json 1.0.157 (RUSTSEC-2026-0649, RUSTSEC-2026-0650).
- New public item `fuel_ir::atomic_file::write_atomic`, used by the report, telemetry and checkpoint writers, including `VarMap::save`.

## v0.81.1 - 2026-12-07 (PM-allocated; not breaking: new `Tensor::matmul_k_split`, run-versus-read rewording; written by pm-assist from the PR body)

- **Row 172 item 4 (wiring):** `Tensor::matmul_k_split(&other, k_slices)`, a matmul over a caller-stated split of K, built from slice, matmul and add (partials added in ascending slice order). The count is the caller's and is refused at build time unless it divides K; more than one slice may change the bits against the unsplit matmul.

## v0.81.0 - 2026-12-06 (PM-allocated; **BREAKING**: conv epilogue node, dependency batch, dependency types appear in public items; written by pm-assist from the PR body)

- **Dependencies (BREAKING):** baracuda `0.1.0-alpha.252` to `alpha.255`; lock: `unpopped` / `unpopped-vocab` 0.75.6, `baracuda-cuda-emit` 0.75.1. Types of these crates appear in public items.
- **Row 172 item 3 (BREAKING: new `OpKind::Conv2DEpilogue` and `OpParams::Conv2DEpilogue` variants, new `FusedOpParams` variant):** a conv followed by an elementwise region runs as one CPU node; the optimizer offers it as a branch arm. Values are bit-equal to the unfused ops in the tests; speed is not measured.
- **Row 172 items 4 (first step) and 6a:** `fuel_cpu_kernels::split_k::matmul_k_slices_f32`, a reference matmul over a caller-stated split of K (no op uses it); tests pin the MatMul contraction key across batch shapes and operand major-ness.

## v0.80.0 - 2026-12-06 (PM-allocated; **BREAKING**: dependency batch, dependency types appear in public items; written by pm-assist from the PR body)

- **Dependencies (BREAKING):** baracuda `0.1.0-alpha.250` to `alpha.252`, `baracuda-cuda-seam` 0.68 to 0.75, `fireline-grammar` / `fireline-synth` `~0.16` to `~0.19`, `unpopped-vocab` `~0.68` to `~0.75`. Types of these crates appear in public items.

The `fuel-vulkan-*` versions below 0.75.0 and the `fuel-metal-kernels` / `fuel-metal-backend` versions below 0.77.0 are yanked (except the 0.0.0 placeholder of `fuel-vulkan-dispatch`, which contains no code). In them, an out-of-range index was clamped (Vulkan and Metal `index_select`), read past the buffer (Vulkan `gather`) or written past it (Vulkan `scatter_add` / `index_add`); in 0.74.0 the Vulkan dispatch wrappers for `gather` and `index_select` already declined it, but direct backend calls did not. Read from the source of the oldest and newest versions; the Vulkan `gather` and `index_select` reads were also run on two GPUs for 0.19.1 and 0.70.0; the writes and all Metal behaviour were not run; the versions in between were not read. Use 0.75.0 or newer (Vulkan) and 0.77.0 or newer (Metal). Other index paths are not yet covered; see GAP-415 in `docs/gaps.md`.

## v0.79.0 - 2026-12-05 (PM-allocated; **BREAKING**: dependency batch, dependency types appear in public items; written by pm-assist from the PR body)

- **Dependencies (BREAKING):** baracuda `0.1.0-alpha.249` to `alpha.250`, `baracuda-cuda-seam` 0.67 to 0.68, `fireline-grammar` / `fireline-synth` `~0.15` to `~0.16`, `unpopped-vocab` `~0.67` to `~0.68`, `vulkane` 0.36 to 0.40. Manifests and `Cargo.lock` only.

## v0.78.1 - 2026-12-05 (PM-allocated; transfer-cost probe measures small copies and takes the fastest sample; written by pm-assist from the PR body)

- **Row 176:** the transfer-cost calibration probe's smallest size is now 64 B (was 64 KiB), sizes below 64 MiB take 15 samples (was 3), and each point is the fastest sample, not the median.
- `CALIBRATION_SIZES[0]` and the meaning of `CALIBRATION_ITERS` change; `CALIBRATION_ITERS_SMALL` is a new public constant.

## v0.78.0 - 2026-12-05 (PM-allocated; **BREAKING**: `WeightStorage::F16` variant and GGUF encoder settings; written by pm-assist from the PR body)

- **F16 weights (row 173):** `WeightStorage::F16`; `BertGguf` and `NomicBertGguf` can hold F16 weights as F16. F16 speed against F32 is not measured.
- A caller setting to skip L2 normalisation of GGUF embeddings.

## v0.77.0 - 2026-12-05 (PM-allocated; **BREAKING**: Metal index_select declines ids outside the source with InvalidIndex; written by pm-assist from the PR body)

- **GAP-415 (Metal, BREAKING):** `index_select` declines ids outside the source with `InvalidIndex`; the id type's maximum still writes zero. This matches the CPU `Storage` path and Metal `gather`.
- The ids are read on the host before dispatch, which waits for queued work. The cost is not measured.
- Contract text for the Vulkan and Metal index ops is brought up to the current behaviour.

## v0.76.0 - 2026-12-05 (PM-allocated; **BREAKING**: new `Architecture::NomicBert` variant; written by pm-assist from the PR body)

- **nomic-bert GGUF embeddings (row 173):** `NomicBertGguf` loads a nomic-bert GGUF and embeds one input or a padded batch, with a Matryoshka step (layer-norm, then truncate).
- **BREAKING:** new `Architecture::NomicBert` variant, for GGUF `general.architecture = nomic-bert`.

## v0.75.0 - 2026-12-05 (PM-allocated; **BREAKING**: an out-of-range Vulkan scatter_add / index_add write is skipped and returns Ok; written by pm-assist from the PR body)

- **GAP-415 (Vulkan, BREAKING):** an out-of-range `scatter_add` / `index_add` write (f32, f64, f16, bf16) is skipped and returns Ok; in-range elements are applied.
- The `gather` and `index_select` backend methods decline an out-of-range index with `InvalidIndex` themselves, so direct calls behave like dispatched ones.
- Other index paths are not yet covered; see GAP-415 in `docs/gaps.md`. The cost of the added index read on a decode loop is not measured.

## v0.74.0 - 2026-12-05 (PM-allocated; **BREAKING**: Vulkan out-of-range index_select / gather reads are InvalidIndex errors; written by pm-assist from the PR body)

- **GAP-415 (Vulkan, BREAKING):** the `index_select` (f32, f16, bf16, f64) and `gather` dispatch wrappers decline an out-of-range index with `InvalidIndex` before dispatch. Before, `index_select` clamped and `gather` had no bounds check.
- The multi-block argsort fix shipped in 0.69.0 (not 0.68.1); use `fuel-metal-kernels` 0.70.0 or newer.
- Other index paths are not yet covered; see GAP-415 in `docs/gaps.md`. The cost of the added device read on a decode loop is not measured.

## v0.73.0 - 2026-12-05 (PM-allocated; **BREAKING**: a CUDA graph `index_select` / `gather` with an out-of-range index returns `InvalidIndex`; written by pm-assist from the PR body)

- **GAP-415 (CUDA, BREAKING):** a graph `index_select` / `gather` realized on CUDA with an out-of-range index now returns `InvalidIndex`. Before, it returned Ok and the output lane was left as it was (`index_select`) or zero (`gather`).
- A Vulkan test pins today's f16, bf16 and f64 `index_select` clamp.
- Other index paths are not yet covered; see GAP-415 in `docs/gaps.md`. The cost of the added sync on a decode loop is not measured.

## v0.72.0 - 2026-12-05 (PM-allocated; **BREAKING**: new `Architecture::Bert` variant; written by pm-assist from the PR body)

- **GGUF BERT embeddings on the CPU (ROADMAP row 173):** `BertGguf::from_gguf`, `embed`, `embed_batch`, the `EmbeddingModel` trait with `Pooling`, and `Architecture::Bert` for GGUF `general.architecture = bert`.
- **BREAKING:** lazy BERT takes its FFN activation from the config (`BertConfig.hidden_act`).
- The unused `chrono` line in `fuel-examples` is removed.
- **Not run (the lane's words):** CUDA or Vulkan on this head.

## v0.71.0 - 2026-12-04 (PM-allocated; **BREAKING**: dependency bump, dependency types appear in public items; written by pm-assist from the PR body)

- **Dependencies (BREAKING):** baracuda `0.1.0-alpha.249`, baracuda-cuda-seam 0.67, fireline-grammar / fireline-synth `~0.15`, unpopped-vocab `~0.67`.
- **GAP-410 (Metal):** tests and contract docs record norm, attention, rope, indexing and argsort subnormal behaviour.

## v0.70.0 - 2026-12-04 (PM-allocated; **BREAKING**: Metal index ops handle ids outside the source as the CPU backend does; calls that returned `Ok` before can now return an error; written by pm-assist from the PR body)

- **GAP-415 (Metal slice):** `gather` declines with `InvalidIndex` (the id type's maximum still writes zero) and now waits for queued work; `scatter`, `scatter_add` and `index_add` skip the write; `index_select` still clamps; `MetalStorage` declines operand shapes that do not match. No dependency changes.

## v0.69.0 - 2026-12-04 (PM-allocated; **BREAKING**: the CPU `Storage` / dyn path of `index_add` / `scatter_add` skips an out-of-range write instead of returning an error; written by pm-assist from the PR body)

- **GAP-415 (KISS-OPS-6.11-0005):** the CPU `Storage` / dyn path now matches the dispatch path. The set form of `scatter` still returns an error. No signature changes; GAP-415 stays open for the other backends.

## v0.68.1 - 2026-12-04 (the change that shipped in 0.69.0; PM-allocated; written by pm-assist from the PR body)

- **GAP-422:** `fuel-metal-kernels` multi-block argsort orders F32, F16, BF16, U8, U32 and I64 keys. No public signature changes; CUDA and Vulkan are untouched.
- Before 0.69.0 (0.19.1 to 0.68.0), `fuel-metal-kernels` multi-block argsort (long rows) ordered only F32 keys correctly; F16, BF16, U8 and U32 keys came back misordered or without a valid permutation and I64 keys returned an error; fixed in 0.69.0 for every supported key type. The `fuel-metal-kernels` versions up to 0.69.0 are yanked: use 0.70.0 or newer. This concerns the Metal backend only.

## v0.68.0 - 2026-12-03 (PM-allocated; **BREAKING**: CPU dispatch-path `index_add` / `scatter_add` skip an out-of-range source element instead of returning an error; written by pm-assist from the PR body)

- **GAP-415 (CPU write slice, KISS-OPS-6.11-0005):** f32, f64, bf16 and f16. No signature changes; other backends are unchanged and GAP-415 stays open for them. **Correction (2026-12-03):** this holds for the dispatch (graph) path only. The CPU `Storage` / dyn path (`ops.rs` `IndexAdd` and the `Scatter` add case) still returns an error on an out-of-range index; that fix is not in 0.68.0. The Vulkan f32 `index_select` out-of-range clamp is pinned as a known divergence.
- **GAP-421:** adds `fuel_ir::Error::root_cause`; the `TopologyChanged` rebuild arms match through `Context` / `WithBacktrace` / `WithPath`.
- **GAP-419:** the CUDA determinism audit waits for the background thread's first GEMM before measuring; the row stays open, not yet measured on the runner.
- **Not run clean (the lane's words):** `clippy -D warnings` on `fuel-cuda-backend` fails on lines this PR does not change; no CI job lints that crate.

## v0.67.0 - 2026-12-03 (PM-allocated; **BREAKING** hotfix: weights loaded from GGUF files that declare `llama` change; written by pm-assist from the PR body)

- **GGUF attention rows:** `QuantizedLlama3Model::from_gguf` restores the `attn_q` / `attn_k` output row order (and biases) when the file declares `general.architecture = llama`. Other declared architectures, and files that declare none, load as before. No public signature changes. Fixes #749.
- Before 0.67.0, `QuantizedLlama3Model::from_gguf` loaded `llama` GGUF attention query/key rows in the file's stored order, so such models answered worse than the same model as safetensors; safetensors loading and non-llama architectures were never affected; 0.67.0 restores the order. What was run: the pre-fix code on the CPU (a test that failed before the fix). What was read: the source of the 28 published `fuel-transformers` versions from 0.19.1 to 0.66.0, none of which has the row restore; those versions were not run.
- **Not run (the lane's words):** no real checkpoint, no CUDA or Vulkan. Other architecture loaders (SmolLM3 and others) were not checked.

## v0.66.0 - 2026-12-03 (PM-allocated; **BREAKING**: `fuel-datasets` public items now name `fuel_hub` types where they named `hf_hub` types; written by pm-assist from the PR body)

- **hf-hub 1.0:** a new workspace crate `fuel-hub` (blocking `Api` / `Repo` / `ApiRepo { get, list_files }` plus `Api::with_cache_dir`) wraps it; call sites move from `hf_hub::` to `fuel_hub::`; the cache layout and location are unchanged. `fuel-hub` needs its first crates.io publish before its dependants.
- **Dependency policy:** `deny.toml` gains a dated ignore for RUSTSEC-2026-0542 (`humantime`, unmaintained, no fixed version; via `hf-xet`), expiring 2026-12-18.
- **Not run (the lane's words):** no CUDA or Vulkan feature build was run on this head.

## v0.65.0 - 2026-12-02 (PM-allocated; **BREAKING**: baracuda types re-exposed in the public API move with the crates, alpha.242 to alpha.245; written by pm-assist from the diff and the lane's PR body)

- **Dependency take:** the `baracuda-*` pins move from `0.1.0-alpha.242` to `0.1.0-alpha.245`; `fuel-cuda-backend` capture calls `warm_dense_gemm_handle` before the stream capture; `fuel-model-llama` CUDA lib tests share one device. Public items naming a baracuda dependency are listed in PR #747.
- **Not run (the lane's words):** Clippy was not run on the `cuda` feature; GAP-421 (a typed error match fails when `RUST_BACKTRACE` is set) is recorded, not fixed.

## v0.64.1 - 2026-12-02 (allocated by the gate; dependency majors, no public API change)

- Dependencies: `minijinja` 3.1 and `enterpolation` 0.3 (used only inside `fuel-examples`, which has `publish = false`; no public item of any published crate names either), and `rstest` 0.29 (a dev dependency). No public API change. `docs/gaps.md` carries the provisional GAP-420 row.

## v0.64.0 - 2026-11-29 (PM-allocated; **BREAKING**: dependency types re-exposed move with their crates: baracuda alpha.242, fireline 0.14, unpopped-vocab 0.66, vulkane 0.36; manifest and lock only, no source change; written by pm-assist from the diff and the lane's READY)

- **Dependency take (the one chain on 0.66):** the `baracuda-*` crates move from `0.1.0-alpha.231` to `0.1.0-alpha.242`, `unpopped-vocab` from `~0.61.2` to `~0.66` (the lock takes `unpopped` and `unpopped-vocab` 0.66.14), `fireline-grammar` and `fireline-synth` from `~0.12` to `~0.14` (0.14.3) and `vulkane` from `0.34.1` to `0.36` (0.36.0). The change is `Cargo.toml`, `fuel-vulkan-backend/Cargo.toml` and `Cargo.lock` only: no source file changes, and the workspace builds unchanged on the three shapes the lane checks (workspace, vulkan, cuda + jit + jit-synth).
- **Why BREAKING:** fuel re-exposes types of these crates in its public API (the lane's list, in the PR body: `CublasHandle(pub baracuda_cublas::Handle)`, the baracuda `Event` and `baracuda_kernels_sys` re-exports, fireline re-exports, an `unpopped_vocab::OperandDesc` field, and vulkane public types), so a consumer that names them must move to the same versions. A fresh resolve gives one copy of each family (`cargo tree -d` lists no duplicate of baracuda, fireline, unpopped, vulkane, vulkan_gen or fishstringer; control: it lists other duplicates).
- **Not run (the lane's words):** the CUDA device job on this branch (it runs after the merge) and any GPU test; device job status: not green, one test, under investigation. 20 checks pass by name; fuel-ir 22 result lines, 231 passed, 0 failed.

## v0.63.3 - 2026-11-29 (PM-allocated; additive: half-precision CUDA index kernels (cuda-half-index-r4); written by pm-assist from the diff and the lane's READY)

- **cuda-half-index:** adds the half-precision CUDA index kernels: two macro-generated `pub fn`s in `fuel-cuda-backend/src/baracuda/indexing.rs` and `fuel-cuda-dispatch/src/baracuda_dispatch.rs` that name only fuel types (`CudaStorageBytes`, `Storage`, `Layout`, `OpParams`; the lane's read), the kernel contract `indexing.fkc.md`, the dispatch census golden, the verified-ledger JSON and `link.rs`, plus `baracuda_half_index_live.rs` (live tests). No dependency version moves. The KISS clause ledger gains three Record rows (KISS-OPS-6.11-0004/-0005/-0015) and two bare citations in `docs/gaps.md` are qualified (the first CI run was red on `every_cited_clause_has_a_ledger_row`; fixed, then green).
- **Not run / not green (the lane's words):** the CUDA device job was not run on this head; the live tests ran locally only (3/3 under gpu-run on baracuda alpha.231); a local `cargo check --all-targets` of fuel-dispatch, fuel-cuda-backend and fuel-cuda-dispatch (cuda + jit + jit-synth) exited 0 on the pre-rebase head. 19 checks pass by name on the re-run.

## v0.63.2 - 2026-11-29 (PM-allocated; no Rust or dependency change: GAP-418 part 2, device workflow fixes + docs; written by pm-assist from the diff)

- **GAP-418 / GAP-416:** `.github/workflows/device-tests.yml` gains (nothing removed: 0 `needs`/`if`/`continue-on-error` lines dropped): `fuel-cuda-dispatch/jit` in both CUDA feature lists, a PATH print, the newest cuDNN runtime dir on `GITHUB_PATH`, and a floor step requiring the ten GAP-418 tests (3 + 7) to be listed from cargo's JSON (at least 50 test executables, a self-check). ROADMAP and `docs/gaps.md` updated (GAP-416/419, Known-red). No Rust source or dependency change; the ten tests themselves moved in 0.63.1.
- **Not run / not green (the lane's words):** the JSON floor (the last workflow commit) has not run on the device runner; the CUDA job is not green (one access violation in llama `token_invariance_census_cuda`, in the PR body and ROADMAP Known-red). 19 other checks pass by name; fuel-ir 22 result lines, 231 passed, 0 failed.

## v0.63.1 - 2026-11-29 (PM-allocated; additive: GAP-418 part 1, the ten CUDA tests move to where `install_global()` is callable; written by pm-assist from the diff)

- **GAP-418:** the ten CUDA tests that compiled empty on the device runner (`jit_probe_live.rs` 3, `jit_ingest_live.rs` 7) move to `fuel-cuda-dispatch/tests`, each with `install_global()` and `require_gpu_run_lock()` and `#[ignore]` with a reason (live CUDA device); their old bodies leave `fuel-dispatch/src`. A hidden `fuel_dispatch::jit_test_exports` module re-exports fuel's own items for them (dev-tools, semver-exempt: additive). No dependency version moves. The device workflow fixes are part 2, a separate PR.
- **Not run on the device runner at this head (the lane's words):** the ten run on the runner only with part 2's feature-list change (they passed 3 + 7 in run 46188845263 with it); the CUDA device job is not green (one access violation in `token_invariance_census_cuda`, untested candidate cause in the PR body). 19 other checks pass by name; fuel-ir 22 result lines, 231 passed, 0 failed.

## v0.63.0 - 2026-11-28 (PM-allocated; **BREAKING**: `fuel-kiss-ref-backend` re-exports a kiss-ref-core type; kiss-ref-core/kiss-ops-vocab/kiss-classify-vocab 0.4 -> 0.6 and mlmf-* 0.11.49 -> 0.12; written by pm-assist from the diff)

- **Breaking (dependency re-pin, GAP-417 own-crates group):** `kiss-ref-core`, `kiss-ops-vocab` and `kiss-classify-vocab` `0.4` -> `0.6` (0.6.2), `mlmf-core`, `mlmf-safetensors`, `mlmf-gguf`, `mlmf-source-file` and `mlmf-awq` `0.11.49` -> `0.12` (0.12.3); the lock moves 9 packages. `fuel-kiss-ref-backend/src/reference.rs:14` has `pub use kiss_ref_core::{DiffReport, Tolerance};`, so a consumer that names those types through kiss-ref-core itself gets a different crate version: Breaking by the rule of 0.60.0, 0.61.0 and 0.62.0 (git grep over all non-test `*.rs` at main for `pub` items naming each crate: kiss_ref_core 1 (that line), kiss_ops_vocab 0, kiss_classify_vocab 0, mlmf 0; no other public signature names them). Lane's evidence (PR body, not re-run by me): the kiss-ref 0.5.0/0.6.0 and mlmf 0.12.0 breaking items read verbatim and none named by fuel (0 hits with controls); one copy each (`cargo tree -d` empty for kiss*/mlmf*/unpopped*/fireline*); ws + jit-shape checks 0 source changes; tests 113/0 (affected crates), 27/0 (fuel-dispatch kiss ulp), fuel-ir 231/0; no device test applies.

## v0.62.0 - 2026-11-28 (PM-allocated; **BREAKING**: `fuel-vulkan-backend` takes vulkane 0.16.0 -> 0.34.1 and exposes vulkane types in its public API; written by pm-assist from the diff)

- **Breaking (dependency re-pin):** `vulkane` `0.16.0` -> `0.34.1` (0.34.3 is the newest on crates.io, read 2026-11-28), in `fuel-vulkan-backend/Cargo.toml` only; the lock moves vulkane and vulkan_gen. `fuel-vulkan-backend` re-exposes vulkane types in public signatures (`vulkane::safe::FitStatus`, `PressureCallbackId`, `PoolHandle`, `DefragmentationPlan`, `CooperativeMatrixProperties`, and `vulkane::raw::bindings::VkComponentTypeKHR` fields: git grep over all non-test `*.rs`, 5 `pub` lines naming `vulkane` plus 4 public fields), so a consumer that names those types through vulkane itself gets a different crate version: Breaking by the same rule as 0.60.0 and 0.61.0 (a jump of 18 vulkane minors). Lane's evidence (PR body): `none of the vulkane items fuel names is in a breaking CHANGELOG entry` (grep with control), one copy of unpopped/-vocab (0.61.10) and fireline (0.12.0) unchanged, ws + vulkan-shape checks exit 0 with 0 source changes, fuel-ir 231/0; DEVICE on the runner (run 46162173153 at 48ffd33a2): Vulkan job SUCCESS, 81 binaries / 1810 passed / 0 failed = the 0.16.0 baseline; the CUDA job of that run is red for the known GAP-416 reasons, unrelated (stated in the PR body: not verified by me).

## v0.61.1 - 2026-11-28 (PM-allocated; non-breaking: `fuel-aocl-cpu-backend` takes aocl-blas and aocl-types 0.5 -> 0.6 (lock 0.6.1); written by pm-assist from the diff)

- `Cargo.toml`: `aocl-blas` and `aocl-types` `0.5` -> `0.6` (0.6.1 is on crates.io, read 2026-11-28; 0.6.0 made `?gemm_pack`, `?gemm_compute`, `cgemm3m` and `zgemm3m` return `Result<()>`: the aocl-blas 0.5.x pack/compute faults the PM yanks). Not Breaking: no `pub` item of a fuel crate names an aocl type (git grep over all non-test `*.rs` at main for `pub use/type/fn/struct/enum/trait` naming `aocl_blas`, `aocl_types` or `aocl_blas_sys`: 0 hits; control: the same shape for onemkl finds 1, the known `fuel-mkl-cpu-backend` re-export) and fuel calls none of the changed functions (0 hits; the lane: control 5 `aocl_blas::gemm` calls). Lane's checks (see the PR body): one copy of aocl-blas/-types/-blas-sys 0.6.1, ws check, backend check with 0 source changes, aocl tests 4/0, fuel-ir 231/0.

## v0.61.0 - 2026-11-28 (PM-allocated; **BREAKING**: the mkl/aocl backends take onemkl 0.8 and aocl-blas/-types 0.5; `fuel-mkl-cpu-backend` re-exports onemkl types; written by pm-assist from the diff)

- **Breaking (dependency re-pin):** `onemkl` `0.6` -> `0.8` (0.8.1 is on crates.io), `aocl-blas` and `aocl-types` `0.2` -> `0.5` (0.5.4 on crates.io); the lock moves 7 packages (onemkl and onemkl-sys 0.8.1, aocl-blas, -types, -sys 0.5.4 and their dependencies). `fuel-mkl-cpu-backend` re-exports `onemkl::service::{IsaLevel, ThreadCountGuard}` (`src/lib.rs:53`), so a consumer that names those types through onemkl itself gets a different crate version: Breaking by the same rule as 0.60.0 (fireline re-exports). The lane's backend check had 0 source changes. This lets the onemkl 0.1.0..0.7.1 and aocl 0.2.x yanks (board 528, CireSnave's) proceed without breaking fuel. Lane's checks (see the PR body): ws check, backend check, mkl 5/0 and aocl 4/0 under the PATH recipes, fuel-ir 231/0.

## v0.60.0 - 2026-11-27 (PM-allocated; BREAKING: takes baracuda 0.1.0-alpha.231, cuda-seam 0.61.0, unpopped-vocab 0.61.10 and fireline 0.12, whose types fuel re-exports; written by pm-assist from the lane's PR body and diff)

- **Breaking (dependency re-pin):** `baracuda` alpha.231, `cuda-seam` 0.61.0, `unpopped-vocab` 0.61.10, `fireline` 0.12, `onemkl` 0.6.1 and the lock lags; fuel re-exports fireline types, so a consumer must take fireline 0.12 too. Not in this release: vulkane, onemkl 0.6.5 and the unpopped 0.62/0.63 take.
- **device-tests.yml fixed** and the first real run of the previously ignored device suites (GAP-416/418/419): Vulkan 1810 passed / 0 failed on 81 binaries; CUDA 1435 passed / 11 failed on 86 (run 46069546492). The device job is `workflow_dispatch` only and is EXPECTED RED until the 11 listed in the PR body are fixed; nothing is `#[ignore]`d.

## v0.59.0 - 2026-11-27 (PM-allocated; BREAKING: takes baracuda 0.1.0-alpha.217, cuda-seam 0.60.0, unpopped-vocab 0.60.23 and fireline 0.11, whose types fuel re-exports)

### Changed

- Dependencies: `baracuda` 0.1.0-alpha.217, `cuda-seam` 0.60.0, `unpopped-vocab` 0.60.23 (the highest on crates.io), `fireline` 0.11 (fuel re-exports `fireline_grammar` types in `fuel-graph` `jit.rs` and `fuel-dispatch` `fkc/shape_expr.rs`, so this is a breaking take). One copy each of `unpopped-vocab`, `fireline-grammar` and `fireline-synth` in the tree. `jit_adopt` declines the seven new `ElementKind`s by name, with a test (6/6).
- Not run: any GPU test of the new baracuda kernels. baracuda alpha.218 to alpha.220 are merged and unpublished; the half Gather/ScatterAdd binding is a later slice.

## v0.58.4 - 2026-11-27 (PM-allocated; tests and docs only: Vulkan sign/step NaN live test, GAP-411/412/413 rows; not breaking)

- A Vulkan sign/step NaN live test: the RTX 4070 returns 0 and the AMD 610M returns 1 for `sign(NaN)`, pinned per adapter; hosted CI skips it by name in `rust-ci.yml`. GAP-411 is closed by the CUDA sign slice (0.58.1), and GAP-412 and GAP-413 rows are added. No source change.

## v0.58.3 - 2026-11-27 (PM-allocated; takes aocl-blas and aocl-types 0.2.5; not breaking)

### Changed

- `aocl-blas` and `aocl-types` 0.2.4 to 0.2.5 (manifest and lock only). Not breaking: a multi-line search for public items naming aocl or `Trans` finds only `register_aocl_cpu_kernels` and `probe_aocl_loadable`, whose signatures use fuel types. `cargo check --locked --all-targets -p fuel-aocl-cpu-backend` passes; the AOCL tests were not run (no AOCL DLLs on PATH).

## v0.58.2 - 2026-11-27 (PM-allocated; docs only: ROADMAP row 173 and the embedding GGUF design note; not breaking)

- Design note for loading embedding GGUF models and ROADMAP row 173, with the provenance rows. No code change.

## v0.58.1 - 2026-11-27 (PM-allocated; additive: CUDA sign for f16, bf16 and f64 (GAP-411 slice 1); not breaking)

### Added

- CUDA `sign` bindings for f16, bf16 and f64 (GAP-411 slice 1), measured on the RTX 4070 (8/8, plus `gelu_tanh` 4/4); three new rows in the CUDA binding census golden; three new verified-kernel ledger records for the `sign_half` kernels (the wider CUDA ledger drift is recorded as GAP-414, not fixed). CUDA live tests run under `gpu-run`, not in hosted CI.

## v0.58.0 - 2026-11-27 (PM-allocated; BREAKING: takes onemkl and onemkl-sys 0.4.5, whose `IsaLevel` and `ThreadCountGuard` fuel-mkl-cpu-backend re-exports)

### Changed

- `onemkl` and `onemkl-sys` 0.3.8 to 0.4.5 (pin `0.4`); `Cargo.toml` and `Cargo.lock` only. `fuel-mkl-cpu-backend` re-exports `onemkl::service::{IsaLevel, ThreadCountGuard}`, which differ between the two onemkl lines, so this is a breaking take by the dependency-take rule. Local check and the five backend tests passed; cross-target and `fuel-tensor --features onemkl` were not run (no SDK in hosted CI).

## v0.57.1 - 2026-11-26 (PM-allocated; kernel sources and tooling only; not breaking)

### Changed

- `fuel-kernels-source/kernels/compile.sh` gains `--target-env` sidecar and `--check`; seven GLSL sidecar lines record how each flash-attention SPIR-V reproduces (32/32 with glslang 16.2.0 on the source branch); GAP-407 row text. No `.spv` and no Rust change.

## v0.57.0 - 2026-11-26 (PM-allocated; BREAKING: `sample_logits` and `spec_argmax` return `Result`; NaN row = typed Err)

### Fixed

- `fuel::lazy::sample_logits` (greedy, and `Temperature` with `temp <= 0` or NaN) picked a token from a row containing NaN (`max_by(partial_cmp -> Equal)` treats NaN as a tie) and the LAST index on a tie. **This was a published silent wrong result:** every published `fuel-tensor` carries it, from the oldest (0.19.1) to 0.56.1 (read from the 17 `.crate` files on crates.io: `sample_logits` with `max_by(partial_cmp -> Equal)` in each; earlier `fuel-core` publishes were not read). Callers in this workspace: `fuel-inference` (`sample_next`, the legacy path), `fuel-model-llama`, `fuel-model-phi`, `fuel-transformers` (`lazy_deepseek2`) and the `gemma-lazy` example. It now follows the `sample_argmax` contract (cluster ruling 2026-11-26): an empty row or a NaN anywhere in the row is a typed `Err`, ties take the FIRST index, `+inf`/`-inf` are ordinary values for greedy; the `Temperature` path also refuses any non-finite logit, as `sample_with_params` does. `spec_argmax` follows the same rule. `fuel-inference`'s legacy path (a session with no `SamplingParams`) therefore returns an `Err` on a NaN row instead of a garbage token.

### Breaking

- `sample_logits(..) -> u32` is now `-> fuel_ir::Result<u32>` and `spec_argmax(..) -> u32` is now `-> fuel_ir::Result<u32>`: callers add `?`.
- **Greedy tie-break flips from the last tied index to the FIRST** (the torch convention). Lightbulb's golden outputs for tied-logit rows change; regenerate them.

## v0.56.1 - 2026-11-26 (PM-allocated; CI only; not breaking)

### Added

- `.github/workflows/metal-shader-check.yml`: a hosted macOS job that compiles the Metal shaders and runs the device probe (no probe-branch push trigger). No crate code changes.

## v0.56.0 - 2026-11-26 (PM-allocated; BREAKING: takes unpopped-vocab 0.58 and fireline-grammar 0.9, whose types fuel re-exports; first published version of the 0.53.0 to 0.55.2 content)

**This is the first published version carrying the content of the sections 0.53.0, 0.54.0, 0.55.0, 0.55.1 and 0.55.2 below (none of them was published; each is superseded by this one). Read those sections for the changes; the Breaking items in 0.53.0, 0.54.0 and 0.55.0 apply to this release.**

### Changed

- Dependencies: `unpopped-vocab` 0.58, `fireline-grammar` 0.9 (fuel re-exports `OpAttrs`, `OpTag`, `PatternNode` and `shape_expr::*`, so this is a breaking take), `baracuda` 0.1.0-alpha.209 (cuda-seam 0.58). `Cargo.toml` and `Cargo.lock` only; the CUDA census is byte-identical to its golden.


## v0.55.2 - 2026-11-26 (not published; superseded by 0.56.0)

### Changed

- A rebuilt topology snapshot inherits the transfer calibration instead of probing again (`fuel-dispatch` topology, `fuel-hardware` transfer cost); a new test pins that the probes run once.

## v0.55.1 - 2026-11-26 (not published; superseded by 0.56.0)

### Added

- CUDA `TopKLastDim` (f32/f64) bound to baracuda's block-bitonic `topk` (`n <= 1024`, `k <= 64`; an over-cap shape is a typed `Err`, there is no per-shape decline: GAP-401). It follows the `torch.topk` convention the CPU kernel pins (NaN largest, ties lower index first): measured on the RTX 4070 at baracuda alpha.199, the two pinned vectors and 3840 random NaN/tie rows (10 shapes up to `n = 1024`, `k = 64`) equal the CPU kernel. At baracuda alpha.186 they did not (GAP-402), which is why item 2 shipped CPU-only. `MatMulTopK` stays CPU-only.
- CUDA live tests (not in hosted CI; run under `gpu-run`): the NaN spec vectors through every CUDA arg/reduce binding (160/160 at alpha.199, baseline alpha.188 80/160; the four +-0 vectors follow the first-seen-zero rule), `Tensor::var` through the CUDA realize path (7/7), FlashAttn on the reachable decode rows (f16/bf16: 8/8; the multi-row, windowed and fully-masked cases are UNREACHABLE: Fuel binds only `flash_decoding`, GAP-409), `sign(NaN)`/`step(NaN)` = 0 (KISS 6.2-0009). The CUDA binding census golden moves 476 -> 478 (the two TopKLastDim bindings).

### Changed

- Dependencies (Cargo.lock only): the baracuda family 0.1.0-alpha.186 -> alpha.199 (21 packages); `baracuda-cuda-emit` stays 0.56.13. CUDA arg_reduce and value reduce max/min now propagate NaN on the device (the CPU rule), `reduce_max_to` included: nothing in the 34 `fuel-cuda-dispatch` test targets relied on the old NaN-ignoring behaviour (214 passed, `--include-ignored`, alpha.199; `jit_synth_kernel_live`, a separate feature shape, not run).

## v0.55.0 - 2026-11-26 (not published; superseded by 0.56.0)

### Breaking

- `fuel-metal-kernels`: the Metal binary `maximum`/`minimum` kernels and the `max`/`min` value reduces (f32/f16/bf16, including the simd-group path) now PROPAGATE a NaN (a NaN in either operand, or anywhere in the reduced row, gives NaN), as `KISS-Ops 6.11-0002` and the CPU kernels do. Before, they returned the non-NaN operand / the max of the finite elements: the shaders compile with fast math ON by default, which folded `a > b ? a : b` and `fast::max` into a NaN-ignoring max. The NaN test is by bit pattern (`nan_bits` in `binary.metal`, `arg_is_nan` in `reduce.metal`). Measured on the hosted macOS runner's `Apple Paravirtual device` (not physical hardware): 5 of 19 audit cases diverged before, 19 of 19 agree after, and the whole `fuel-metal-kernels` lib suite passes (65 tests). Any model that fed NaN through a Metal softmax-max, layer-norm max or an elementwise max now gets NaN where it previously got a finite value.

- **Also part of this release (0.53.0 and 0.54.0 were never published; crates.io goes from 0.47.32 to 0.55.0):**

  - From 0.54.0:

- `fuel-graph`: the decomposed / backward-recompute `FlashAttn` (`recompute_probs`, `recompute_probs_recipe`) masks causal and window positions with a `MaskedFill(-inf)` SELECT under a `Ge` predicate built from `Iota` alone, replacing the additive `score + (-inf)` `Triu`/`Tril` bands. The additive form turned a NaN or +inf score at a MASKED-OUT position into NaN (`inf + -inf`) and the softmax spread it over the row, so the decomposed path disagreed with the fused CPU kernel and Vulkan GLSL (which skip inadmissible keys before scoring), and a masked-out K NaN poisoned the backward gradients too (aMusedPip review of #715, M1). A fully masked row (zeros) is now decided from the mask alone, so contract (1) takes precedence over (2): a NaN Q on a row that attends nothing is zeros on both paths. Graph shape changes: no `Triu`/`Tril` nodes in the decomposition; `Ge` + `MaskedFill` instead.
- `fuel-tensor`: `Tensor::var` / `var_keepdim` return a typed error for a NaN `correction` (the zero-clamped divisor had turned a NaN result into `inf`; aMusedPip L2).

- Includes everything in 0.53.0 below, which was never published (superseded by this release); crates.io goes from 0.47.32 straight to 0.54.0. The 0.53.0 Breaking entries, repeated here so a reader upgrading from 0.47.32 sees them in one place:

- `fuel-cpu-backend`: `argmax_dim_*` / `argmin_dim_*` (f32/f64/bf16/f16) now follow the torch NaN convention: a NaN WINS, for argmax and argmin alike, and the FIRST NaN's index is returned (an all-NaN row is index 0). Before, a NaN was ignored unless it sat at index 0 (`new > best` with element 0 as the initial best), so the result depended on where the NaN sat: `[1,NaN,0,5]` was (argmax 3, argmin 2), now (1, 1); `[1,5,NaN]` was (1, 0), now (2, 2). With no NaN nothing changes: ties take the first index and `-0.0 == +0.0`.
- `fuel-cpu-backend` / `fuel-graph`: `FlashAttn` follows one contract on masked and NaN rows, on the fused CPU kernel and on the decomposed (softmax) recipe: (1) a FULLY MASKED row (no key admitted by causal/window) is ZEROS (the flash/inference convention; the fused kernel already did this, the DECOMPOSITION returned NaN and now returns zeros: a `MaskedFill[0]` select on rows whose post-mask row max equals the all -inf constant's); (2) a NaN in Q, or in K/V at a position the query attends, makes that output NaN. **Before, the fused CPU kernel returned ZEROS for a NaN query row** (all scores NaN, row max stayed -inf, row skipped): the NaN was swallowed. Now it is NaN (BREAKING for any caller that relied on the swallow); (3) a NaN in a V row whose key is MASKED OUT for a query is UNSPECIFIED (the fused CPU kernel ignores it; the dense decomposition and the Vulkan kernel propagate it): no test pins either, the row must not crash and, if not NaN, must equal the NaN-free reference. The imperative `recompute_probs` (the FlashAttn backward V-variant) carries the same select, so a fully masked row's gradient is 0, not NaN. CUDA/Vulkan/Metal attention are not changed here (CUDA waits on baracuda E0k).
- `fuel-tensor`: `Tensor::var` / `var_keepdim` divide by `max(0, n - correction)` (the torch rule). Before, `correction > n` gave a finite, possibly NEGATIVE variance (`[1,3]` with `correction = 3` was `-2.0`; `[5]` with `correction = 2` was `0.0`). Now: `correction == n` is NaN (0/0), `correction > n` is `inf` (NaN when the sum of squared deviations is 0), never negative. `correction < n` is unchanged. Every backend inherits the rule through the recipe (mean/sub/sqr/sum/mul_scalar); only CPU is measured. The `var_keepdim` doc comment's claim that `correction >= n` is non-finite was true only for `==`.
- `fuel-transformers`: greedy decoding (`LogitsProcessor` with `Sampling::ArgMax`, `sample_argmax`) now returns a typed error when the logit row contains a NaN (the model produced NaN: no token is picked silently), and ties take the FIRST index. Before: `max_by(total_cmp)` returned the LAST tied index and the last NaN, and skipped a sign-bit NaN. Consumers that sample greedily (lightbulb) must handle the new `Err`. Other strategies (multinomial, top-k/top-p, Gumbel) are unchanged and do not check for NaN.
- Downstream effect: any caller that took the argmax of NaN-bearing logits (greedy sampling, top-1 paths) now gets the NaN's index instead of the best finite one. That is torch's behaviour; it makes a NaN visible instead of masking it.
- Metal `argmax`/`argmin` (`fuel-metal-kernels` `reduce.metal`, the `indexed<T>` comparator): a NaN now wins and the first NaN's index is returned, the spec rule (before: a NaN was ignored). **Measured on the hosted macOS runner's `Apple Paravirtual device` (2026-11-25, GitHub Actions, fast math at the runtime default): the 10 spec vectors x f32/f16/bf16 x argmax/argmin = 60 of 60 agree with the spec; the SAME vectors on the old comparator diverge in 30 of 60 (control).** A paravirtual GPU is not a physical Apple GPU, so it is not claimed for hardware; text-level tests in `fuel-metal-kernels` pin the comparator source and `fuel-metal-kernels` `argmax_argmin_nan_spec_vectors` runs the vectors wherever a device exists. The NaN test is by bit pattern because the shaders compile with fast math on.

  - From 0.53.0:

- `fuel-cpu-backend`: `argmax_dim_*` / `argmin_dim_*` (f32/f64/bf16/f16) now follow the torch NaN convention: a NaN WINS, for argmax and argmin alike, and the FIRST NaN's index is returned (an all-NaN row is index 0). Before, a NaN was ignored unless it sat at index 0 (`new > best` with element 0 as the initial best), so the result depended on where the NaN sat: `[1,NaN,0,5]` was (argmax 3, argmin 2), now (1, 1); `[1,5,NaN]` was (1, 0), now (2, 2). With no NaN nothing changes: ties take the first index and `-0.0 == +0.0`.
- `fuel-cpu-backend` / `fuel-graph`: `FlashAttn` follows one contract on masked and NaN rows, on the fused CPU kernel and on the decomposed (softmax) recipe: (1) a FULLY MASKED row (no key admitted by causal/window) is ZEROS (the flash/inference convention; the fused kernel already did this, the DECOMPOSITION returned NaN and now returns zeros: a `MaskedFill[0]` select on rows whose post-mask row max equals the all -inf constant's); (2) a NaN in Q, or in K/V at a position the query attends, makes that output NaN. **Before, the fused CPU kernel returned ZEROS for a NaN query row** (all scores NaN, row max stayed -inf, row skipped): the NaN was swallowed. Now it is NaN (BREAKING for any caller that relied on the swallow); (3) a NaN in a V row whose key is MASKED OUT for a query is UNSPECIFIED (the fused CPU kernel ignores it; the dense decomposition and the Vulkan kernel propagate it): no test pins either, the row must not crash and, if not NaN, must equal the NaN-free reference. The imperative `recompute_probs` (the FlashAttn backward V-variant) carries the same select, so a fully masked row's gradient is 0, not NaN. CUDA/Vulkan/Metal attention are not changed here (CUDA waits on baracuda E0k).
- `fuel-tensor`: `Tensor::var` / `var_keepdim` divide by `max(0, n - correction)` (the torch rule). Before, `correction > n` gave a finite, possibly NEGATIVE variance (`[1,3]` with `correction = 3` was `-2.0`; `[5]` with `correction = 2` was `0.0`). Now: `correction == n` is NaN (0/0), `correction > n` is `inf` (NaN when the sum of squared deviations is 0), never negative. `correction < n` is unchanged. Every backend inherits the rule through the recipe (mean/sub/sqr/sum/mul_scalar); only CPU is measured. The `var_keepdim` doc comment's claim that `correction >= n` is non-finite was true only for `==`.
- `fuel-transformers`: greedy decoding (`LogitsProcessor` with `Sampling::ArgMax`, `sample_argmax`) now returns a typed error when the logit row contains a NaN (the model produced NaN: no token is picked silently), and ties take the FIRST index. Before: `max_by(total_cmp)` returned the LAST tied index and the last NaN, and skipped a sign-bit NaN. Consumers that sample greedily (lightbulb) must handle the new `Err`. Other strategies (multinomial, top-k/top-p, Gumbel) are unchanged and do not check for NaN.
- Downstream effect: any caller that took the argmax of NaN-bearing logits (greedy sampling, top-1 paths) now gets the NaN's index instead of the best finite one. That is torch's behaviour; it makes a NaN visible instead of masking it.
- Metal `argmax`/`argmin` (`fuel-metal-kernels` `reduce.metal`, the `indexed<T>` comparator): a NaN now wins and the first NaN's index is returned, the spec rule (before: a NaN was ignored). **Measured on the hosted macOS runner's `Apple Paravirtual device` (2026-11-25, GitHub Actions, fast math at the runtime default): the 10 spec vectors x f32/f16/bf16 x argmax/argmin = 60 of 60 agree with the spec; the SAME vectors on the old comparator diverge in 30 of 60 (control).** A paravirtual GPU is not a physical Apple GPU, so it is not claimed for hardware; text-level tests in `fuel-metal-kernels` pin the comparator source and `fuel-metal-kernels` `argmax_argmin_nan_spec_vectors` runs the vectors wherever a device exists. The NaN test is by bit pattern because the shaders compile with fast math on.

### Added

- `fuel-metal-kernels` tests: `nan_audit_fast_math_paths` (relu, binary max/min, value reduces, softmax, `affine` with an infinite scale = the `0 * inf` of the `Tensor::var` recipe) and `nan_audit_unary_and_half_variants` (every contiguous unary kernel NaN -> NaN in f32; f16/bf16 variants of relu, binary max/min, the value reduces and softmax). `sign(NaN) = 0` is KISS-pinned (6.2-0009) and reported, not asserted.

### Notes

- Not audited on Metal: the sort/index/ternary kernels and the other half-precision ops. The `Tensor::var` recipe is not runnable end to end on Metal (Metal is not wired into the lazy executor); its components were measured. `docs/gaps.md` GAP-405 carries the audit.

## v0.54.0 - 2026-11-26 (not published; superseded by 0.56.0)

### Breaking

- `fuel-graph`: the decomposed / backward-recompute `FlashAttn` (`recompute_probs`, `recompute_probs_recipe`) masks causal and window positions with a `MaskedFill(-inf)` SELECT under a `Ge` predicate built from `Iota` alone, replacing the additive `score + (-inf)` `Triu`/`Tril` bands. The additive form turned a NaN or +inf score at a MASKED-OUT position into NaN (`inf + -inf`) and the softmax spread it over the row, so the decomposed path disagreed with the fused CPU kernel and Vulkan GLSL (which skip inadmissible keys before scoring), and a masked-out K NaN poisoned the backward gradients too (aMusedPip review of #715, M1). A fully masked row (zeros) is now decided from the mask alone, so contract (1) takes precedence over (2): a NaN Q on a row that attends nothing is zeros on both paths. Graph shape changes: no `Triu`/`Tril` nodes in the decomposition; `Ge` + `MaskedFill` instead.
- `fuel-tensor`: `Tensor::var` / `var_keepdim` return a typed error for a NaN `correction` (the zero-clamped divisor had turned a NaN result into `inf`; aMusedPip L2).

- Includes everything in 0.53.0 below, which was never published (superseded by this release); crates.io goes from 0.47.32 straight to 0.54.0. The 0.53.0 Breaking entries, repeated here so a reader upgrading from 0.47.32 sees them in one place:

- `fuel-cpu-backend`: `argmax_dim_*` / `argmin_dim_*` (f32/f64/bf16/f16) now follow the torch NaN convention: a NaN WINS, for argmax and argmin alike, and the FIRST NaN's index is returned (an all-NaN row is index 0). Before, a NaN was ignored unless it sat at index 0 (`new > best` with element 0 as the initial best), so the result depended on where the NaN sat: `[1,NaN,0,5]` was (argmax 3, argmin 2), now (1, 1); `[1,5,NaN]` was (1, 0), now (2, 2). With no NaN nothing changes: ties take the first index and `-0.0 == +0.0`.
- `fuel-cpu-backend` / `fuel-graph`: `FlashAttn` follows one contract on masked and NaN rows, on the fused CPU kernel and on the decomposed (softmax) recipe: (1) a FULLY MASKED row (no key admitted by causal/window) is ZEROS (the flash/inference convention; the fused kernel already did this, the DECOMPOSITION returned NaN and now returns zeros: a `MaskedFill[0]` select on rows whose post-mask row max equals the all -inf constant's); (2) a NaN in Q, or in K/V at a position the query attends, makes that output NaN. **Before, the fused CPU kernel returned ZEROS for a NaN query row** (all scores NaN, row max stayed -inf, row skipped): the NaN was swallowed. Now it is NaN (BREAKING for any caller that relied on the swallow); (3) a NaN in a V row whose key is MASKED OUT for a query is UNSPECIFIED (the fused CPU kernel ignores it; the dense decomposition and the Vulkan kernel propagate it): no test pins either, the row must not crash and, if not NaN, must equal the NaN-free reference. The imperative `recompute_probs` (the FlashAttn backward V-variant) carries the same select, so a fully masked row's gradient is 0, not NaN. CUDA/Vulkan/Metal attention are not changed here (CUDA waits on baracuda E0k).
- `fuel-tensor`: `Tensor::var` / `var_keepdim` divide by `max(0, n - correction)` (the torch rule). Before, `correction > n` gave a finite, possibly NEGATIVE variance (`[1,3]` with `correction = 3` was `-2.0`; `[5]` with `correction = 2` was `0.0`). Now: `correction == n` is NaN (0/0), `correction > n` is `inf` (NaN when the sum of squared deviations is 0), never negative. `correction < n` is unchanged. Every backend inherits the rule through the recipe (mean/sub/sqr/sum/mul_scalar); only CPU is measured. The `var_keepdim` doc comment's claim that `correction >= n` is non-finite was true only for `==`.
- `fuel-transformers`: greedy decoding (`LogitsProcessor` with `Sampling::ArgMax`, `sample_argmax`) now returns a typed error when the logit row contains a NaN (the model produced NaN: no token is picked silently), and ties take the FIRST index. Before: `max_by(total_cmp)` returned the LAST tied index and the last NaN, and skipped a sign-bit NaN. Consumers that sample greedily (lightbulb) must handle the new `Err`. Other strategies (multinomial, top-k/top-p, Gumbel) are unchanged and do not check for NaN.
- Downstream effect: any caller that took the argmax of NaN-bearing logits (greedy sampling, top-1 paths) now gets the NaN's index instead of the best finite one. That is torch's behaviour; it makes a NaN visible instead of masking it.
- Metal `argmax`/`argmin` (`fuel-metal-kernels` `reduce.metal`, the `indexed<T>` comparator): a NaN now wins and the first NaN's index is returned, the spec rule (before: a NaN was ignored). **Measured on the hosted macOS runner's `Apple Paravirtual device` (2026-11-25, GitHub Actions, fast math at the runtime default): the 10 spec vectors x f32/f16/bf16 x argmax/argmin = 60 of 60 agree with the spec; the SAME vectors on the old comparator diverge in 30 of 60 (control).** A paravirtual GPU is not a physical Apple GPU, so it is not claimed for hardware; text-level tests in `fuel-metal-kernels` pin the comparator source and `fuel-metal-kernels` `argmax_argmin_nan_spec_vectors` runs the vectors wherever a device exists. The NaN test is by bit pattern because the shaders compile with fast math on.

### Notes

- Pinned, not changed: an ATTENDED `+inf` score row is zeros on the fused CPU kernel (it treats a non-finite row max like a fully masked row) and NaN on the decomposed path (aMusedPip L1; pre-existing, outside the NaN scope of #715). `flash_attn_*_follows_the_masked_and_nan_row_contract` marks that case `Any` and says so.
- The three live-Vulkan tests now point at the hosted `--skip` list in `rust-ci.yml` (aMusedPip N2).

## v0.53.0 - 2026-11-26 (not published; superseded by 0.56.0)

### Breaking

- `fuel-cpu-backend`: `argmax_dim_*` / `argmin_dim_*` (f32/f64/bf16/f16) now follow the torch NaN convention: a NaN WINS, for argmax and argmin alike, and the FIRST NaN's index is returned (an all-NaN row is index 0). Before, a NaN was ignored unless it sat at index 0 (`new > best` with element 0 as the initial best), so the result depended on where the NaN sat: `[1,NaN,0,5]` was (argmax 3, argmin 2), now (1, 1); `[1,5,NaN]` was (1, 0), now (2, 2). With no NaN nothing changes: ties take the first index and `-0.0 == +0.0`.
- `fuel-cpu-backend` / `fuel-graph`: `FlashAttn` follows one contract on masked and NaN rows, on the fused CPU kernel and on the decomposed (softmax) recipe: (1) a FULLY MASKED row (no key admitted by causal/window) is ZEROS (the flash/inference convention; the fused kernel already did this, the DECOMPOSITION returned NaN and now returns zeros: a `MaskedFill[0]` select on rows whose post-mask row max equals the all -inf constant's); (2) a NaN in Q, or in K/V at a position the query attends, makes that output NaN. **Before, the fused CPU kernel returned ZEROS for a NaN query row** (all scores NaN, row max stayed -inf, row skipped): the NaN was swallowed. Now it is NaN (BREAKING for any caller that relied on the swallow); (3) a NaN in a V row whose key is MASKED OUT for a query is UNSPECIFIED (the fused CPU kernel ignores it; the dense decomposition and the Vulkan kernel propagate it): no test pins either, the row must not crash and, if not NaN, must equal the NaN-free reference. The imperative `recompute_probs` (the FlashAttn backward V-variant) carries the same select, so a fully masked row's gradient is 0, not NaN. CUDA/Vulkan/Metal attention are not changed here (CUDA waits on baracuda E0k).
- `fuel-tensor`: `Tensor::var` / `var_keepdim` divide by `max(0, n - correction)` (the torch rule). Before, `correction > n` gave a finite, possibly NEGATIVE variance (`[1,3]` with `correction = 3` was `-2.0`; `[5]` with `correction = 2` was `0.0`). Now: `correction == n` is NaN (0/0), `correction > n` is `inf` (NaN when the sum of squared deviations is 0), never negative. `correction < n` is unchanged. Every backend inherits the rule through the recipe (mean/sub/sqr/sum/mul_scalar); only CPU is measured. The `var_keepdim` doc comment's claim that `correction >= n` is non-finite was true only for `==`.
- `fuel-transformers`: greedy decoding (`LogitsProcessor` with `Sampling::ArgMax`, `sample_argmax`) now returns a typed error when the logit row contains a NaN (the model produced NaN: no token is picked silently), and ties take the FIRST index. Before: `max_by(total_cmp)` returned the LAST tied index and the last NaN, and skipped a sign-bit NaN. Consumers that sample greedily (lightbulb) must handle the new `Err`. Other strategies (multinomial, top-k/top-p, Gumbel) are unchanged and do not check for NaN.
- Downstream effect: any caller that took the argmax of NaN-bearing logits (greedy sampling, top-1 paths) now gets the NaN's index instead of the best finite one. That is torch's behaviour; it makes a NaN visible instead of masking it.
- Metal `argmax`/`argmin` (`fuel-metal-kernels` `reduce.metal`, the `indexed<T>` comparator): a NaN now wins and the first NaN's index is returned, the spec rule (before: a NaN was ignored). **Measured on the hosted macOS runner's `Apple Paravirtual device` (2026-11-25, GitHub Actions, fast math at the runtime default): the 10 spec vectors x f32/f16/bf16 x argmax/argmin = 60 of 60 agree with the spec; the SAME vectors on the old comparator diverge in 30 of 60 (control).** A paravirtual GPU is not a physical Apple GPU, so it is not claimed for hardware; text-level tests in `fuel-metal-kernels` pin the comparator source and `fuel-metal-kernels` `argmax_argmin_nan_spec_vectors` runs the vectors wherever a device exists. The NaN test is by bit pattern because the shaders compile with fast math on.

### Fixed

- Known divergences left open, measured: Vulkan `argmax`/`argmin` ignore a NaN (36 cases per adapter on the 4070 and the Radeon 610M; `fuel-vulkan-dispatch/tests/vulkan_arg_nan_vectors_live.rs` pins it both ways); CUDA `arg_reduce` ignores a NaN (baracuda probe).
- `argmax_dim_f64` / `argmin_dim_f64` (and bf16/f16) compared after widening to f32, so f64 values closer than f32 resolution tied falsely (`[1, 1+1e-12, 1-1e-12]` argmax was 0). They now compare in f64 (exact for every input dtype).

### Notes

- CPU `max_reduce`/`min_reduce`/`reduce_max_to` already propagate a NaN (KISS-Ops 6.11-0002) and are unchanged; tests now pin that, plus `-0.0`/`+0.0` (the first-seen zero is kept) and that an empty reduction is an error. CUDA `arg_reduce` and `reduce` max/min still ignore NaN (baracuda probe) until baracuda matches; CPU and CUDA disagree on NaN rows until then.

## v0.52.1 - 2026-11-25 (PM-allocated; docs only: row 172 design notes for items 2 and 3, GAP-399..406 provisional; not breaking)

### Changed

- Docs: design notes `docs/design-notes/2026-11-25-row172-item2-matmul-topk-epilogue.md` and `2026-11-25-row172-item3-conv-epilogue.md`; `docs/gaps.md` GAP-399 to GAP-406 (provisional); the ROADMAP row 172 line; provenance index lines. No code change.

## v0.52.0 - 2026-11-25 (PM-allocated; BREAKING: `FusedOpParams` gained two variants and the enum is not `non_exhaustive`; row 172 item 2)

### Breaking

- `fuel-graph`: `FusedOpParams` gains the variants `TopKLastDim { k }` and `MatMulTopK { k }` (the enum is not `#[non_exhaustive]`), so a downstream exhaustive `match` on it stops compiling.

### Added

- `TopKLastDim` (`FusedOps::TOP_K_LAST_DIM`, id 27): the `k` largest values along the last axis and their `U32` indices, a two-slot bundle; NaN sorts largest (`torch.topk`), ties take the lower index. Builder `NodeHandle::top_k_last_dim(k)` returning `Result<(values, indices)>`; CPU kernels for f32/f64/bf16/f16, FKC contracts, `OpKind::TopKLastDim`.
- `MatMulTopK` (`FusedOps::MATMUL_TOP_K`, id 28): `TopKLastDim(a @ b)` as one node (the TopK epilogue), recognized from `TopKLastDim(MatMul)` by the fusion rule (single-consumer matmul, equal batch dims), builder `NodeHandle::matmul_top_k`, CPU reference kernels, `OpKind::MatMulTopK`.
- The generic `FusionRule` now carries a multi-output root's bundle contract onto the replacement node.
- **CPU only.** `TopKLastDim` and `MatMulTopK` have NO CUDA binding in this release: baracuda 0.1.0-alpha.186's standalone `topk` returns a WRONG selection when the row holds a NaN and does not take the lowest tied index (measured live; GAP-402), and a NaN is data, so no plan-time decline can keep such rows off the kernel. The binding returns once baracuda fixes or documents it.
- `docs/gaps.md` GAP-400 (provisional): multi-output fused ops have no primitive decompose (no bundle-composer op); design notes for row 172 items 1 and 2.

### Changed

- Dependencies (Cargo.lock only): `baracuda-cuda-emit` 0.56.12 -> 0.56.13 (the named-barrier miscompile fix) and the baracuda family 0.1.0-alpha.185 -> alpha.186.

## v0.51.0 - 2026-11-25 (PM-allocated; BREAKING: `FusedOpParams` gained a variant and the enum is not `non_exhaustive`; row 172 items 1 and 6a)

### Breaking

- `fuel-graph`: `FusedOpParams` gains the variant `RowScaledMatMul` (the enum is not `#[non_exhaustive]`), so a downstream exhaustive `match` on it stops compiling.

### Added

- `RowScaledMatMul` (`FusedOps::ROW_SCALED_MATMUL`, id 26): `(a @ b) * row_scale`, `row_scale` shaped `[..., M, 1]`, a per-row / per-token scale epilogue. Recipe, canonical pattern, `OpKind::RowScaledMatMul`, CPU kernels for f32/f64/bf16/f16, FKC contracts, 8 verification-ledger records. Design: `docs/design-notes/2026-11-25-row172-item1-row-scaled-matmul.md`.
- `fuel-dispatch` (telemetry feature): `Op::MatMul` declares its M/N/K/batch roles (`telemetry/contraction_facts.rs`) and Fuel's own `sk8` derivation runs at the plan telemetry call, the first production caller of `derive_structure_key_token`; the derived tokens go to a separate `TelemetrySink` ledger and the wire `structure_key` is unchanged.
- Tests pinning the rank-3/4 batched and column-major contraction keys (characterisation tests).

### Changed

- ROADMAP row 172 (provisional number) and `docs/gaps.md` GAP-399 (the topology-generation flake); `docs/design-notes` for row 172 item 1.

## v0.50.4 - 2026-11-25 (PM-allocated; row 174 step 2: baracuda 0.1.0-alpha.185 and the FireLine/Unpopped 0.56.12 line in the manifest and lock, rust-ci.yml; not breaking)

- Manifest and lock only (catch-up release 1): the baracuda crates move to alpha.185 (emitters on Unpopped 0.56.12), so one `unpopped-vocab` copy remains in the graph.

## v0.50.3 - 2026-11-24 (PM-allocated; docs, the GAP-398 regression test and Gate B ticks; not breaking)

### Added

- `fuel-vulkan-dispatch/tests/vulkan_backend_drop_open_batch_live.rs`: the GAP-398 regression test (a `VulkanBackend` dropped with an open recorder batch must not crash; the fix is in v0.50.2). Not `#[ignore]`d: `.github/workflows/rust-ci.yml` skips `dropping_a_backend_with_an_open_batch_does_not_crash` BY NAME on the three hosted `cargo test --workspace` steps (as it already does `shipped_vulkan_spv_nan_behaviour_is_pinned`), and `device-tests.yml` runs it under `gpu-run`, where a missing adapter or lock fails (CireSnave 2026-10-16). The `#[ignore]` ceiling (500, `fuel-ir`'s `suppression_ratchet`) is unchanged.

### Changed

- Docs: ROADMAP row 119 and `docs/gaps.md` GAP-397 (closed) and GAP-398 now say what v0.50.2 landed; `docs/design-notes/2026-11-23-gap398-teardown-evidence.md` (the evidence for GAP-398); Gate B drift-check answers for ten fuel rows (ROADMAP rows 10, 14; the FKC gap-closure plan step 1; the op-scan phase 1 steps 1 and 2; the op-scan phase 2 early-exit step ticked or repointed; rows 12, 15 left open; the dlpack checklist is normative, unticked by design).

## v0.47.1 - 2026-11-10 (PM-allocated)

### Changed

- `docs/gaps.md`: new row GAP-380 (Tier C, Owner Fuel 1): under CUDA the fused paged-attention op is placed on `Cpu` in the held paged-decode plan (measured with `paged_decode_node_placement_report_cuda` at `de12d8efc`).

### Not verified

- That the host placement accounts for all of the served ~170 ms/step.

## v0.47.2 - 2026-11-10 (PM-allocated)

### Added

- `.github/workflows/device-tests.yml`: a MANUAL-ONLY (`workflow_dispatch`) job pair that runs the CUDA and Vulkan device tests on the self-hosted runner under `gpu-run.ps1`. Re-landed from the old `ignore-step1-gpu-runner` draft with the current runner labels and without the push and schedule triggers.

### Not verified

- No run on the runner has been made. `--include-ignored` also runs ignored tools that rewrite committed files; see the ORDER DEPENDENCY note in the file before enabling any automatic trigger.

## v0.47.3 - 2026-11-10 (PM-allocated)

### Added

- `fuel-vulkan-dispatch/tests/vulkan_nan_shipped_spv_live.rs`: pins what the shipped Vulkan `.spv` does with a NaN in `relu`, `max`/`min` reduce and last-dim `max`/`min` (f32/f16/bf16/f64) on every non-CPU adapter, named by adapter name and PCI address, with the binary `Maximum`/`Minimum` guard as the positive control. Not `#[ignore]`d: it needs the `gpu-run` lock (`require_gpu_run_lock`) and a missing adapter fails.
- `docs/gaps.md`: GAP-381 (Tier A), CLOSED in this change: measured at `de12d8efc`, all 56 NaN-input cases per adapter dropped the NaN on both the AMD iGPU and the NVIDIA card; with the 12 `.spv` (unary, reduce, reduce_last_dim) rebuilt from `fishstringer-kernels-source` 0.0.17 all 72 cases per adapter propagate (16 controls included) and `KNOWN_DROP_GROUPS` is empty.
- `fuel-vulkan-kernels/spv/`: 12 files replaced by the 0.0.17 build (isnan guards); `SOURCE.txt` updated (tree sha `d02d101b...12d1`).

### Not verified

- Metal; the strided variants; any `.spv` other than the committed one.

## v0.47.4 - 2026-11-10 (PM-allocated; docs only)

### Changed

- `ROADMAP.md`: rows 144 to 148, one per backend provider (CPU gemm, Vulkan, AOCL, oneMKL, Metal), each as its own project behind FireLine with Fuel only binding (PM ruling 2026-11-10; CireSnave 2026-11-07). All NOT STARTED; the seam census and FireLine's wave-2 definitions come first.

## v0.47.5 - 2026-11-11 (tentative; the PM allocates)

### Fixed

- `fuel-dispatch` (GAP-376): a contract's declared `bytes_moved` now reaches its `CostEstimate`. `CompiledCostExpr` gains `Declared { flops, bytes_moved }`, built by `compile_cost` whenever a contract declares `bytes_moved`; `cost_estimate` and `fused_cost_estimate` evaluate both sides through the new `eval_bytes_moved`. A flops-only contract keeps `Expr` and `bytes_moved = 0`. A bytes-only block no longer has its bytes formula evaluated into `flops`. Entries costed from a declared expression that evaluates now give the ranker a nonzero memory term, so rankings can change.

### Not verified

- How many registered entries evaluate a declared expression and how many rankings move; a ranking-change test and a `WontFit` guard test; where an over-large allocation ends (GAP-376 stays PARTIAL).
- Run here: `cargo test -p fuel-dispatch --lib -- fkc:: ranker::` (454 passed) and `cargo clippy -p fuel-dispatch --tests -D warnings`. The other CI-exact gates are left to CI.

## v0.47.6 - 2026-11-11 (PM-allocated)

### Changed

- Dependencies (lockfile only), taking Dependabot #625, #626, #641, #642, #643 as one batch: `parquet` 60.0.0 to 60.1.0 (with its arrow siblings), `tokio` 1.53.3 to 1.54.1, `yoke` 0.8.3 to 0.8.4, `memmap2` 0.9.11 to 0.9.12, `smallvec` 1.16.3 to 1.16.5. CireSnave's standing rule: every dependency on its most recent version at all times.

### Not verified

- See the PR body for the build and test gates that were run; nothing beyond them was run.

## v0.47.7 - 2026-11-11 (PM-allocated; docs only)

### Changed

- `ROADMAP.md`: rows 149-152 from the background-minds Phase 0 verification (measured at `origin/main@5363c6b6`): 149 GAP-380 paged attention on the GPU, 150 prefix reuse at admit keyed by (content, adapter) with a guard that refuses splicing a base prefix into an adapter fork, 151 session fork, 152 runtime per-branch LoRA. No code.
- `docs/gaps.md`: GAP-380 re-tiered C to A (PM, 2026-11-11): cheap forks need the paged-attention op on the GPU. Owner unchanged.

### Not verified

- The `fuel-inference` and `fuel-model-llama` prefix tests were not run for the Phase 0 report; `cargo test -p fuel-kv-pool` was (42 passed, 0 failed).

## v0.47.8 - 2026-11-12 (PM-allocated; docs only)

### Changed

- `docs/gaps.md`: new row GAP-382 (Tier A, Owner Fuel 1): a contract's declared `overhead_ns` never reaches its `CostEstimate` (`fuel-dispatch/src/fkc/lower.rs` `compile_cost`, `schema.rs` `CostBlock::overhead_ns`), so `kernel_overhead_ns` is 0 for every candidate costed from a declared expression. 780 `overhead_ns:` lines across every `*.fkc.md`, of which 272 carry a number (247 CPU-side trees, 25 CUDA, 0 Vulkan) and 508 are `~` placeholders. The fix is the next PR (0.47.9).

### Not verified

- How many placements the fix changes.

## v0.47.9 - 2026-11-12 (PM-allocated)

### Fixed

- `fuel-dispatch` (GAP-382): a contract's declared `overhead_ns` now reaches its `CostEstimate`. `CompiledCostExpr::Declared` gains `overhead_ns` (a number is held as a literal, an expression string is compiled like `flops` / `bytes_moved`, absent or `~` declares none, any other YAML type is a typed `FkcError::CostExprParse`); `cost_estimate` and `fused_cost_estimate` set `kernel_overhead_ns` through the new `eval_overhead_ns` (saturating into `u32`). 272 of the 1227 contract sections across the three kernel-contract trees declare a number and change their candidate cost from 0 to the declared value (247 CPU-side trees, 25 CUDA, 0 Vulkan); candidates from those contracts now carry their launch overhead, so CPU candidates cost more relative to GPU candidates whose contracts leave it `~`, and rankings can change.
- Tests: four born-red tests (red at 0 against the declared 40, including the real `cpu/compare-where` contract) with a sabotage sibling, and `corpus_declared_overhead_ns_reaches_every_estimate` over all three trees.

### Not verified

- Whether any CPU-versus-GPU placement flips; that needs a GPU run, and the CPU-only suites cannot show one.

## v0.47.11 - 2026-11-12 (tentative; the PM allocates)

### Changed

- `docs/gaps.md`: new row GAP-383 (Tier A, Owner Fuel 1): a CUDA kernel whose contract declares a precision claim but has no verified-ledger `pass` is downgraded to UNAUDITED at import, and `AccuracyPreferenceFilter` then prefers a verified CPU kernel before cost ranking. Counted over the contract corpus: 258 of 485 CUDA (op, dtype signature) pairs are host-preferred (Vulkan 74 of 333); measured end to end on `Cast(U32->F32)` and `MaskedFill`.
- `fuel-dispatch/src/fkc/lower.rs`: test `contract_claims_without_a_ledger_pass_by_dtype_signature` (CPU-only) prints the per-signature, per-op table; it asserts only its controls.

### Not verified

- Which of the 258 pairs occur in a real decode graph; that seeding the ledger flips a placement; hand-registered CPU kernels are not in the CPU map.

## v0.47.13 - 2026-11-12 (PM-allocated)

### Fixed

- `scripts/gpu-run.ps1` (v3 to v4): the machine-wide `Global\gpu-run` mutex now comes from the canonical helper `scripts/gpu-run-mutex.ps1` (Baracuda#355, copied byte for byte from `C:/Projects/tools/gpu-run`), which opens the existing mutex first and creates it only when absent. The old inline `MutexAcl.Create(..)` asked for `MUTEX_ALL_ACCESS` even when the mutex existed, so any second process, in any account, died with "Access to the path 'Global\gpu-run' is denied" instead of waiting its turn (Fuel could not take the lock from ~01:43Z on 2026-11-12 while Baracuda's CI held it). Also the canonical stale-lock hunk: the lockfile is re-read after the mutex is acquired, so a holder that finished cleanly while we waited is no longer reported as "RECLAIMED stale GPU lock from DEAD pid".
- `scripts/test-gpu-run-interleave.ps1` (canonical, byte for byte): two concurrent holders alternate per test binary (ABABABAB) and a whole-run hold starves the other (control). Run against the old script it fails with the access-denied error at `gpu-run.ps1:167`.
- `fuel-ir/tests/gpu_run_canonical_mutex.rs`: the helper and the interleave test hash to `scripts/gpu-run-canonical.SHA256SUMS`; `gpu-run.ps1` must dot-source the helper, be version 4, carry the lockfile re-read and have no inline mutex creation; sabotage siblings for both. `.gitattributes` pins the byte-compared files to `eol=lf`.

### Not verified

- A run against a mutex created by an OLDER gpu-run (version < 4, default ACL) held by another account: the helper then refuses with a typed message until that holder exits.
- That Baracuda's CI job is now taking the lock per test binary (their side, #355).

## v0.47.14 - 2026-11-12 (tentative; the PM allocates)

### Changed

- `fuel-dispatch` CUDA ledger seeder (`fkc/verify/seed_cuda_ledger.rs`, GAP-383): when the harness's own probe recipes (about 42 ops) have none for an `(op, dtypes)` entry it now falls back to the shared backend-agnostic recipes the CPU and Vulkan seeders already use (`probe_recipes::build_primitive_probe`, 114 ops), through one chooser `choose_probe` used by BOTH the `bit_stable` pass and the `max_ulp` pass (before, `MaskedFill`'s declared `max_ulp: 0` could never be earned, so its whole claim stayed downgraded). The harness's own recipes always win, so every record it already earned re-seeds from the identical probe (test `an_op_with_its_own_recipe_never_reaches_the_shared_one`, red when the order is swapped). A shared probe that needs a seeded output (the in-place family) is skipped with a stated reason, as in `seed_vulkan_ledger` (GAP-222).
- `seed-cuda`: optional env var `FUEL_SEED_CUDA_OPS=Cast,MaskedFill,...` restricts a run to the named `OpKind`s (unset or empty is every probe-able entry, as before).

### Measured

- Batch 1 on the RTX 4070 Laptop (`Cast`, `MaskedFill`, the six comparisons): 97 passed, 0 failed, 0 skipped of 100 attempts; CUDA `bit_stable` ledger records 284 to 381 (in an experiment tree; the seeded ledger is the next PR). With those records the CUDA `Cast(U32->F32)` and `Ge` candidates are bit-stable and compete on cost; `MaskedFill` needs the `max_ulp` pass this change enables.

### Not verified

- That every shared recipe earns a pass on every kernel it reaches (batch 2 and the rest are not run); the code is CUDA-gated, so no CI job compiles it and its tests run locally with `--features cuda`.

## v0.47.16 - 2026-11-12 (tentative; the PM allocates)

### Changed

- `scripts/gpu-run-mutex.ps1`, `scripts/test-gpu-run-interleave.ps1` retaken byte for byte from `C:/Projects/tools/gpu-run` after baracuda#358 dropped their BOM (pure ASCII; `gpu-run.ps1` keeps its BOM and is not touched). New canonical copy `scripts/test-gpu-run-mutex-acl.ps1` (checks that Authenticated Users hold Synchronize|Modify on the `gpu-run` mutex). `scripts/gpu-run-canonical.SHA256SUMS` now pins three files; the pin test asserts 3.
- `fuel-ir/tests/no_utf8_bom.rs`: the `BOM_CANONICAL_COPIES` exemption and its self-retiring test are deleted (they retired exactly as designed: the canonical copies no longer carry a BOM). `fuel-ir/tests/spdx_header_ratchet.rs`: `CANONICAL_COPIES_WITHOUT_STAMP` gains the ACL test. `.gitattributes` pins it `eol=lf`.

### Measured

- `test-gpu-run-interleave.ps1` PASS under `pwsh` (7.x) and Windows PowerShell 5.1 (hold order ABABABAB; whole-run control AAAABBBB); `test-gpu-run-mutex-acl.ps1` PASS under `pwsh`.

## v0.50.2 - 2026-11-24 (PM-allocated; row 119, five Vulkan quant gemv kernels; not breaking: the removed FUEL_GGML_KEEP_QUANTIZED opt-out was added in unpublished 0.49.14)

### Added

- Vulkan fused quantized gemv kernels (GLSL, `fuel-kernels-source/kernels/qmatvec_{q5_k,q3_k,iq4_nl,iq4_xs,iq3_s}.glsl`, byte-reproducible `.spv`, ggml/llama.cpp origin cited): `qmatmul_vk` now has arms for Q5_K, Q3_K, IQ4_NL, IQ4_XS and IQ3_S. The IQ3_S grid is generated from `IQ3S_GRID` by `scripts/gen_iq3s_glsl.py` and compared entry by entry in `fuel-vulkan-dispatch/tests/iq3s_grid_glsl.rs`.
- `fuel-tensor/tests/ggml_kept_types_are_wired.rs`: exhaustive over `GgmlDType`; every type `WeightStorage::from_ggml_bytes` keeps must be in `qmatmul_wired`.

### Fixed

- `fuel-vulkan-backend`: a `VulkanBackend` dropped with an open recorder batch (after a failed realize) crashed the process with an access violation; `Drop` now flushes and waits for the open batch before any field is destroyed (GAP-398). Its regression test, `fuel-vulkan-dispatch/tests/vulkan_backend_drop_open_batch_live.rs`, is NOT in this change (the next change adds it; it needs a live Vulkan device and the machine-wide gpu-run lock, so it is skipped by name on the hosted test steps and run by `device-tests.yml`, never `#[ignore]`d).

### Removed

- The `FUEL_GGML_KEEP_QUANTIZED` opt-out (`fuel_tensor::lazy::KEEP_QUANTIZED_ENV`), `declines_unwired_vulkan_quant()` and the process-wide decline from v0.49.14: with every kept type wired on Vulkan they have no purpose. `from_ggml_bytes` no longer has a wildcard arm: every other `GgmlDType` is declined by name.

### Changed

- `CLAUDE.md`: the "fuel-internal Slang" line is corrected (the older `.spv` were built by FishStringer; new kernels are GLSL in `fuel-kernels-source`).
- The registry text (`docs/gaps.md` GAP-397 and GAP-398, ROADMAP row 119) follows in the docs PR, after this PR merges.

### Not verified

- Kernel speed (correctness only); CUDA; a real GGUF file of these types on Vulkan.

## v0.50.1 - 2026-11-24 (PM-allocated; row 172, device-level weight residency; a minor-line change, not breaking)

### Changed

- **MEMORY BEHAVIOUR CHANGE on every non-CPU realize through `InferenceContext`, default ON.** The model's weights are now kept resident on the `Device` after the realize that uploaded them, keyed by the identity of the host `Arc` they were built from, and shared by every context on that device (a consumer that makes a context per sequence, as lightbulb does, now finds the model already uploaded). Before this a prefill built a fresh graph and re-copied and re-uploaded the whole model on every call, about 2 to 3 s of a 21-token Qwen3-0.6B Q4_K_M prefill on Vulkan. **Retained memory: about 1.19 GB per Qwen3-0.6B Q4_K_M (it has an f32 embedding table) until `Device::clear_weight_residency()` or eviction.**
- **Bounds.** The registry holds at most 40% of the device's reported memory (Vulkan: the `VK_EXT_memory_budget` device-local budget; `FUEL_WEIGHT_RESIDENCY_BYTES=<n>` sets the cap outright), evicting least recently used first; a weight larger than the whole cap is served to the realize that uploaded it and not kept; a device that cannot report its memory gets no residency (the old behaviour). A model whose last `Arc` is dropped is evicted at the NEXT seeding on that device, not instantly. **`Device::clear_weight_residency()` is the unload call**: use it when a model is unloaded and the process goes on using the device.
- **Opt-out:** `FUEL_WEIGHT_RESIDENCY=0` restores the old behaviour. CPU devices are untouched (test `a_cpu_realize_leaves_the_weight_residency_untouched`).
- `fuel-graph`: the `Arc`-fed `Const` constructors (`from_f32`/`bf16`/`f16`/`u32` and their `_on` forms, `const_f32`/`bf16`/`f16`/`u32`/`u8_like`) record a weak `ConstOrigin`; new public `ConstOrigin`, `ConstOriginKey`, `Graph::set_const_origin`, `Graph::const_origins`. `fuel-tensor`: new public `Device::weight_residency_stats`, `Device::clear_weight_residency`, `WeightResidencyStats` (non-exhaustive). No signature changed.

### Measured (Vulkan, RTX 4070 Laptop 8 GB, Qwen3-0.6B Q4_K_M GGUF, 21-token prompt)

- Same-context second prefill 2.5 to 3.5 s with the residency off, 0.60 to 0.74 s on; first decode call 2.46 s off, 0.47 s on; steady decode 30 ms both (n = 2 processes per mode, 3 runs plus a warm-up each, 4 contexts per process).
- VRAM (`nvidia-smi` every 25 ms, n = 2 per mode): peak 1,969 MiB off and on; with every context dropped and the device alive 524 MiB off, 1,711 MiB on, back to 524 MiB after `clear_weight_residency`.
- Two different models back and forth (Qwen3-0.6B Q4_K_M and TinyLlama-1.1B-Chat Q4_0, 3 round trips, n = 2 processes per setting, plus 2 with a 1.6 GB cap): 54 visits over 9 runs produced exactly one logits hash list per model (FNV over every call's logits) for residency off, on and capped; peak 2,723 MiB off, 2,729 on, 2,473 and 2,729 capped; with the device alive 1,536 MiB off, 2,729 on (2.37 GB resident, cap 3.01 GB here), about 1,290 to 1,540 after clear.

### Not verified

- Other models or loaders (the mechanism covers every `Arc`-fed `Const`, measured on two models only), CUDA, a loaded GPU, the AMD iGPU, lightbulb's own model end to end. With a cap below one model the LRU scan thrashes (every visit re-uploads what the other evicted) and was not shown to beat the old behaviour; the swap peak did not fall under the cap (an evicted storage a running realize still holds stays alive until it ends).

## v0.50.0 - 2026-11-24 (PM-allocated; BREAKING: the `mkl` feature is removed; row 167 part 4)

### Removed (BREAKING)

- The `mkl` Cargo feature of `fuel-cpu-backend`, `fuel-tensor`, `fuel-transformers`, `fuel-examples`, `fuel-inference`, `fuel-training` and `fuel`, and the `intel-mkl-src` dependency (workspace, `fuel-datasets`, `fuel-examples`, `fuel-tensor`, `fuel-transformers`, `fuel-cpu-backend`). Gone with it: `fuel_cpu_backend::mkl` (raw FFI to `sgemm_`, `dgemm_`, `hgemm_` and 24 VML functions that nothing in the repository called), the MKL `MatMul` implementation, `fuel_cpu_backend::has_mkl` and `fuel::utils::has_mkl`, the 93 one-line `extern crate intel_mkl_src;` in `fuel-examples`, and the CI step `Check mkl-gated cpu backend (GAP-247, EXPERIMENT)`. Anyone building with `--features mkl` must drop it; f64 and f16 matmul now run the portable `gemm`-crate path (MKL-backed f32 `MatMul` and `Conv2D` stay in `fuel-mkl-cpu-backend`, which uses the `onemkl` crate and is unchanged).
- Why: `intel-mkl-src` 0.8.1 is unlicensed and its build dependency `ocipkg` 0.2.9 carries RUSTSEC-2026-0449 (unmaintained) and RUSTSEC-2026-0450 (path traversal, no fixed version). `cargo deny --all-features check advisories licenses bans sources`: 3 errors before, 0 after (whole output read; 39 to 27 `[duplicate]` warnings, no other kind).
- Consumer scan before deleting: 189 git working trees, 2,961 `Cargo.toml`, 38,722 `.rs` files, no consumer outside the Fuel family (positive control on the Fuel tree: 9, 6 and 5 hits).

### Added

- `ops::matmul_dtype_oracle` in `fuel-cpu-backend`: f64 and f16 `MatMul` against a scalar f64 reference (non-square, batched, `m == 1`), with a sabotage sibling.
- ARC-006 facade budget 67 -> 66 (`fuel::utils::has_mkl` is gone).
- ROADMAP row 171 (restore f16 `hgemm` through the `onemkl` crate once it has the f16 `Scalar` impl; rows 168 and 169 were taken by the cuda-reach PR (#704) and 170 by the gate hotfix (#705), so this is 171), blocked on onemkl, not on a consumer. **Lost functionality:** MKL-backed f16 `hgemm` (and f64 `dgemm`) matmul; f16 and f64 `MatMul` now run the portable `gemm`-crate path until the row lands.

### Not verified

- The speed of the portable f64 and f16 matmul against the removed MKL path; builds with `accelerate` or on macOS.
## v0.49.14 - 2026-11-23 (PM-allocated; HOTFIX, Vulkan GGUF loader)

### Fixed

- `WeightStorage::from_ggml_bytes` returns `None` for Q3_K, Q5_K, IQ4_NL, IQ4_XS and IQ3_S in a build with the `vulkan` feature (`fuel-tensor/vulkan`, so any `--features vulkan` build of a crate above it), whatever device runs the model. Since v0.49.0 (#686) those five types stayed quantized, the Vulkan `QMatMul` has no arm for them, and the planner placed the op on Vulkan, so a GGUF holding any of them failed to realize with `QuantType X not wired on Vulkan` (measured at `7ecc79f6e`, n = 1 process, RTX 4070 Laptop: 4 of 4 shapes per type; Q4_K and Q6_K controls unchanged at 8 of 8 `QMatMul` on Vulkan). They load as f32 again, as before v0.49.0.
- `fuel_vulkan_dispatch::vulkan_dispatch::qmatmul::qmatmul_wired` is the one list of types `qmatmul_vk` has an arm for; `qmatmul_vk` refuses every other type before its match and the loader reads the same function. The test `qmatmul_wired_list_matches_arms` fails when the list and the arms differ (with a mutant that adds an arm without a list entry).
- **Opt-out:** `FUEL_GGML_KEEP_QUANTIZED=1` (`fuel_tensor::lazy::KEEP_QUANTIZED_ENV`) keeps the five types quantized in a `vulkan` build, for CPU runs of large files (the 27B-class rig). Read once per process at the first decision; only the value `1` opts out; with it set, a Vulkan realize of those types errors "not wired on Vulkan" again (as at `7ecc79f6e`). It is removed when the Vulkan kernels land (ROADMAP row 119). `fuel_tensor::lazy::declines_unwired_vulkan_quant()` says whether this process declines (the replacement for the const `DECLINES_UNWIRED_VULKAN_QUANT` that was in this PR before the opt-out existed).

### Changed

- **Memory cost (measured on the synthetic one-layer projections):** f32 is 9.3x the block bytes for Q3_K and IQ3_S, 7.5x for IQ4_XS, 7.1x for IQ4_NL and 5.8x for Q5_K. A CPU-only user of a `vulkan` build holds those weights as f32 again until the kernels are wired.
- `docs/gaps.md`: GAP-397 (this defect and its closing condition), GAP-398 (a process exits with an access violation after a failed Vulkan realize; cause not investigated).
- `docs/design-notes/2026-11-23-row124-nine-loader-audit.md`: the audit and the probe result.

### Added

- `fuel-transformers/tests/gguf_unwired_quant_vulkan_live.rs` (live Vulkan, under the GPU lock, not `#[ignore]`d): red with the decline disabled (Q3_K fails to realize), green with it (7 of 7 types realize; Q4_K and Q6_K stay quantized with 8 of 8 `QMatMul` on Vulkan).

### Not verified

- CUDA and the CPU device. A real Q5_K_M file (none was tried). More than one process. Any model but the synthetic one-layer llama.

## v0.49.13 - 2026-11-23 (PM-allocated; HOTFIX, region pathfinder gate restored)

### Fixed

- `fuel-dispatch` region pathfinder: the competitiveness gate is back (`REGION_COMPETITIVE_FACTOR = 2`; an alternative stretch whose summed estimate exceeds twice the winner's is not recorded as a branch arm). #691 (v0.49.5) had removed it so that every feasible alternative stayed an arm; with the default, feed-off ranking (VRAM tier, load tier, estimated time) that sent a third of the Qwen3-0.6B Q4_K_M Vulkan decode branches to the CPU arm and made the step 3,081 to 4,890 ms. Measured with `examples/qwen3_vulkan_profile` (Vulkan, release, RTX 4070 Laptop, 21-token prompt, 3 runs x 10 steady steps, `gpu-run`), interleaved in one session: with the gate restored 25 ms median (24 to 31), 789 launches, 1 Copy, QMatMul on Vulkan 196 of 196, no branches; GOOD control `713a88ccb` 23 ms (789, 1 Copy); unmodified main 3,081 ms (986 launches, 198 Copy, `arm_chosen [1997, 813]`). The restoring run was one build plus one re-run, stable across 4 runs.
- The test `cross_device_cpu_arm_far_slower_than_the_gpu_is_not_competitive` (inverted by #691 into `..._is_still_kept_as_an_arm`) is back to its original assertion: red without the gate (`6 passed; 1 failed`, panic at `optimize.rs`), green with it (`7 passed`).

### Changed

- The opt-in executor backlog feed sees only the arms inside the factor-2 estimate. On the Qwen3 example above, with the gate back, every feed mode (off, idle-zero, retire-on-completion, never-retire mutant) resolves 0 of 0 branches: the feed is inert there. A gate relaxation only while the feed is ON is a proposal and is not built.
- ROADMAP rows 168 (load tier decides the feed-off CPU pick, 504 of 504 on CUDA; the CPU pick is NOT shown harmless: the equal step times were measured in the slow state), 170 (bisect: #534 `566bcf7f1` is the first bad commit of the 29 to ~600 ms step by intervention, 25 ms with the 8-line qwen3 loader hunk reverted; the second slowdown is #691's gate removal) and 124 (step 3 is not done for the Qwen3 decode example at `f747717f4`: 13 of 196 QMatMul launches on Vulkan; corrects "DONE FOR VULKAN").

### Not verified

- CUDA, other models, a loaded GPU, the gate with the feed on a workload whose arm is within the factor. One model, Vulkan only.

## v0.49.12 - 2026-11-23 (PM-allocated; rows 124 step 3 and 158 on CUDA; url 2.5.9; odd-N Q8_0 qmatmul fix row 169)

### Added

- `fuel-transformers/examples/gguf_resident_reach.rs` is device-generic (first argument `vulkan` or `cuda`; realizes through `pipelined_bridge::realize_one_as`) and prints the executor's arm counts and backlog feed per realize. Built with `--features dev-tools,cuda` it measured, on the RTX 4070 Laptop: bare one-op `QMatMul` graphs launch on CUDA in 9 of 9 cases; the loaded model is mixed (`QMatMul` launches Cuda/Cpu of 8: 4/4, 3/5, 3/5, 3/5 for Q4_0, Q8_0, Q4_K_M, Q6_K; 2 to 4 of 9 branches resolved to the CPU arm by the executor's own backlog); logits within ~2e-6 of the CPU run. The CUDA binding already carries a measured accuracy claim (row 128), so the Vulkan defect (GAP-393) does not recur.
- `gguf_resident_reach` prints a `timing` section (the same one-op `qmatmul` graph on the CPU device and the GPU device, median of 7). Measured on Vulkan, `--release`, RTX 4070 Laptop, k = n = 4096, copies included (every realize re-uploads the weight): gpu/cpu is 0.93 / 1.61 / 4.73 for Q4_0 / Q8_0 / Q4_K at m=1 and 1.74 / 0.87 / 0.58 at m=64. The static placement prior is not a timing; resident-weight steady state and CUDA are not measured.
- The executor feed is verified on CUDA: the ignored `bf16_decode_cuda_matches_cpu` now asserts the CUDA backlog is added to (1875 ns), retired exactly, and left `Some(0)` (no new `#[ignore]`).

### Added

- Row 158, retire on completion: the executor backlog now represents QUEUED work. `BacklogLedger::add_until(loc, ns, done)` and `retire_completed()` (new public methods; ARC-006 dispatch 1492/1492) take an estimate back as soon as a non-blocking probe reports its work finished; the ledger `Drop` still takes back anything left. Vulkan probe: the new `VulkanBackend::dispatch_clock()` / `DispatchClock` (dispatches recorded and retired; retired advances when a batch's fence is known signalled). CUDA probe: `record_completion_event` + `Event::is_complete`. On Qwen3-0.6B Q4_K_M decode on Vulkan (release, 2 rounds, box loaded: 7 to 8 other compilers running) retire on completion gives 29.5% of branches on the CPU arm and a 4403 / 4408 ms step, against 85% and 5370 / 5217 ms for the seeded never-retire mutant (`FUEL_BACKLOG_NO_RETIRE=1`) and 20% and 4470 / 4247 ms for an idle zero backlog (`QWEN3_FEED_ZERO=1` in `qwen3_vulkan_profile`); the arm counts do not equal the idle-zero run's. Not shown: CUDA on a real model, other models. The feed stays opt-in.

- `FUEL_PRINT_ARM_DECISIONS=<n>` (diagnostic, off by default): `ChainedSelector::select` prints, for the first `n` branches it resolves, each arm's backend and device, VRAM fit, load tier, latency including inbound transfer, backlog and the key it ranked on. First use, ROADMAP row 168: with the feed off, 38.7% of 1,500 real-model decisions went to the CPU arm (299 on load tier, 282 on estimated ns), the GPU arm's candidate device was `Vulkan { gpu_id: 0 }` in all of them while the realize ran on gpu 1, and the load tier outranked estimated latency including a 1.2 to 2.5 ms inbound transfer; no cause is claimed (row 168: decision inputs measured, cause not established).
- ROADMAP row 168: the 33 to 42% of branches that resolve to the CPU arm with the feed OFF, recorded as its own row.

### Changed

- The executor backlog feed (row 158) is now OFF by default and opt-in: `FUEL_BACKLOG_FEED=1`, or `fuel_dispatch::dispatch::set_backlog_feed_enabled(true)` (new public items `BACKLOG_FEED_ENV`, `set_backlog_feed_enabled`; ARC-006 dispatch budget 1488 -> 1492). Reason, measured with `examples/qwen3_vulkan_profile.rs` on Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070 Laptop, `--release`, 2 runs x 8 steady steps per cell): with the feed on the executor resolved 85 to 87% of 2248 branches to the CPU arm and the steady step was slower than the same code without it in 5 of 5 comparisons (+4% to +68%; about +14 to +18% on the quiet box); with it off the step is within 3% of the baseline on the quiet box, but 33 to 42% of branches still resolve to the CPU arm, so that share does not come from the feed. n is small, one model, Vulkan only; CUDA and other models not shown. Cause, shown by intervention: the feed's backlog accumulates during a realize and drains only at its end, so within a 2,248-branch decode step it reaches tens of ms against microsecond op latencies and later branches flip to the CPU arm; with the experiment switch `FUEL_BACKLOG_EXCLUDE_OWN=1` (own work subtracted; one realize at a time) the arm counts return to those of an idle zero backlog (20%) and the step to baseline. The fix landed: see the next entry (retire on completion); the feed stays opt-in. The tests that measure the feed (the Vulkan and CUDA llama tests, `gguf_resident_reach`) enable it explicitly; `qwen3_vulkan_profile` prints the executor's arm counts and backlog feed and honours the variable.

### Not verified

- That the CPU-arm choices on the toy model are right (static estimate); a real model; a decode loop; two CUDA devices; speed against the CPU kernel.

## v0.49.11 - 2026-11-22 (PM-allocated; rows 125 part 2 live check, 158 executor feed, 124 step 3; board 429 stage 2)

### Added

- `fuel-tensor/tests/vulkan_bridge_realize_live.rs`: a live check of `vulkan_backend::new_device_by_identity` and `new_device_from_env` folded into the existing ignored `mul_add_realize_on_vulkan_matches_reference` (no new `#[ignore]`). Measured with `gpu-run`, `--features vulkan`, this box (RTX 4070 Laptop + Radeon 610M), run alone: each adapter reopens at its ordinal; `FUEL_VULKAN_DEVICE` set to the 610M's UUID selects the 610M (the non-default adapter), a PCI address selects the 4070, a bad value errors naming the variable.
- A step printing `CARGO_HOME`, `RUSTUP_HOME` and `USERPROFILE` in each of the four self-hosted GPU jobs (`checkpoint-tests`, `cuda-metal-compile-check`, `device-tests` cuda and vulkan), the prerequisite for board 429 stage 2. None of the four installs a toolchain (`dtolnay/rust-toolchain` appears only in hosted `rust-ci` jobs).

### Not verified

- The new print step on the runner (not yet run); any CUDA constructor reading `FUEL_CUDA_DEVICE`; two identical cards; `--features cuda vulkan`.

### Row 158 executor feed, Vulkan slice

### Added

- The executor feeds the device backlog from its own submissions (ROADMAP row 158): `CompiledNode.est_ns` (`compiled::estimate_static_ns`), `dispatch::BacklogLedger` (RAII; `Drop` subtracts on Ok and unwind; CPU and 0 ns never added), `pipelined::feed_backlog` in both realize walks, and `optimizer_trace` counters `backlog_added_ns` / `backlog_retired_ns`. Work counts from submit to the end of the realize (an upper bound inside it); the estimate is static. 5 ledger tests, each clause sabotaged red.
- Measured with `gpu-run`, `--features vulkan`, `forward_with_kv_context_vulkan_matches_cpu`, 2 runs: added 1431 ns > 0, retired == added, device `Some(0)` after.

### Changed

- The injected-backlog phases A and C of that test now require arm 0 chosen more often than arm 1 (measured `[32, 3]` of 35) instead of every branch arm 0, because the real feed puts in-flight work in the backlog during a realize; phase B (1 h, all arm 1) is unchanged.

### Not verified

- CUDA (not built; `cfg(cuda)` is uncompiled by hosted CI); a real model; CPU-versus-GPU arm timing; that the 3 arm-1 choices are correct under a measured completion time.

### Row 124 step 3: a loaded model's QMatMul places on Vulkan (GAP-393)

### Added

- `fuel-transformers/examples/gguf_resident_reach.rs` (ROADMAP row 124 step 3): realizes a loaded, resident-quantized (Q4_0, Q8_0, Q4_K, Q6_K) synthetic llama, and bare one-op graphs, on a Vulkan device and prints which backend launched each `QMatMul`, plus the binding table, capability registry and cost/precision of the registered bindings. Before the fix every `QMatMul` ran on the CPU in every format and on both adapters while other ops ran on Vulkan (GAP-393).
- Vulkan `QMatMul` accuracy claim (the cause of GAP-393): `QMatMul` joins `seed_vulkan_matmul_accuracy` (152 cases, Q4_0 / Q8_0 / Q4_K / Q6_K; worst abs 4.7e-4, rel 1.6e-4, identical on the RTX 4070 Laptop and the Radeon 610M); claim 1e-3 / 1e-3 in `vulkan/qmatmul.fkc.md`, `QMATMUL_F32_CLAIM`, and 2 records in `fkc-verified-ledger.json` written by the project's merging writer (the file is re-sorted and the other 8 records refreshed: a noisy diff, 2 new records as data). The default accuracy-preference filter had been dropping the unclaimed Vulkan binding in favour of the bit-stable CPU kernel.
- `vulkan_claims_match_contracts.rs`: the claim test covers `qmatmul_vk` (5 claims) and `the_vulkan_qmatmul_binding_can_win_default_placement` (red on the unclaimed contract).
- `docs/gaps.md`: GAP-393, opened and closed (Vulkan).

### Changed

- `fuel-dispatch`: feature `vulkan` now also enables `dep:fuel-quantized` (the Vulkan accuracy seeder reuses the CUDA `QMatMul` measurement, whose module is now built for `cuda` or `vulkan` with `dev-tools`); `accuracy_qmatmul::measure_qmatmul_formats` adds an opt-in Q6_K case, `measure_qmatmul` (CUDA) is unchanged.
- `vulkan/qmatmul.fkc.md`: the body no longer says Q6K is not wired (it has the `qmatvec_q6_k` route, row 119).
- `fuel-transformers/tests/gguf_resident_quantized.rs`: its synthetic-GGUF helpers moved to `tests/common/gguf_synth.rs`, shared with the example (the 5 tests are unchanged and green).

### Measured

- `gpu-run`, `--features dev-tools,vulkan`, this box: all 8 `QMatMul` launches of the loaded model on Vulkan for Q4_0, Q8_0, Q4_K_M and Q6_K (before: all on the CPU) on the branch without the executor feed; with the executor feed of this change merged in, 7 of the 8 ran on Vulkan and 1 on the CPU (the executor resolved 1 of 9 branches to arm 1 under its own measured backlog, matching the single CPU launch; that it is the same node is not shown), so the loaded model's QMatMuls reach the GPU by default and the load-aware picker may move one off it; logits within ~2e-6 of the CPU run; bare graphs up to 64x4096x4096 also on Vulkan.

### Not verified

- CUDA placement of a loaded model (not run; `cfg(cuda)` is uncompiled by hosted CI and the CUDA edit here is a feature gate); a real GGUF; a decode loop; that Vulkan is faster than the CPU kernel for these shapes; the claim's headroom is 2.1x on abs at k = 8192.

## v0.49.10 - 2026-11-21 (PM-allocated; row 125 part 2)

### Added

- `fuel_ir::DeviceIdentity: FromStr`, `probe::identity_from_env`, `identity_from_value` (ROADMAP row 125 part 2): a typed device selector by UUID or PCI address. Foundation API budget raised 1916 -> 1923 for the seven new public items.
- `fuel_tensor::vulkan_backend::new_device_by_identity`, `new_device_from_env` (`FUEL_VULKAN_DEVICE`, `DEVICE_ENV_VAR`).

### Changed

- `mlmf` 0.11.29 -> 0.11.49 (crates.io pins in `fuel-formats`, `fuel-loaders`).

### Not verified

- A live `gpu-run` check that the by-identity constructors select the intended adapter; any CUDA constructor reading `FUEL_CUDA_DEVICE`.

## v0.49.9 - 2026-11-20 (lane-carried; row 156)

### Added

- `.coderipper.toml` declarations so the four portfolio rules that did not run now run (ROADMAP row 156): ARC-003 `[architecture.volatile]` (backend crates, vendor kernel libraries, BLAS routes, feature `cfg`), ARC-006 `[architecture.api_budget]` (each policy component's measured public-item count as a ceiling), ARC-007 `none = ["owns_data"]` (Fuel has no store), EFX-001 `pure = true` on `graph`, `quantized` and `facade` (0 effect references; the other five policy components name effects and are not tagged). Each value measured with `coderipper check <id>` at 81a370eda; no code change.

### Not fixed, stated

- ARC-004 (204 sites, policy components naming infrastructure types) is unchanged and stays row 156's open work. The rules now report real advisory findings (24 feature `cfg` attributes in `foundation`; 5 third-party re-exports), which are not suppressed.

## v0.49.8 - 2026-11-19 (lane-carried; row 167)

### Fixed

- **Four dependency vulnerabilities (row 167).** `cargo update -p zstd -p zstd-safe -p zstd-sys` (lock only, reached through `parquet` from `fuel-datasets`): `zstd` 0.14.2 -> 0.14.4 (RUSTSEC-2026-0391; fixed in ^0.13.4 or >=0.14.3), `zstd-safe` 8.1.0 -> 8.3.0 (RUSTSEC-2026-0398 and -0403; fixed in ^7.4.0 or >=8.2.0), `zstd-sys` 2.1.1 -> 2.1.3 (RUSTSEC-2026-0410; fixed in >=2.1.2). Fixing versions read from `cargo deny`'s advisory output.

### Added

- `deny.toml` (licence allow-list read from `cargo deny list`; advisory ignores only for notices with no fixed version, each with a reason and a 2026-12-18 expiry: `paste` RUSTSEC-2024-0436, `unsafe-libyaml` -2024-0449, `ttf-parser` -2026-0192, `chrono` -2026-0543) and `.github/workflows/cargo-deny.yml`: the gate over the default-feature graph (push, pull request, daily), plus a scheduled, NOT required `--all-features` job that keeps the optional `mkl` tree visible. `cargo deny check`: advisories, bans, licenses and sources ok on the default graph.

### Not fixed, stated

- The optional `mkl` feature's tree (seen only with `--all-features`): `intel-mkl-src` 0.8.1 (licence-file, no SPDX expression) and `ocipkg` 0.2.9 (RUSTSEC-2026-0449 unmaintained, RUSTSEC-2026-0450 path traversal, no fixed version). Reach: only a user who enables `mkl` and triggers the build-time OCI unpack. Decision dated 2026-11-24 in ROADMAP row 167 (replace `intel-mkl-src` with the portfolio's oneMKL route through FireLine).
- Branch protection for the new job is set by the PM after its first green run. The four portfolio rules that do not run (ARC-003, ARC-006, ARC-007, EFX-001) are missing declarations in `.coderipper.toml`, not code findings; ROADMAP row 156, dated 2026-11-20.

## v0.49.7 - 2026-11-18 (allocated at gate; rows 158, 165, 166, 167)

> **RELEASE HOLD stands.** What is shown: on a TOY model (a 2-layer Llama, `fuel-model-llama`'s `forward_with_kv_context_vulkan_matches_cpu`, `--features vulkan`) with a backlog INJECTED on the real Vulkan device, the executor's arm choice follows the backlog and the chosen CPU arm computes the same logits as the CPU reference (run 2026-11-17T11:06Z: backlog 0 -> 35 of 35 branches arm 0; 1 h -> 35 of 35 arm 1; back to 0 -> 35 of 35 arm 0). What is NOT shown: a backlog the executor measured itself (nothing feeds `backlog_add_ns` from real submissions, so the picker is inactive on measured load), a real model, CPU-versus-GPU arm timing, CUDA, more than two arms, nested regions, two real GPUs.

### Fixed (five layers, each found by a real `gpu-run` of the first execution of a non-zero arm on a GPU, and reproduced on CPU first)

- **`fuel-tensor` runtime lookup keyed by ordinal (layer 1).** The route picker builds every arm's device from `default_device_for(backend)` (Vulkan ordinal 0) and `backend_runtime_lookup_for` required an exact location, so where the realize device is not ordinal 0 (the RTX 4070 opens as `Vulkan { gpu_id: 1 }` on the development laptop) the Vulkan arm got no handle: no VRAM guard and no load signal, silently. A candidate on the realize backend now resolves to the realize device when it names it or carries the backend's default location; another explicit ordinal still gets none. Before the fix, under the same injected one-hour backlog: 35 of 35 branches arm 0.
- **`fuel-graph` lowering order with chained branches (layer 2).** The base run order puts a non-zero arm's clone run after the main chain and the reconverge reads arm 0's exit, so with arm 0 skipped nothing ordered the chosen arm before the reconverge: `input NodeId(6) of NodeId(7) not realized` for two or more chained branches (one branch came out right by luck).
- **`fuel-dispatch` cross-device arm 1 (layer 3).** The pathfinder's clones carried a `target_backend` but no placement, so the residency pass placed them on the pinned device, saw no crossing and inserted no inbound `Op::Copy` (`cpu kernel wrapper called with non-CPU input`), and nothing carried arm 1's result back to arm 0's device (the alias is a zero-copy view). Clones now get the alternative's placement and the arm gets an exit `Op::Copy` to arm 0's exit device.
- **`fuel-graph` skip set from liveness (layer 5 in finding order).** The residency pass CSEs one inbound copy between regions, so a copy needed by one branch's chosen arm sat in another branch's non-chosen arm and the per-branch skip sets dropped it. Skip = arm nodes not live under the route (a read of arm 0's exit reads the chosen exit), frozen and streaming.
- **`fuel-graph` placement of a chosen arm's late runs (layer 4 in finding order).** Just before the reconverge's run, not at the first arm slot (the first run opening an arm can be an arm-1 inbound copy shared with another region and early in the base order; moving the other arm-1 runs there put them before nodes they read: `Copy input NodeId(130) of NodeId(255) not realized`).

### Added

- `fuel_dispatch::optimizer_trace`: one place for what the optimizer dropped and the executor chose: a counter per arm index, region-pathfinder outcomes (candidates dropped by overlap, branches recorded, collapsed, rejected by `finalize_branches` WITH the reason, which `.ok().flatten()` used to discard), and lookups that returned no handle, per backend.
- `FUEL_PRINT_BRANCH_COUNT=1` also prints candidate -> chosen -> recorded counts, the arm each branch resolved to, every node the compiler thread sends, and what other region-selection policies would keep (today 18 and 17, laminar family 33 and 38, smallest-first 23, one-node 23 on the toy graph; selection only, nothing built).
- Tests: `choose_regions` pinned (9 tests, each of its four clauses removed in turn turns exactly its own test red); the load-aware picker test gated against sibling topology bumps (a `cfg(test)` lock, the retry deleted; 0 of 50 runs red where 32 of 40 were); chained-branch lowering for 1 to 4 branches times every arm combination, frozen and streaming; cross-device structural lowering families of 140 and 1548 cases; the criterion test, written and committed before its first run, runs at the end of `forward_with_kv_context_vulkan_matches_cpu` (no new `#[ignore]`).

### Test coverage of the lowering changes (they touch every branch graph)

- COVERED: single-device same-backend chains of 1 to 4 branches x every arm combination, frozen == streaming; CPU executor equality for 1 to 3 chained blocks x every mask; cross-device chains, STRUCTURAL only (the lowering order, no execution): two external inputs, 140 shapes, 1548 cases; the existing `run.rs` unit tests (streaming vs frozen byte-identity on branchless and branched single-device graphs, the device-alternating reorder); `fuel-dispatch` lib 882 passed under `vulkan,dev-tools`.
- NOT COVERED: CUDA (the `cfg(cuda)` code is uncompiled here and no CUDA graph was run), branches with more than two arms, nested regions, two real GPUs, multi-root realizes with branches, any real model (only the 2-layer toy), and cross-device equality at the EXECUTOR level on CPU (no second host-runnable backend exists): the executor proof is one Vulkan run of the toy model.

### Corrected (sentences that claimed more than was shown)

- `pipelined.rs` test `a_picked_multi_node_arm_realizes_equal_to_arm_zero_on_cpu` renamed `a_single_picked_multi_node_arm_realizes_equal_to_arm_zero_on_cpu`; its comment and its control's comment now say one branch.
- This file, v0.49.2: the release-hold progress sentence, the `Fixed (fuel-dispatch executor)` bullet and the `Not tested` line say the equality held for a graph with ONE branch only.
- `docs/gaps.md` GAP-385: the `(2) is partly shown` sentence says the same.
- ROADMAP rows 157 and 158 carry the finding with the exact error text and the status below.

### Not verified

- Whether any released version's picker ever chose arm 1 in production: not checked. Before 0.49.2 any arm 1 failed outright (the exit value was never carried); the region pathfinder (0.49.2 onward) is under the release hold; the older one-node fork pathfinder could chain only for two adjacent forks, which was not searched for.
- Hosted CI on this branch (the evidence that closes row 165).

## v0.49.6 - 2026-11-17 (allocated by pm-assist, row 158 slice 2)

> **RELEASE HOLD stands** (no Fuel publish / repin to a version containing `PlacementRegionPathfinder` until a GPU run shows a non-zero live branch count AND the picker choosing under injected load).

### Added

- `BackendStreams::estimated_backlog_ns` (`fuel-backend-contract`, defaulted to `None`): estimated ns of submitted-unfinished work on a device. `fuel_dispatch::dispatch::{backlog_add_ns, backlog_sub_ns, backlog_estimate_ns}`: the per-device counter behind it (`None` until a device has been fed; never a made-up idle). `DeviceRuntimeHandle` reports it (CPU `None`). `ranker::mock_backlog_lookup` test seam.

### Changed

- **`ChainedSelector` ranks arms by estimated completion time when any arm reports a backlog:** `backlog + the arm's latency (Judge-measured if the cell exists, else the static estimate) + inbound transfer`, under the unchanged VRAM guard. With no backlog reported on any arm the old queue-depth tier applies unchanged.
- **`pick_arm` prices each arm at pick time.** Candidates carried a zero `static_cost`, so arms tied and arm 0 won. `price_fork_candidates` now fills `static_cost` (registered `CostFn` / `cost_expr` over the fork's input shapes, caps from `derive_backend_caps`) and `inbound_transfer_ns` (`SystemTopology` per path, for inputs with a known producer placement).

### Tests (what they show)

- `optimize::tests::load_aware_pick_ranks_by_estimated_completion_through_realize`, through `realize_with_optimized_picking_env`: idle GPU -> GPU arm; one queued op with 1 us of backlog -> GPU arm (the old count tier sent this to CPU, which was the red); 1 h backlog -> CPU arm.
- `route_picker::tests::pick_arm_reads_static_cost_and_adds_backlog` (no Judge: the cheaper arm wins on its static estimate; a 1 h backlog flips it back) and `dispatch::tests::backlog_unfed_device_has_no_estimate_then_balances`.

### Not verified

- **Nothing in the executor feeds the backlog yet** (the tests inject it through a mock), so in production the new ranking is inactive: backlog `None` -> the old count tier. Feeding it (Vulkan per recorded batch; CUDA is `cfg(cuda)`) is the next slice.
- No GPU run, no kernels executed, the live picker under real load is not shown; `MAX_REGION_NODES` = 64 is still an unmeasured placeholder; transfer pricing is the topology's estimate, not measured.

## v0.49.5 - 2026-11-16 (allocated by pm-assist, row 158 slice 1, DRAFT)

> **RELEASE HOLD stands** (no Fuel publish / repin to a version containing `PlacementRegionPathfinder` until a GPU run shows a non-zero live branch count AND the picker choosing under injected load).

### Changed

- **`fuel-dispatch` region pathfinder: every feasible alternative stays a branch arm.** `REGION_COMPETITIVE_FACTOR` (the factor-2 gate on an idle-system estimate) is removed: which device is faster depends on load at run time, which only the executor sees. Arm 0 stays the idle-system winner. The old sibling test (`..._is_not_competitive`, expected 0 branches) is inverted to `cross_device_cpu_arm_far_slower_than_the_gpu_is_still_kept_as_an_arm` (red before the change, green after).
- Bound on arms: one alternative per region, interiors disjoint, each at most `MAX_REGION_NODES` (64, **still an unmeasured placeholder**; measurement is a separate slice).

### Not verified

- No GPU run; the live branch count is not re-measured here. The executor's load-aware pick (estimated outstanding cost + transfer) is the next slice; today's pick uses the existing count-bucket load tier only.

## v0.49.4 - 2026-11-16 (allocated by pm-assist)

### Changed

- CI: the Portfolio job's CodeRipper workflow pin moves from `58e2f7ab` (0.43.77) to `c72a6e03` (0.47.5); `.coderipper.toml` rule names migrated to the numbered ids (`ci-security` -> `SUP-017`, `licence` -> `SUP-016`). No code change; no version files touched (PM allocates).

## v0.49.3 - 2026-11-15 (PM-allocation pending)

> **RELEASE HOLD (PM 2026-11-15) stands:** no Fuel publish and no repin to a version containing `PlacementRegionPathfinder` until a GPU live-branch-count run shows a non-zero count and a cross-device picked-arm equality run is shown.

### Changed

- **Fixed (`fuel-dispatch` planner): the region pathfinder could never see a second placement on a production realize.** Live run, Vulkan tiny-Llama test at `db0c1f7a2`: every optimize left 0 `Op::Branch`, and 0 of 165 nodes had two placements, because `compile_plan` prunes each node's `AlternativeSet` to the device the DP (or the greedy relaxed prune) committed. The pruned-off candidates are now kept in the new `ExecutionPlan::off_device` map (`off_device_alternatives(id)`; nothing on the realize path reads it) and `PlacementRegionPathfinder` reads both. Competitiveness now prices an inbound transfer only at an arm's entry nodes (a candidate's `time` includes the transfer of its inputs, which interior edges do not pay). Born-red test `cross_device_residual_block_forks_through_the_production_options_shape` (GPU realize device, CPU fallback, transfer estimator, cost population on: the options shape `build_optimized_graph` builds) fails without the off-device read; sibling `cross_device_cpu_arm_far_slower_than_the_gpu_is_not_competitive` keeps it from passing by recording a region unconditionally. The older `PlacementForkPathfinder` was equally unreachable on that path.
- Test only: the two picked-arm tests in `pipelined.rs` rebuild and retry (at most 20 times, only on `TopologyChanged`) when another test bumps the process-wide topology generation between stamping and realize. Measured on the full `fuel-dispatch` lib suite at 17 threads: 4 failures in 60 runs before, 0 in 60 after; every failure message was `execution plan was built against topology generation 1, but generation N is now current`. Other `live_gen` capture sites in `pipelined.rs` have the same hazard and are not changed yet.

### Not verified

- Live branch count after the planner fix (same Vulkan tiny-Llama test, `gpu-run.exe`): still 0. Placements are now visible (42 and 46 of 165 nodes have two in two of the four optimize calls) but every candidate region's CPU arm is rejected by the competitive factor: arm totals of 4 to 23 ns against 0.36 to 2.1 ms, almost all of it the entry transfer of tiny tensors. A CPU arm is not competitive against a GPU on this model, so a non-zero count needs near-parity alternatives (another GPU, another backend on the same device, kernel variants), none of which this pathfinder produces. Tiny model only (dim 8, 2 layers); not measured on a real-size model.

## v0.49.2 - 2026-11-15 (PM-allocation pending)

> **RELEASE HOLD (PM 2026-11-15): no Fuel publish, and no Lightbulb or other repin, to any version containing `PlacementRegionPathfinder` until (1) a GPU live-branch-count run on a real model AND (2) a numerical-equality run of a picked CROSS-DEVICE multi-node arm have both been shown.** Progress on (2): with ONE branch in the graph, a picked multi-node arm runs to the same numbers as arm 0 on the host with both arms on the CPU backend (executor path, see Fixed); with two or more chained branches it did NOT (corrected 2026-11-17: `input NodeId(6) of NodeId(7) not realized`, fixed in v0.49.7 (pending PM allocation)); the cross-device case (copies at the arm's entry and exit) is not shown. The GPU run is blocked on board 446.

### Changed

- **Fixed (`fuel-dispatch` executor), for a graph with ONE branch only: realizing a picked arm other than arm 0 failed.** (Corrected 2026-11-17: this fix carried the chosen exit's VALUE to the reconverge, but did not order the chosen arm's run before it; with two or more chained branches the same error returned and was fixed in v0.49.7 (pending PM allocation), see row 158.) The reconverge node reads arm 0's exit, arm 0 is skipped when another arm is chosen, and nothing carried the chosen exit's value to it: `PipelinedExecutor: input NodeId(3) of NodeId(4) not realized` (seen on a host-built residual block with route `{branch: 1}`; this applied to every branch, including the one-node forks). The compiler thread now emits a zero-copy `ViewOf` alias from the chosen exit to arm 0's exit right after compiling it (`arm_exit_alias_item`). Tests `a_single_picked_multi_node_arm_realizes_equal_to_arm_zero_on_cpu` (renamed 2026-11-17 from `a_picked_multi_node_arm_realizes_equal_to_arm_zero_on_cpu`, one branch only; equal to arm 0 on the host, arm 1 built by the pathfinder's own `record_branch`) and `a_picked_multi_node_arm_that_differs_changes_the_result` (positive control: a clone with a different middle op gives different numbers, so the route really runs arm 1). The equality test was red before the fix.
- `fuel-dispatch`: new `PlacementRegionPathfinder` (`region_pathfinder.rs`, public consts `MAX_REGION_NODES` = 64 and `REGION_COMPETITIVE_FACTOR` = 2, both unmeasured first-slice values) replaces `PlacementForkPathfinder` in `PassRegistry::default_passes` and `default_passes_with_runtime_fusion`. It records one `Op::Branch` per single-entry single-exit region (chain, residual block, fan-out that rejoins) with arm 1 a clone of the whole stretch on one alternative placement; a one-node region is the old fork, so isolated forks are unchanged. Born-red tests `transformer_shaped_graph_forks_residual_blocks_as_multi_node_regions` and `fan_out_that_rejoins_is_one_multi_node_region` fail under the old pathfinder (checked by swapping it back: 8 forks, then 3) and pass now; sabotage siblings cover a node read from outside, a node without the alternative kernel, and a single-placement graph. `PlacementForkPathfinder` stays exported.
- `fuel-tensor`: live `Op::Branch` counter on the production optimize (`optimize_branches()`, `optimize_branches_thread_local()`, and `FUEL_PRINT_BRANCH_COUNT=1` to print it), counted after bake so it is what the runtime picker can see (row 157 first slice). `fuel-dispatch` test `transformer_shaped_graph_forks_only_single_consumer_nodes_today` pins today's behaviour: on a transformer-block-shaped graph with every op on two placements, 8 one-node forks, none at the fan-out or the residual join.
- `ROADMAP.md` rows 158 to 164 and `docs/gaps.md` GAP-386 to GAP-392: plan items 1 to 7 of the planned-vs-built audit, each with the audit as evidence (item 7 folds into the FireLine-seam rows).
- `docs/design-notes/2026-11-15-planned-vs-built-audit.md`: PM-requested audit of the architecture docs against the code at `ad9466459` (what is built, partial, stub, absent; doc-vs-code disagreements; ordered plan). Static greps only; no test was run.
- Docs only: ROADMAP row 157 (multi-node placement pathfinder; it did not land with #687), new `docs/gaps.md` row GAP-385, and the design note `docs/design-notes/2026-11-15-multi-node-placement-pathfinder.md` (region choice, fan-out and residual joins, disagreement fallbacks, red-first tests). No code.

### Not verified

- Not tested: chained branches with a non-zero arm (found failing on 2026-11-17 and fixed in v0.49.7 (pending PM allocation)), a picked CROSS-DEVICE multi-node arm run to equal results (only the same-backend, single-branch host case is), a picker choosing arm 1 through the streaming entry (the test passes the route explicitly because same-backend arms cannot be told apart by placement), nested regions (a block region and a region inside it are not both built), the effect on a real model (live branch count, node growth from cloned arms).

- The note's hypotheses (nested-branch coupling, alternatives kept per node) are marked in the note and not measured.

## v0.49.1 - 2026-11-15 (PM-allocation pending)

### Changed

- Docs only: `ROADMAP.md` ("Graph optimizer architecture") and `docs/architecture/04-optimization.md` (sliding window) now state that a transaction is a region and the swap unit is the decision point, superseding the whole-graph `Arc<Graph>` wording, and record that the code at `ed3ce9746` has no transaction, frontier or in-flight switch (`optimize_graph` mutates in place, synchronously).

### Not verified

- The code claim is a search by name over `fuel-graph/src` and `fuel-dispatch/src`; other crates were not searched.

## v0.49.0 - 2026-11-15 (PM-allocation pending; BREAKING)

### Breaking

- `fuel-graph::QuantType` gains `Iq4Nl`, `Iq4Xs` and `Iq3S` (the enum is not `non_exhaustive`: a downstream exhaustive `match` fails to compile). Storage and dequantization only.

### Added

- CPU `QMatMul` for IQ4_NL, IQ4_XS and IQ3_S (`qmatmul_iq4_nl_f32`, `qmatmul_iq4_xs_f32`, `qmatmul_iq3_s_f32`, wired in `fuel-dispatch`). **Float route only (board 307, PM 2026-11-15):** weights stay quantized in memory, each weight row is dequantized to f32 and multiplied against the f32 activations; there is no quantized-by-quantized product and no integer dot. (The integer-dot kernels were already removed from every published crate on 2026-11-01; `fuel_quantized::matmul` is dequantize-then-`dot_f32`.)
- `WeightStorage::from_ggml_bytes` keeps Q3_K, Q5_K, IQ4_NL, IQ4_XS and IQ3_S quantized (it admitted Q8_0, Q4_K, Q6_K): the five types that held the 27B's 297 projection tensors on the 4-8x f32 path.
- `fuel-cpu-backend/tests/qmatmul_float_route.rs`: each of nine formats against an f64 product of the f32 activations and the dequantized weights (worst error < 2e-6 of the term scale, ragged tile included), with a control that the kernel is far from the same product with 8-bit-rounded activations. `fuel-dispatch` end-to-end test through the pipelined executor for the five new formats.

### Changed

- ROADMAP row 129 and the `qmatmul_q4_0_f32` doc comment said the CPU kernel quantizes the activations to 8 bits (3e-3 to 8e-3 off the exact product); both were stale since 2026-11-01 and now say what the kernel does.
- No CUDA or Vulkan kernel exists for the IQ formats: the CUDA dispatch returns "no device kernel" for them (the host fallback runs), Vulkan reports them unwired.

### Not verified

- No CUDA build, no GPU run (the CUDA arms were edited, and `fuel-cuda-dispatch` is not compiled without `--features cuda`, which needs the forge). `Q8_1` still has no float dequantization (GAP-125) and is not a weight format.
- IQ4_NL / IQ4_XS / IQ3_S are tested on random blocks (a small finite `d`), not on a real file's blocks; their `to_float` is `fuel-quantized`'s own, checked there.
- The qwen35 GGUF loader (fuel#685) has a test that pins these five types as "cannot stay quantized"; whichever of the two lands second must update it.
## v0.48.2 - 2026-11-15 (PM-allocation pending)

### Added

- `fuel-transformers::models::lazy_qwen3_5_gguf`: the GGUF `qwen35` loader (ROADMAP row 118, milestone M1 of `docs/design-notes/2026-11-14-qwen35-27b-plan.md`). `qwen3_5_config_from_gguf_content` derives `Qwen3_5Config` from the `qwen35.*` metadata (layer kinds read from the tensors and checked against `full_attention_interval`; the multi-token-prediction block is not part of the decoder), and `Qwen3_5Weights::from_gguf_paths` / `from_gguf_content_and_bytes` load the weights over a single file or a `gguf-split` set. Q8_0, Q4_K and Q6_K projections stay quantized (`WeightStorage::Ggml`); other types are dequantized to f32 within `Qwen3_5GgufOptions::f32_fallback_budget_bytes` (default 8 GiB) and refused by name beyond it; `Qwen3_5GgufReport` lists what stayed quantized.
- The value rules (decoder norm gains stored final, `ssm_a` = `-exp(A_log)`) are explicit options (`Qwen3_5GgufValueRules`) and `Qwen3_5GgufReport::value_rules_verified` is `false`: they are hypotheses until milestone M2.
- `tests/gguf_qwen35_loader.rs` and the header-only fixture `tests/fixtures/qwen35_27b_q4km_tensors.tsv` (866 tensors of the real 27B Q4_K_M file): the config derives (64 decoder layers = 48 Gated DeltaNet + 16 full attention, untied head), all 866 tensors are accounted for (850 mapped by the name map, the head, and 15 in the MTP block), and 297 projection tensors (Q3_K x2, Q5_K x142, IQ4_NL x9, IQ3_S x2, IQ4_XS x142) cannot stay quantized yet.

### Not verified

- No tensor VALUE of a real file was checked (milestone M2); the synthetic-file tests show what the loader does, not that the rules are right.
- No forward pass runs from a GGUF-loaded model; the 4B Q6_K blob was not loaded in this change.
- The 27B cannot be loaded for real until IQ4_XS, Q5_K, IQ4_NL, IQ3_S and Q3_K reach `QMatMul` (M1 part b: `QuantType` variants and kernels), or the f32 fallback is replaced; the token embedding is held as f32 (5 GB for the 27B).
## v0.48.1 - 2026-11-15 (PM-allocation pending)

### Changed

- Dependency lockstep onto the published Baracuda / Unpopped / Fireline line: `baracuda-*` `0.1.0-alpha.94` to `0.1.0-alpha.148` (all 18 workspace pins), `baracuda-cuda-seam` `0.45.0` to `0.47.0` (pulls `baracuda-cuda-emit` 0.47.0), `unpopped-vocab` `0.45.12` to `0.47.0`, `fireline-grammar` `~0.1` to `~0.4`, `fireline-synth` `~0.2` to `~0.4`. The lock now holds ONE `unpopped-vocab` (0.47.0); the duplicate that `baracuda-kernels-types` alpha.94 forced is gone.

### Verified

- `cargo check --all-targets` and `cargo test` on `fuel-dispatch --features telemetry,baracuda-types,jit`, `fuel-kiss-ref-backend` and `fuel-graph`: no source change needed, no failure.

### Not verified

- No CUDA build and no GPU run: `--features cuda` re-runs the baracuda kernel forge (the forge hash follows the pin, so a cold 2 h forge) and `fuel-cuda-backend` / `fuel-cuda-dispatch` have not been compiled against alpha.148 or cuda-emit 0.47.0 (breaking: `Cuda::lower_kernel` lowers memory/control statements). Needs a forge slot and the PM's go.
- Baracuda's own `structure_key_token` is now sk8; Fuel's deriver moved to sk8 in fuel#683 (0.48.0, merged), so the two now agree on the version; a Baracuda-vs-Fuel byte-match on a CUDA build has not been run.

## v0.48.0 - 2026-11-15 (PM-allocation pending; BREAKING)

### Breaking

- `fuel-dispatch` (`telemetry` feature): the structure-key deriver moves **sk6 to sk8** (KISS 0.18.0 at `11407f7`). Every derived token changes (`sk8|` prefix), so a persisted `sk6`/`sk7` token is re-derived, never decoded.
  - Every per-operand sub-key carries the operand's own dtype as a mandatory part before `dl`/`dc`; cells differing in any one operand's dtype derive different keys, and a reserved dtype in any operand declines.
  - `GemCell` gains `block_length: Option<u32>` (the `g16`/`g32` coordinate after `q<sdt>`; a source break for every `GemCell { .. }` literal), and a `ctr` cell whose `<wdt>`, `<out>` or `q<sdt>` is not a dtype some operand carries declines.
  - `DeriveDecline` gains `BlockLengthMissing`, `BlockLengthUnsupported` and `OperandDtypeDisagrees` (the enum is `non_exhaustive`).
  - `MAX_OPERANDS` is 16 (was 8).

### Added

- `DeclaredFacts::vec_access_cap_bytes` and `with_vec_access_cap_bytes`: the target namespace's vector-access cap (KISS-CLASSIFY §6.8-0018), 16 when absent, a zero cap declines (ROADMAP row 110).
- `tests/kiss_derivation_vectors.rs` feeds the 75 derivation vectors, `ctr` included (ROADMAP row 109): operand-axis roles become a `GemCell`, role-level declines are compared by name, and the outcome sets are pinned.

### Changed

- Corpus re-vendored byte-for-byte at KISS `11407f7`: `structure_key_vectors.json` (36 positive, 38 decline), `structure_key_derivation_vectors.json`, `dtype_manifest.json` (`fuel-dispatch/fixtures/kiss-corpus/PROVENANCE.md`). The `cell_class_ndx_index_role_declared` cell now uses an f32 index operand because the vector's bytes spell `f32` for it.
- `op_manifest.json` and the OpAttrs corpora are not re-vendored (the matmul accuracy-bound blob has no Fuel consumer yet).

### Not verified

- 14 derivation vectors are NOT-EXPRESSIBLE (an `i4` or `f8e4m3fnuz` operand; no such `DType`, GAP-097); the block-length logic they exercise is measured on f32 analogs in `kiss_structure_key_byte_match.rs`.
- Baracuda's own `structure_key_token` is unchanged; this is Fuel's independent deriver.

## v0.47.36 - 2026-11-14 (PM-allocation pending)

### Changed

- `MmapedSafetensors` and `BufferedSafetensors` moved from `fuel-loaders` to `fuel-formats` (`fuel_formats::safetensors`), next to `MmapedFile` (ROADMAP row 156, fuel#680: ARC-004 cure, step 1). `fuel_loaders::safetensors` re-exports them, so they are the same types and no caller or published path breaks. About 144 files repoint their `use` / signature paths to `fuel_formats::safetensors`; `fuel-nn`, `fuel-transformers`, `fuel-model-llama` and `fuel-model-phi` gain a `fuel-formats` dependency; `fuel-formats` gains `mlmf-core`, `mlmf-safetensors` and `yoke`, and `fuel-loaders` drops `yoke`.

### Measured

- See the PR body for ARC-004 before/after (local coderipper 0.43.54 on committed HEAD).

### Not verified

- CI on this head; the move was checked on this Windows box only (`--all-targets` check of the seven touched crates, tests of `fuel-formats` and `fuel-loaders`, clippy `-D warnings` on `fuel-formats`, `fuel-loaders`, `fuel-nn`).
## v0.47.35 - 2026-11-14 (PM-allocation pending; docs only)

### Added

- `docs/design-notes/2026-11-14-qwen35-27b-plan.md` and ROADMAP row 155: plan for the Qwen3.5/3.8 27B: the real 27B Q4_K_M header (read by HTTP range request), the recurrent-state slot layout, the paged hybrid decode trait with prefix sharing off by design, the Pascal (P40) route and milestones M0-M5. No code change.

### Measured

- Header of `unsloth/Qwen3.8-27B-GGUF` `Qwen3.8-27B-UD-Q4_K_M.gguf`, bytes 0-33,554,431: 866 tensors, 50 keys, header ends at byte 10,996,621; 65 blocks (48 recurrent, 16 full attention, 1 MTP); `output.weight` present.

### Not verified

- The name map and value rules against 27B tensor values; sm_61 kernels; any speed or memory figure beyond arithmetic.

## v0.47.34 - 2026-11-14 (PM-allocation pending; docs only)

### Added

- `docs/design-notes/2026-11-14-arc004-cure.md` (fuel#680): per group, whether the 204 ARC-004 sites are a real layering violation or a declaration question, the cure and its cost, the order, what to accept for now, and what the splits look like once clean. No code change.

### Measured

- coderipper 0.43.54 on `origin/main` 26c619dc4: ARC-004 reads 10,055 public signature sites in policy components and reports 204 (the same 204 as CI's 0.43.77 job). Declaration experiments in a scratch worktree: `loaders` as policy gives 24; `fuel-memory` as its own adapter component gives 93.

### Not verified

- That the proposed move of `MmapedSafetensors` into `fuel-formats` compiles cleanly (not tried); the declaration experiments were run on the local 0.43.54 only.

## v0.47.32 - 2026-11-14 (PM-allocated; CI only)

### Changed

- `.github/workflows/rust-ci.yml`: the `portfolio` job now calls coderipper's reusable workflow at 58e2f7ab (installs 0.43.77) instead of 33bd9292 (0.9.37). The old binary could not parse the `[architecture]` table from v0.47.30 (TOML parse error at `.coderipper.toml` line 59). No code change.

### Not verified

- The portfolio job on this PR: read its whole log before calling it green. The `fuel-cuda-backend` "multiple versions of unpopped_vocab" error is separate (baracuda-kernels-types alpha.95 still requires unpopped-vocab ^0.43.2) and waits on a Baracuda publish.
## v0.47.31 - 2026-11-14 (PM-allocated)

### Added

- `fuel-loaders`: sharded GGUF (`gguf-split`, `<prefix>-00001-of-0000N.gguf`) loads as one model (fuel#660, Lightbulb B5). `MmapedContent::from_path` given any `-NNNNN-of-MMMMM.gguf` name opens the whole set found next to it; `MmapedContent::from_paths(&[..])` takes an explicit list in any order; `Content::from_shards` parses the set over `mlmf-gguf`'s `ShardedGguf` (set validated: count, numbering, `split.*` keys; metadata is shard 1's; nothing copied or merged). New `MmapedContent::bytes_at(start, len)` resolves a tensor position to its shard (typed error for a range outside or across shards, never a panic); `shard_count`, `shard_mmaps`.
- Tensor positions of a shard set are in the shards laid end to end (`Content::tensor_data_offset` is 0, `TensorInfo::offset` the position), so the existing `tensor_data_offset + info.offset` expression still gives the position.

### Changed

- `mlmf-core`/`-gguf`/`-source-file`/`-awq`/`-safetensors` 0.7.26 -> 0.11.29 (`fuel-loaders`).
- The `from_gguf` loaders (`lazy_quantized_{llama,qwen2,qwen3,qwen3_moe,gemma3,glm4,lfm2,phi3,smollm3,t5}`, `fuel-model-phi`) read tensor bytes through `MmapedContent::bytes_at`, so a first-shard path loads a sharded model; an out-of-range tensor is now a typed error instead of a slice panic.
- `MmapedContent::mmap()` / `into_parts()` return the FIRST shard's mapping for a sharded model (documented; use `bytes_at`).

### Measured

- `cargo test -p fuel-loaders`: all ok, including the new `tests/gguf_sharded.rs` (6 tests on synthetic 1-3 shard sets with distinct per-shard values); with `bytes_at` forced to shard 0 the two read-from-the-right-shard tests fail (sabotage, reverted). `cargo test -p fuel-transformers --test gguf_resident_quantized_qwen3` ok (4); clippy `-D warnings --tests` clean on loaders, transformers, model-phi; `cargo check --all-targets` clean on those plus fuel-tensor-tools, fuel-examples, fuel-lazy-examples, fuel-inference.

### Not verified

- No end-to-end `from_gguf` on a real or synthetic sharded MODEL (only the loader and `bytes_at` layers are tested); no real split file (the 15 GiB 27B is not on this box). `fuel-tensor-tools` still reads a single file by seek.

## v0.47.30 - 2026-11-14 (PM-allocated)

### Added

- `.coderipper.toml`: fuel's `[architecture]` declaration (ARC/MOD programme, ROADMAP row 153): 14 components over the 44 workspace crates, 13 layers bottom first (foundation, contract, graph, backends, runtime, kernel-adapters, tensor, models, facade, applications, examples), derived from the committed crate graph, with the fuel-graph module cycle recorded as an exception (owner fuel, after GAP-380 (b), ROADMAP row 154). `ratchet = true`. No code changes.

### Measured

- coderipper 0.43.54 on this branch, `--workspace --profile extended`: ARC-001 0 findings over 178 judged edges, ARC-002 0 cycles over 14 components and 62 edges, ARC-005 0 reported. (ARC-003/-004/-006/-007/-012 still report not-run: they need `[architecture.volatile]`, `api_budget`, `owns_data` or `composition` entries, not declared yet.)

## v0.47.29 - 2026-11-14 (PM-allocated)

### Changed

- Repin to the Unpopped 0.45.12 line: workspace `unpopped-vocab` 0.43.2 -> 0.45.12, `fireline-synth` ~0.1 -> ~0.2, `baracuda-cuda-seam` `=0.1.0-alpha.106` -> 0.45.0 (the first seam release that requires `unpopped`/`unpopped-vocab` ^0.45.12 and `fireline-synth` ~0.2, so the lock keeps one copy of each on the seam path). `kiss-ops-vocab` was already at its newest (0.4.0). `Cargo.lock` also moved `baracuda-nvrtc`/`-nvrtc-sys`/`-types` alpha.94 -> alpha.139 as the seam requires.
- KISS 0.16.0 window-op OpAttrs (`padding_lo`/`padding_hi`): fuel has no window-op blob encoder or pinned blob fixture (searched `*.rs`/`*.json`), so nothing to regenerate here; the encoding arrives through the vocab crates.

### Measured

- `cargo test -p fuel-dispatch --features jit --no-fail-fast`: all result lines ok (896 lib tests among them); `cargo check -p fuel-dispatch --features jit --all-targets` clean.

### Not verified

- `fuel-cuda-dispatch` (`jit` feature) and the CUDA path: not compiled (needs the CUDA forge; warm worktree only). `baracuda-kernels-types` still carries its own `unpopped-vocab` 0.43.2 copy in the lock (latest published is alpha.95).

## v0.47.28 - 2026-11-13 (PM-allocated)

### Changed

- `fuel-backend-contract`: the quantized traits (`DynQuantizedStorage`, `QuantizedDeviceKernels`) now live in `dyn_backend.rs` next to `DynBackendStorage`/`DynBackendDevice`, which name each other; `quantized.rs` is a re-export facade, so `fuel_backend_contract::quantized::*` and the crate-root re-exports are unchanged. Removes the `dyn_backend` <-> `quantized` 2-module cycle (ARC/MOD programme, PM ruling C 2026-11-13; coderipper MOD-002 on `-p fuel-backend-contract` (local 0.43.20): 1 Low -> 0). No behaviour change: `cargo test -p fuel-backend-contract` 17 passed, clippy `-D warnings --tests` clean, `cargo check --all-targets` clean for fuel-backend-contract, fuel-cpu-backend, fuel-quantized, fuel-loaders, fuel-graph, fuel-tensor.

### Not verified

- `fuel-cuda-backend` and `fuel-metal-backend` (they import the traits through the unchanged `quantized::` path) were not compiled here.

## v0.47.27 - 2026-11-13 (PM-allocated)

### Changed

- `fuel-metal-backend`: doc comments on the public items of `device.rs`, `storage.rs` and `quantized.rs` (`MetalDevice`, `MetalStorage`, `QMetalStorage` and their methods, the resource-option consts). ARC/MOD programme, coderipper MOD-001 on `-p fuel-metal-backend` (local 0.43.20): 77 of 97 public items undocumented (Low) -> Info. Docs are one-line descriptions from the item names and signatures. Documentation only.

### Not verified

- That the crate compiles: `fuel-metal-backend` does not build on this Windows box (macOS-only), so only rustfmt and the MOD-001 check ran locally; CI builds it on the macOS legs.

## v0.47.26 - 2026-11-13 (PM-allocated)

### Changed

- `fuel-quantized`: `group_for_quantization` / `group_for_dequantization` moved from `utils.rs` into `k_quants.rs`, next to the `GgmlType` trait they are bounded by, which removes the `k_quants` <-> `utils` 2-module cycle (ARC/MOD programme, coderipper MOD-002 on `-p fuel-quantized` (local 0.43.20): 1 Low -> 0). Behaviour unchanged: the functions were `pub(super)` with `k_quants` their only caller; `cargo test -p fuel-quantized` 40 passed, clippy `-D warnings --tests` clean. The other MOD-002 cycles are not touched; `fuel-backend-contract` `dyn_backend` <-> `quantized` is structural (a trait method returns the quantized trait, which takes the dyn storage) and needs a design ruling.

## v0.47.24 - 2026-11-12 (PM-allocated)

### Changed

- `fuel-vulkan-dispatch`: doc comments on all 85 undocumented public items in `vulkan_dispatch.rs` (37 `pub mod` groups and the per-dtype kernel-binding wrapper fns). ARC/MOD programme, coderipper MOD-001 on `-p fuel-vulkan-dispatch` (local 0.43.20): 85 of 127 public items undocumented (Low, 67%) -> 0 findings. The wrapper docs are uniform one-liners naming the op and dtype; they state no per-op contract beyond what the code does. Documentation only; clippy `-D warnings --tests` clean.

## v0.47.23 - 2026-11-12 (PM-allocated)

### Changed

- `fuel-quantized`: doc comments on the public block types (`k_quants.rs`, `iq4.rs`, `iq_grid_types.rs`, `tq_mx_types.rs`), the `QK*` constants and `QuantizedType`/`cpu_zeros` (`cpu.rs`). ARC/MOD programme, coderipper MOD-001 on `-p fuel-quantized`: 48 of 69 public items undocumented (Low, 69%) -> 10 (Info, 14%). The 8 grid tables in `iq_grids.rs` stay undocumented on purpose: the file is GENERATED by `scripts/gen_iq_grids.py` (a hand edit would fail its `check`), so their docs belong in the generator (not done here). Documentation only.

## v0.47.22 - 2026-11-12 (PM-allocated)

### Changed

- `fuel-formats`: doc comments on the public GGUF wire-format items (`gguf.rs`) and the pickle `Object`/`Stack` accessors (`pickle.rs`). ARC/MOD programme (PM 2026-11-12), coderipper MOD-001 on `-p fuel-formats`: 1 Low finding (33 of 56 public items undocumented) -> 0 findings. Documentation only; `clippy -D warnings` and `cargo doc -D warnings` clean.

## v0.47.21 - 2026-11-12 (PM-allocated)

### Changed

- `ROADMAP.md`: new row 153 (ARC/MOD hygiene programme): the measured non-Info fuel findings (coderipper 0.43.20 at `d082e554`: MOD-003 2, MOD-001 4, MOD-002 10) with the order of work and the `[architecture]` declaration step.

## v0.47.20 - 2026-11-12 (PM-allocated)

### Changed

- `fuel-dispatch`: `variant_bake.rs` and `fkc/verify/seed_cuda_accuracy.rs` import `JudgeOracle`, `composite_ns`, `default_backend_rates` and `DEFAULT_ACCURACY_BOUND` from `crate::ranker` (the owner's re-export) instead of its inner files. ARC/MOD programme (PM 2026-11-12), coderipper MOD-003: 2 findings -> 0 (`coderipper check MOD-003 -p fuel-dispatch`; the same command at `d082e554` reports 2). No behaviour change.

## v0.47.19 - 2026-11-12 (PM-allocated)

### Changed

- `fuel-dispatch` (`optimize.rs`) and `fuel-graph` (`opt.rs`): when the pinned device is CUDA and no kernel is bound for a fused op on it, `optimize_graph_with_passes` lowers that node to its primitive recipe BEFORE planning (`lower_selected_fused`; allowlist `LOWER_WHEN_NO_DEVICE_KERNEL = [PAGED_ATTN]`). A bound kernel (CPU, or a future CUDA one) keeps the fused node. GAP-380 / ROADMAP row 149 (a1). Measured on the experiment branch (n=1, not a quiet-box run): mid decode 50.7 ms/token against 104.8 fused-on-host.
- Verified on the (a1)+(a2) stack on the RTX 4070 through `gpu-run`: `bf16_paged_decode_matches_contiguous_on_cuda` (argmax matches over 6 steps).

### Not verified

- Placement of `Cast`/`MaskedFill` on CUDA depends on the seeded ledger now in main (#658); the (a4) device tests are not written yet.
- Models other than the llama test fixtures; half-precision and the Baracuda `BatchPagedDecodePlan` fast path (row 149 (b)).

## v0.47.18 - 2026-11-12 (PM-allocated)

### Added

- `fuel-dispatch` (`pipelined.rs`): a CUDA arm for `Op::Iota` (host-generated F32 ramp uploaded to the node's placed GPU; before this a CUDA-stamped Iota failed with "only CPU is wired today, got Cuda"). GAP-380 / ROADMAP row 149 (a2), the prerequisite of (a1).
- `fuel-dispatch` (`optimize.rs`, `pipelined::check_direct_arms_wired`): a plan-time guard so a node placed on a backend the executor has no arm for fails at PLAN time naming the node and op (today: `Iota`).
- `fuel-dispatch/tests/cuda_iota_live.rs` (feature `cuda`, requires a GPU, fails without one): the CUDA Iota is the position ramp (lengths 4 and 37); passes under `gpu-run`.

### Not verified

- A CUDA kernel consuming the CUDA Iota is covered only by `fuel-model-llama` `bf16_paged_decode_matches_contiguous_on_cuda` on the (a1)+(a2) stack, not on this branch alone.

## v0.47.17 - 2026-11-12 (tentative; the PM allocates)

### Changed

- `fuel-dispatch/kernel-contracts/fkc-verified-ledger.json`: seeded CUDA ledger (GAP-383): +121 records (116 `bit_stable`, 5 `max_ulp`) for `Cast`, `MaskedFill`, the six comparisons, `Gather`, `LayerNormLastDim`, `ReduceSumTo`, `ReduceMaxTo`, `CumSum`, `Pad`; 20 existing records re-earned (all `pass`), none dropped. 1863 -> 1984 records; CUDA `bit_stable` passes 284 -> 400. Seeded through `scripts/gpu-run.ps1` in ONE combined `seed-cuda` run from a binary built 2026-11-12 01:44 (UTC-7) from `seed_cuda_ledger.rs` blob `91ab190d` (identical to `main@6e0b982e`), base ledger identical to main's.
- `docs/gaps.md`: GAP-383 marked PARTIAL with the new counts (CUDA host-preferred pairs 258 -> 163; Vulkan unchanged); new row GAP-384 (`seed-cuda` merges onto the embedded ledger, so a second run drops the first run's records).
- `ROADMAP.md` row 149: the PM's order (decomposed recipe as the production path first; Baracuda binding as a measured follow-on; dispatch rule).

### Measured

- Decomposed `PAGED_ATTN` recipe, plan dump, tiny / mid: Cpu-placed nodes 5 -> 1 and 17 -> 1 (the fused arm stays 7 / 25); ms/token median tiny 16.8, mid 50.7 against fused 10.8 / 104.8 (n=1 each, not a quiet box).

### Not verified

- Which of the remaining 163 CUDA host-preferred pairs occur in a real decode graph; the seeded records re-earn on another GPU.

## v0.47.0 - 2026-11-08 (provisional; tentative number, the PM allocates; Breaking, on main 0.46.2)

### Breaking

- **FireLine wave 1: `fuel-kernel-seam`, `fuel-kernel-seam-types` and `fuel-kernel-seam-announce` are removed from the workspace; Fuel depends on the published `fireline-synth` and `fireline-grammar` (`~0.1`).** *Who is affected:* anyone importing `fuel_kernel_seam` (now `fireline_synth`), `fuel_kernel_seam_types` (now `fireline_grammar`) or `fuel_kernel_seam_announce` (now `fireline_announce`, 0.1.0 on crates.io; Fuel itself does not depend on it because nothing in Fuel imported it). The public items of `-types`/`-grammar` and `fuel-kernel-seam`/`fireline-synth` are item-for-item identical (measured by comparing every `pub` item of the 0.1.0 crates with the removed ones); the announce crate renamed `SEAM_CAP_FDX_*` to `SEAM_CAP_DLPACK_EXT_*` and `SeamHello::fuel` to `profile_v1`. The workspace `[patch.crates-io]` for the seam crates is gone. `fuel-graph`, `fuel-dispatch` (feature `jit`), `fuel-kiss-ref-backend` and `fuel-cuda-dispatch` (feature `jit`) name the new crates.
- `fuel-dispatch/tests/kiss_clause_ledger.rs`: a `test:` path may now name a dependency package (`fireline-grammar/src/...`), resolved through `cargo metadata`, and a path naming neither a repo directory nor a package is an error. Eight rows whose only citations lived in the moved crates are deleted (one announce 7.3 row, one grammar 6.8 row and six ops 6.19 rows; ids not repeated here because `every_cited_clause_has_a_ledger_row` scans this file), as `no_orphan_ledger_rows` requires; their obligations are discharged by FireLine's own suites. The announce 7.3 role-negotiation row (the `-0003` one) becomes a `Record` (Fuel has no dependency on the handshake crate). Three stale entries leave `BARE_CITED_LEDGER_CLAUSES`.
- `fuel-ir/tests/exhaustive_by_design_marker.rs`: `PatternNode` leaves `EXPECTED_MARKED` (its guard now lives in `fireline-grammar/tests/exhaustive_by_design.rs`); `crate_dependency_tiers.txt` drops the three crates.

### Changed

- The repository moved to `ThinkersJournal/fuel` (2026-11-10): `repository` in `Cargo.toml` (workspace, `fuel-metal-kernels`) and the live links in the crate READMEs and one doc comment now name it (the old URL redirects). Historic text (`docs/`, `ROADMAP.md`, older changelog entries, CI-run links) is left as written.

### Not verified

- `cargo clippy -D warnings` on `fuel-graph`, `fuel-kiss-ref-backend`, `fuel-dispatch --features jit --all-targets` and the ledger gate pass locally; `cargo tree -d` shows a single `unpopped-vocab`. Not built: `fuel-cuda-dispatch` and its `jit-synth` feature (needs a CUDA forge slot, and `baracuda-cuda-seam` must first release a version on `fireline-*`; the published alpha.95 still requires `fuel-kernel-seam ^0.43`).

## v0.46.2 - 2026-11-08 (provisional; tentative number, the PM allocates)

### Fixed

- **`fuel-tensor`: the first realize in a process on a CUDA device no longer fails with `NoBackendForOp` for an op whose binding exists.** `pipelined_bridge::build_optimized_graph` took its `SystemTopology::current()` snapshot BEFORE `cpu_accel::ensure_installed()` installed the kernels that live above `fuel-dispatch` (CUDA since row 137 step 6.2, Vulkan since 6.1). The topology is built from the binding table, so `backends_for(Cuda { gpu_id: 0 })` was empty for that first realize and the planner reported `no backend supports write_slice on [F32, F32]; available backends: [Cpu, Cuda]`. The install now runs first. Reported by lightbulb on fuel 0.43.2 (`decode_step_bench` prefill; the served driver ended after step 0 with no tokens). Two suspected causes were measured and refuted: two `CudaDevice` instances on one ordinal, and a CPU-resident persistent buffer under a CUDA realize both pass.

### Changed

- `fuel-tensor/tests/vulkan_install_before_snapshot.rs`: the source-order guard (now `the_bridge_installs_before_it_takes_the_optimize_snapshots`) requires `ensure_installed()` before BOTH the `SystemTopology` snapshot and the binding-table snapshot in `build_optimized_graph`, instead of within three lines of the latter.

### Added

- `fuel-tensor/tests/cuda_two_device_instances_live.rs` (live CUDA, `--features cuda`, no `#[ignore]`: it fails loudly without a device): three tests following `KvCache::write_bytes`; whichever runs first in the process is the born-red reproduction.

- `docs/gaps.md` GAP-379: the `NoBackendForOp` diagnostic does not name the decision device or its (empty) placements, so a stale topology looks like a missing binding.

### Not verified

- On the RTX 4070 under `gpu-run`: at the base the first test in the process fails with the error above (`placements=[]` for `Cuda { gpu_id: 0 }` at the planner's empty-enumeration site); with the fix all three pass (3.49 s). Vulkan has the same ordering in principle and was not run. lightbulb's end-to-end decode was not run by me.

## v0.46.1 - 2026-11-08 (provisional; tentative number, the PM allocates)

### Fixed

- **`fuel-vulkan-backend/tests/recycler_reclaim_live.rs` (GAP-378): the recycler-reclaim live test now asserts that the pool plateaus, not that it stays under 2 x the working set.** The test was red on the RTX 4070 on unmodified `main`: 76546048 B pooled after 21 realizes against a bound of 20971520 B. That figure is exactly what the per-bucket caps from #434 allow (4 x 4 MiB + 5 x 3 MiB + 8 x 2 MiB + 16 x 1 MiB = 63 MiB, plus the 10 MiB just dropped), so the pool was bounded, not leaking; the old bound predated #434 and #436. The test now runs a second loop of 20 realizes and requires growth below one working set. No library code changed.

### Not verified

- Run on the 4070 under `gpu-run`: fixed test passes (76546048 B after both 21 and 41 realizes); with the per-bucket cap removed it fails (220200960 B after 21, 429916160 after 41). Whether the real decode path reuses freed buffers was not measured; GAP-378 stays open for that.

## v0.46.0 - 2026-11-08 (provisional; tentative number, the PM allocates; Breaking, on main 0.45.0)

### Breaking

- **`fuel-kernels-source`: the 150 Slang sources (`kernels/*.slang`, `*.slangh`) and the two slangc-only post-processors (`kernels/hoist_extinst_imports.py`, `kernels/no_contraction.py`) are removed; `kernels/compile.sh` now handles `.glsl` / `.wgsl` only.** *Who is affected:* anyone who takes the `.slang` / `.slangh` files or those two scripts from the `fuel-kernels-source` crate, or runs `compile.sh` on a Slang file. *Use instead:* the published `fishstringer-kernels-source` crate, which carries the same kernels (the committed `fuel-vulkan-kernels/spv` was regenerated from its 0.0.13 in 0.44.5; `fuel-vulkan-kernels/spv/SOURCE.txt` records the pin; take `~0.0.14`, published 2026-11-08; it also ships `kernels/spv_equiv.py`, a structural SPIR-V equivalence check). The 27 `.glsl` sources and `compile.sh` stay until ROADMAP row 143. No `.spv` byte changes in this release.

### Changed

- **ROADMAP row 137:** records that 6.3b step A3 (move the CUDA probe pieces to `fuel-cuda-dispatch`) is deferred and depends on GAP-236 (the verify API those modules use is private), per the PM ruling 2026-11-08.

### Not verified

- `cargo build -p fuel-vulkan-kernels` is unaffected because nothing in a Rust build read the `.slang` files. Not run: `compile.sh` itself (needs the Vulkan SDK and naga-cli; only `bash -n` syntax-checked), lavapipe (CI), macOS.

## v0.45.0 - 2026-11-08 (provisional; tentative number, the PM allocates; Breaking, on main 0.44.6)

### Breaking

- **`fuel-dispatch` (feature `cuda` + `jit`): the JIT ingestion entry points take a `ProbeDevice`, not a `CudaDevice`** (row 137 step 6.3b, step A2 of `docs/design-notes/2026-11-07-row137-step63b-probe-seam.md`). `jit_ingest::verify_candidate`, `ingest_one` and `IngestionService::start` now take `&dyn ProbeDevice` / `Arc<dyn ProbeDevice>`; wrap a device with `probe_device::CudaProbeDevice::new(dev)`. `ProbeDevice` gains `invoke_candidate`, which runs the candidate kernel; `CudaProbeDevice` carries the `CudaInvoker` call that was inline. A device failure while invoking now reaches the ledger as `Invoke("<message>")` where it used to be `Invoke(..)` or `Backend(..)` by cause.

### Added

- Two device-free tests of the new `ProbeInvoker` adapter with a stub device (inputs and declared output reach the device; a device error becomes `VerifyError::Invoke`; a mutation of that mapping turns the second red). `fkc::verify` re-exports `KernelInvoker`/`VerifyError` under `jit` + `test` as well as `cuda`.

### Not verified

- The `cuda` arm (the 11 live tests in `jit_ingest.rs`, `CudaProbeDevice::invoke_candidate`) was not run on hardware; its compile status is stated in the PR.

## v0.44.6 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Fixed

- **`scripts/gpu-run.ps1`: the machine-wide `Global\gpu-run` mutex is now created with an explicit ACL (Authenticated Users: Synchronize | Modify).** With the default ACL only the creating account could open it, so a GPU run started by another account (a CI runner service, a lane session) failed with `Access to the path 'Global\gpu-run' is denied`. Windows PowerShell uses the `MutexSecurity` constructor; PowerShell 7 uses `System.Threading.MutexAcl.Create`. A mutex already created by an older script with the default ACL keeps that ACL until its last holder exits.

### Not verified

- Measured while a `gpu-run` held the mutex, from a second process, in both `pwsh` 7 and Windows PowerShell 5.1: the DACL is one ACE, `S-1-5-11 Modify, Synchronize Allow`. Not run: a cross-account acquire (needs a second account), so the denial itself is not reproduced here, only the ACL that prevents it.

## v0.44.5 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Changed

- **`fuel-vulkan-kernels`: the 153 crate-sourced SPIR-V files are regenerated from `fishstringer-kernels-source` 0.0.13 (slangc 2026.8).** 34 are byte-equal to the previous files; 119 differ (111 debug-info only, 8 instruction-order differences in `arg_reduce_last_dim` x4, `dequant_q4_km`, `flash_attention`, `matmul`, `silu_backward`). The 27 glsl-derived files are untouched. `fuel-vulkan-kernels/spv/SOURCE.txt` records the crate version, tag commit, toolchain and tree hash. The Slang sources stay in this repo until the follow-up PR deletes them.

### Not verified

- Run on the RTX 4070 under `gpu-run` at the staged tree: `fuel-vulkan-dispatch --test vulkan_dispatch_live --ignored` 197/197 pass; `fuel-vulkan-backend --lib` 34 pass, 8 ignored. `recycler_reclaim_live` fails identically on unmodified main e1288c00 (pool 76546048 B after 21 realizes, bound 20971520), so it is not caused by this change.
- Not run: lavapipe (CI), macOS, other GPUs.

## v0.44.4 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Added

- **`fuel_dispatch::probe_device` (`jit` feature): `ProbeDevice` and `ProbeTensor`** (row 137 step 6.3b, step A1 of `docs/design-notes/2026-11-07-row137-step63b-probe-seam.md`; PM ruling: a minimal public tensor type, `fkc::verify` stays private). The two reference builders in `jit_ingest_probe` (`reference_output`, `reference_from_registered_recipe`) no longer name CUDA: they build the graph, stamp the device's backend and call `ProbeDevice::realize`. `CudaProbeDevice` (feature `cuda`) carries the code that was inline; it moves to `fuel-cuda-dispatch` in step A3. Behaviour-preserving. Three device-free tests with a stub device (one is the retained sabotage sibling: a hard-coded `Cuda` stamp turns it red).

### Not verified

- The `cuda` arm (`CudaProbeDevice`, the two call sites in `jit_ingest.rs`, the two ignored live tests) was NOT compiled: no CI job builds it and no CUDA forge was run for this change. Checked: `cargo fmt`, `clippy -D warnings --tests` and `check` on `-p fuel-dispatch` with `jit` and with default features, and the 10 `jit_ingest_probe` tests.

## v0.44.3 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Changed

- **Dependencies:** `mlmf-core`, `mlmf-gguf`, `mlmf-source-file`, `mlmf-awq`, `mlmf-safetensors` 0.5.11 -> 0.7.26 in `fuel-loaders` (they must move together; `mlmf-ggml` follows transitively). Supersedes Dependabot #536 and #537, which each bumped only two of the five. No source change was needed: `cargo check --locked --all-targets -p fuel-loaders` is clean and `cargo test -p fuel-loaders` passes (39+2+7+7+3 tests, 0 failed). Not run: tests of crates that depend on `fuel-loaders`.

## v0.44.2 - 2026-11-07 (provisional; tentative number, the PM allocates; docs only)

### Changed

- **`ROADMAP.md` row 49 corrected:** it said the oneMKL and AOCL registrars have 0 callers. That was true at `origin/main@991b93702` and is false at `d010189e`: `fuel-tensor/src/cpu_accel.rs` calls both behind the `onemkl`/`aocl` features and `fuel-ir/tests/registrar_callers.rs` guards the callers (found by the FireLine lane). The claim is replaced, not annotated.
- **`ROADMAP.md` row 143 added:** remove Fuel's 27 `.glsl` kernel sources once Fuel builds against `vulkane-kernels-source` (GLSL belongs to Vulkane).
- Docs only: one item added to an internal review record.

## v0.44.1 - 2026-11-07 (provisional; tentative number, the PM allocates; docs only)

### Added

- **`docs/design-notes/2026-11-07-row137-step63b-probe-seam.md`:** design note, no code, for ROADMAP row 137 step 6.3b: a neutral `ProbeDevice` trait so the JIT ingestion pipeline stops naming CUDA, in two PRs (signature change, then the move to `fuel-cuda-dispatch`). Findings: `HostTensor`/`KernelInvoker` are private (GAP-236), so the trait carries its own `ProbeTensor`; nothing in CI compiles the CUDA arm.

## v0.44.0 - 2026-11-05 (provisional; the PM allocates; Breaking, on main 0.43.3)

### Breaking

- **ROADMAP row 137 step 6.3a: the live CUDA JIT loader moved from `fuel-dispatch` to `fuel-cuda-dispatch`** (PM ruling A, 2026-11-05; the plan note called all of 6.3 CUDA-gated, and at `5016a361` only part of it is). `fuel_dispatch::jit_cuda_load` is gone; it is `fuel_cuda_dispatch::jit_cuda_load`, behind the new `fuel-cuda-dispatch` feature `jit` (implies `cuda` and `fuel-dispatch/jit`). Its on-device test `jit_synth_kernel_live` moved with it, and so did the real-synthesizer feature: `fuel-dispatch` no longer has `jit-synth` or the dependencies `baracuda-cuda-seam` and `baracuda-nvrtc` (no code in it used them once the test left); `fuel-cuda-dispatch` has `jit-synth` instead. The backend-neutral `jit` modules (`jit_adopt`, `jit_carrier`, `jit_ingest`) stay in `fuel-dispatch`, and so does the test-only `cuda_test_kernels` (18 uses stay). `jit_ingest_probe` does NOT move: production code in `jit_ingest.rs` calls it, so moving it is a dependency cycle (6.3b, design note first).
- **Verified, with what each number covers:** `cargo check -p fuel-dispatch --features jit --all-targets` (the CI leg without CUDA) and the default `fuel-cuda-dispatch` check are clean. On the RTX 4070: a `cuda-build` slot build of `-p fuel-cuda-dispatch --features cuda,jit,dev-tools` reused the warm cache (2 min 25 s, no forge); `jit_synth_kernel_live` 4 passed, 0 failed under `gpu-run` (one thread); the whole non-ignored `fuel-cuda-dispatch` suite under `gpu-run` 54 passed, 0 failed, 168 ignored (the `#[ignore]`d live tests, not re-run here apart from those 4), and it includes `the_cuda_binding_table_matches_the_golden_census` against the unchanged golden file. `fuel-ir` `gap_hedges` 11/11 with the two allowlist entries re-keyed, and the GPU-lock ratchet 2/2.
- **Not verified:** name parity was checked by file identity (the moved test file differs from the old one in 5 import and doc lines, and still holds 6 `#[test]`s) plus the resolved list of the after state; the base tree was not built (a second cold CUDA forge for six names). The two `jit-synth` tests (`BaracudaSynthesizer`) were not run on the GPU; whether they now compile with the step-3 seam lockstep merged (one copy of the seam crates in the lock) is stated in the PR thread, not here.

## v0.43.3 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Added

- **Docs only:** `docs/design-notes/2026-11-07-fireline-fuel-baracuda-seam-plan.md`, the Fuel half (plus baracuda's half, read from its tree) of the FireLine seam plan for the Fuel <-> baracuda kernel-synthesizer interface: what moves into FireLine's one-crate-per-interface crates, what stays, the first-release changes on each side, five conformance checks, and open questions. Measured at `origin/main@28e0aef6`. Supersedes option B of `2026-10-24-seam-crate-versioning.md`. No code changes.

## v0.43.2 - 2026-11-07 (provisional; tentative number, the PM allocates)

### Changed

- **Publish metadata.** `rust-version = "1.88"` on every published crate (via `[workspace.package]`): measured, `cargo +1.88 check` of the CPU/Vulkan workspace set passes and `+1.85` is refused because `zip` 9.1.3 requires rustc 1.88 (the edition-2024 floor is 1.85). A README next to every manifest that lacked one, `keywords`/`categories` for `fuel`, `fuel-kiss-ref-backend` and `fuel-model-core`, and `publish = false` on `fuel-examples` and `fuel-lazy-examples` (examples do not ship). The `Packaged crates` CI step now excludes the two examples crates like the fixtures (they are `publish = false`; the `spdx_header_ratchet` notice test forbids notice copies there, so packaging them could only fail). With `fuel-kernels-source` excluded at publish time (`--exclude`, it leaves with the Slang move) `releaseant plan` prints no warnings.

## v0.43.1 - 2026-11-06 (provisional; the PM allocated 0.43.1, seam lockstep step 3)

### Changed

- **Workspace on the unpopped 0.43 line.** `unpopped-vocab` 0.40.0 -> 0.43.2 and every `baracuda-*` pin (19 in the workspace manifest, `baracuda-cuda-seam` exact) 0.1.0-alpha.80 -> 0.1.0-alpha.94, the first family whose `baracuda-cuda-seam` requires `fuel-kernel-seam{,-types}` ^0.43 and `unpopped-vocab` ^0.43.2 (the published seam crates are 0.43.0; this workspace's `[patch.crates-io]` path crates are 0.43.1, which satisfy ^0.43). All 47 crates stamp 0.43.1. The lock moves the baracuda family, `baracuda-cuda-emit` 0.43.1, `unpopped` and `unpopped-vocab` 0.43.2; `cargo tree --workspace --all-features -d` shows ONE `unpopped-vocab`.
- Tag `v0.43.1` is the PM's.

## v0.41.9 - 2026-11-06 (provisional; the PM allocated 0.41.9)

### Fixed

- **`fuel-model-llama`'s `vulkan` lib tests compile again.** The vulkan-gated tests in `src/lib.rs` name `fuel_vulkan_backend::` (3 sites) but the crate did not declare it, so `cargo check --all-targets -p fuel-model-llama --features vulkan` failed with 3 `E0432` (first: `lib.rs:9915`). It stayed hidden because no CI job builds that feature. The same three tests also use `fuel_test_support::` (4 more `E0433`). Fix: `vulkan` now enables the optional `fuel-vulkan-backend` dependency and `fuel-test-support` is a dev-dependency (same as the `cuda` fix in 0.41.8, so whichever lands second drops its duplicate line). CI: the existing `Check vulkan-gated compilation (GAP-233)` step in `rust-ci.yml` now also names `-p fuel-model-llama --features fuel-model-llama/vulkan --all-targets`, so this cannot hide again. No public item changes (patch).

## v0.41.8 - 2026-11-06 (provisional; the PM allocated 0.41.8)

### Fixed

- **`fuel-model-llama`'s `cuda` lib tests compile again.** The cuda-gated tests in `src/lib.rs` name `fuel_cuda_backend::` and `fuel_test_support::` directly, but the crate declared neither (it had no `[dev-dependencies]`), so `cargo check --all-targets --features fuel-model-llama/cuda` failed with 41 `E0433` errors (first: `lib.rs` `fuel_test_support` unresolved). That is the compile error behind the self-hosted `cuda-metal-compile-check` step 5 failure. Fix: `cuda` now enables the optional `fuel-cuda-backend` dependency and `fuel-test-support` is a dev-dependency (the pattern `fuel-tensor` uses). No public item changes (patch). Verified by the same `cargo check -j 4 --locked --all-targets` shape CI runs, through a `cuda-build.ps1` slot.

## v0.41.7 - 2026-11-06 (provisional; tentative number, the PM allocates)

### Fixed

- **`LlamaModel::forward_paged_step_persistent_inv_freq` no longer advances the KV pool twice for one token when the held plan goes stale.** The rebind arm advances the session by one slot before it realizes; if the realize then failed with `TopologyChanged` (any `register_runtime_kernel` or `extend_global_bindings` bumps the process-wide generation), the old fallback re-ran the whole step through `forward_paged_step_inv_freq`, which advanced again, so one token occupied two KV slots and every later position was shifted by one. The pool is now advanced once per call and every arm (build, rebind, and the rebuild after `TopologyChanged`) consumes that one advance; the stale plan is dropped and rebuilt for the SAME token. No public item changes (private helpers lost a `session` parameter).
- **Test:** `paged_topology_change` (its own test binary, because `bump_topology_generation()` is process-wide). Red first on the unfixed code: `filled_tokens` was 5 after four tokens, expected 4; green after, with the logits of the post-bump token within 1e-5 of the re-planning step. `paged_decode_parity` (9 tests) still passes; `clippy -D warnings` on `fuel-model-llama --tests` is clean.
- **Not covered:** `QuantizedLlama`/other models with their own persistent entries (`lazy_deepseek2`, `fuel-model-phi`) have a similar `TopologyChanged` arm; they were not read for the same defect here.

## v0.41.6 - 2026-11-05 (provisional; the PM allocated 0.41.6)

### Fixed

- **Qwen3 paged decode now plans once (GAP-359 closed for its plan-once half).** `Qwen3Model::forward_paged_step_persistent` (and so `QuantizedQwen3Model`, which delegates to it) ignored `PagedDecodePlan::PlanOnce` and re-built and re-optimized the whole decode graph for every token, in prefill and in decode alike; the paged scheduler feeds a prompt one token at a time, so a 61-token prompt paid the optimizer 61 times. It now builds the single-token graph once, holds it in a `PagedDecodeSession` and rebinds only the token id, RoPE row, capacity-padded block table, context length and KV-write offset. The pool is advanced exactly once per token (validate, reserve, run), a held plan is dropped on a different cap, geometry, dtype, weights or pool, and a `TopologyChanged` rebuilds the plan for the same token. Found by lightbulb (Qwen3-0.6B Q8_0, paged scheduler 15 to 35x slower per step than the contiguous path).
- **Measured, CPU, lightbulb's `bench_served_driver_steps`** (Qwen3-0.6B Q8_0, 61-token prompt, `KvBudget` 16 x 64, `max_batch` 1, F32 KV, one run per arm, same box): step 0 (prefill + first tokens) 151.1 s -> 15.64 s (9.7x); decode mean over 4 steps 2.572 s -> 0.268 s (9.6x); about 89.7% less, the ~90% re-plan share predicted from lightbulb's own earlier measurement. Box load: 73% -> 18% before, 76% -> 64% after (the AFTER run had more contention, not less). There is no variance estimate.
- **Tests:** `persistent_paged_entry_equals_the_single_step` now asserts a held session, one optimizer run on the first token only, logits within 1e-6 of the re-planning step on every token across a block boundary, and a stable graph size (it failed first with "token 0: PlanOnce must hold a session"); `replan_flag_optimizes_every_token_and_holds_no_session` is the control that shows the optimizer counter sees a re-plan; four tests cover a different pool, a changed block cap, different weights and validate-first (a rejected cap or token leaves the session unadvanced), each with a separation assertion so it can fail. With the validity check disabled, 4 tests fail as designed. The whole Qwen3 module: 24 passed, 0 failed.
- **NOT covered:** a `TopologyChanged` rebuild (hard to trigger from a unit test), a bf16 or f16 pool, and the CUDA arm: `Op::PagedAttn` has no CUDA kernel (ROADMAP row 106), so CUDA is expected to stay slower than CPU, which is NOT measured here; it is reported on the PR as a follow-up. The sliding-window decline is unchanged and is now GAP-377.

## v0.41.5 - 2026-11-06 (provisional; the PM allocated 0.41.5, CI-only patch)

### Changed

- **CI: the `cuda-metal-compile-check` self-hosted job now prints the compiler errors into the job log when the CUDA compile fails.** Step 5 (`cargo check` with cuda; cuda+jit; llama cuda) wrote its rendered JSON diagnostics only to a file on the runner, so a red run said `failure` and nothing else (job 127463908032: the first error line was unreadable without elevation, and a later run overwrote the file). On a non-zero exit the step now parses that output and prints up to 20 rendered errors, ending with `---- end of compiler errors (N shown) ----`. No source change; version stamp only.

## v0.41.4 - 2026-11-05 (provisional; the PM allocated 0.41.4, docs-only patch)

### Documented

- **GAP-376 recorded (`docs/gaps.md`, Tier A, OPEN, owner Fuel 1; raised from P after review, because the VRAM-pressure guard cannot fire for these candidates): a kernel's declared `bytes_moved` never reaches its `CostEstimate`.** Measured at `c879efd05`: 113 `.fkc.md` contracts declare a `bytes_moved:` expression, `compile_cost` parses it into `_bytes_moved` and holds only the `flops` AST, and `cost_estimate` / `fused_cost_estimate` return `bytes_moved = 0`, which `ranker/cost.rs` then uses instead of the hand-written estimator for any entry whose declared expression evaluates (a failed evaluation falls back to the estimator, which sets it) (so its `memory_ns`, the cost vector's memory tiers and the VRAM-pressure selector see 0). A second, smaller defect: with `flops` unknown, a bytes formula is evaluated into the `flops` field. Registry row only, no code change; how many entries and rankings are affected is stated in the row as NOT measured.

## v0.41.3 - 2026-11-05 (provisional; the PM allocated 0.41.3, CI-only patch)

### Changed

- **CI: the two self-hosted workflows, `cuda-metal-compile-check` and `checkpoint-tests`, now ask for `runs-on: [self-hosted, Windows, X64, gpu, fuel]`** (was `[self-hosted, Windows, X64]`), to match the labels of the new self-hosted runner `TUF-LAPTOP-fuel-gpu` (PM notice, 2026-11-05), so a different self-hosted Windows runner cannot pick them up. Workflow-only, no Rust change. Verified locally: both files parse as YAML and `runs-on` reads back as the five labels. NOT verified: a run on the labelled runner (that shows on the next run of each job).

## v0.41.2 - 2026-11-05 (provisional; the PM allocates)

### Fixed

- **GAP-375 closed: `baracuda_masked_fill_f32_replaces_masked_positions` looked up the pre-Bool key.** The live CUDA test in `fuel-cuda-dispatch/tests/baracuda_indexing_live.rs` asked for `(MaskedFill, [F32, U8, F32], Cuda)`; the registered key has been `[F32, Bool, F32]` since the Bool dtype migration, so the lookup was empty and the test panicked. The key is now `Bool` and the mask storage is built as `DType::Bool`. Test-only, no library change. Verified on the RTX 4070 under `gpu-run`: `baracuda_indexing_live` 3 passed, 0 failed (that one file). The file is still `#[ignore]`d and in no runner job, because no self-hosted runner exists yet.

## v0.41.1 - 2026-11-05 (provisional; the PM allocates)

### Fixed

- **Re-vendored KISS `dtype_manifest.json` and `op_manifest.json` at `e786097`** (KISS#772 / #218), byte-for-byte; only the `generated_from` member changed (it now names the emitting tool). No entry, count or schema moved, and no code reads `generated_from`. `fuel-dispatch/fixtures/kiss-corpus/PROVENANCE.md` and `docs/provenance/FILES.tsv` updated.

## v0.41.0 - 2026-11-04 (provisional; the PM allocates)

### Breaking

- **New crate `fuel-cuda-dispatch`** (ROADMAP row 137 step 6.2, design A of `docs/design-notes/2026-11-03-row137-step6-plan.md`, the CUDA twin of 6.1): the baracuda CUDA kernel bindings moved out of `fuel-dispatch` to a crate ABOVE it, next to `fuel-vulkan-dispatch`. Moved: `baracuda_dispatch.rs` (7,258 lines at the base), the FKC link registry (`fkc/cuda_link.rs`, now `link.rs`; `CudaLinkRegistry` and the `CUDA_*_ENTRY_POINTS` / `CUDA_COST_FNS` tables), 35 CUDA kernel contracts (`kernel-contracts/cuda/`, `rope-apply.fkc.md` stays because only `fuel-dispatch`'s verify harness embeds it), and 29 test files. Only path rewrites (`crate::fkc::` -> `fuel_dispatch::fkc::` and so on), doc-link edits and rustfmt; the whole body is behind the new crate's `cuda` feature, so a default workspace build compiles an empty crate and never runs the baracuda forge.
- **`fuel-dispatch` no longer registers CUDA kernels.** `register_optional_backends` lost its CUDA block, so **something has to call `fuel_cuda_dispatch::install_global()`** before the global binding table is read for a plan (`fuel-tensor` does it in `cpu_accel::ensure_installed`, the same place as the Vulkan install, under its `cuda` feature). A caller that builds its own table calls `fuel_cuda_dispatch::register_cuda_kernels` (the PTX-path registrations, the baracuda wrappers and the CUDA cost fill, in the order the init boundary used).
- **Breaking, smaller:** `fuel_dispatch::baracuda_dispatch` and the `CUDA_*` items of `fuel_dispatch::fkc` are gone (now in `fuel-cuda-dispatch`); `fuel_dispatch::dev_tools::{seed_cuda_ledger, seed_cuda_accuracy, check_cuda_accuracy}` take the registrar as a parameter and the three `seed-cuda*` subcommands of `fuel-dev-tools` moved to the new `fuel-cuda-dev-tools` binary; `fuel_dispatch::dispatch::{cuda_input, cuda_output, qmatmul_cpu_by_type}` are now `pub` (the moved code calls them); `fuel_dispatch::dev_tools::{cuda_accuracy_claim_rows, cuda_qmatmul_f32_claim}` are new (hidden, semver-exempt).
- **Verified, not argued:** the CUDA binding table is byte-identical before and after (476 entries, SHA-256 `c7e89e49d313dee50157e8499c866c4367dca75de52dbc7ec1b4cadaa318f37e` of the sorted `op dtypes backend source generic revision-hash` dump taken at the base `2247bfb23` built with `--features cuda`; kept as `fuel-cuda-dispatch/tests/golden/cuda_binding_census.txt` with a test and a retained sabotage sibling). Test-name parity against the base, both listed with `--features cuda,dev-tools`: 1,100 before, 1,103 after, 0 lost, 3 new (the census tests); 6 tests moved under the same names (`global_bindings_auto_registers_cuda_paths`, `fused_kernel_available_bridges_static_flash_attn_from_binding_table_on_cuda`, `cuda_backend_discovered_when_feature_enabled` to `tests/cuda_global_install.rs`; `claim_constants_match_the_contracts`, `the_qmatmul_claim_matches_the_contract_and_reaches_the_entry`, `the_ledger_backs_the_f32_claims_and_leaves_the_other_dtypes_audited` to `tests/cuda_claims_match_contracts.rs`). With the CUDA features on: `fuel-dispatch` lib 842 passed / 14 ignored, `fuel-tensor` lib 399 passed. Live on the RTX 4070 under `gpu-run` (`--ignored`, one thread): 27 test binaries, 164 passed, 1 failed; the one failure (`baracuda_masked_fill_f32_replaces_masked_positions`) fails identically at the base and is GAP-375 (a stale `U8` lookup key since the Bool migration), not fixed here.

## v0.40.0 - 2026-11-04 (provisional; the PM allocates; was 0.39.0 before #613 took 0.39.2)

### Breaking

- **New crate `fuel-vulkan-dispatch`** (ROADMAP row 137 step 6.1, design A of `docs/design-notes/2026-11-03-row137-step6-plan.md`): the Vulkan kernel bindings moved out of `fuel-dispatch` to a crate ABOVE it, the way `fuel-aocl-cpu-backend` and `fuel-mkl-cpu-backend` sit. Moved unchanged: `vulkan_dispatch.rs` (8,503 lines), the FKC link registry (`VulkanLinkRegistry`, `VULKAN_CAST_ENTRY_POINTS`, `VULKAN_ELEMENTWISE_ENTRY_POINTS`), the 22 `kernel-contracts/vulkan/*.fkc.md` files (so the `include_str!` paths stay valid and the crate packages), 3 live test files and 2 examples. **`fuel-dispatch` no longer registers Vulkan kernels and no longer has `vulkan_dispatch`, `fkc::VulkanLinkRegistry` or the two link constants.** A program that used them must depend on `fuel-vulkan-dispatch` and call `fuel_vulkan_dispatch::install_global()` once before the global binding table is read (`fuel-tensor` does it in `cpu_accel::ensure_installed`, right before the bridge's snapshot); one that builds its own `KernelBindingTable` calls `fuel_vulkan_dispatch::register_vulkan_kernels(&mut table)`.
- **Breaking, smaller:** `fuel_dispatch::dev_tools::{seed_vulkan_ledger, seed_vulkan_matmul_accuracy, check_vulkan_accuracy}` now take the registrar as a parameter (the three `seed-vulkan*` subcommands of `fuel-dev-tools` moved to the new `fuel-vulkan-dev-tools` binary); `fuel_dispatch::dispatch::register_derived_caps_for(backend, table)` is new and public (the per-backend step the init boundary used to run for Vulkan); `fuel_dispatch::dev_tools::vulkan_verify_only_on` is new (hidden, `dev-tools`); `fuel_vulkan_backend::contiguize_vulkan` is new (moved from `vulkan_dispatch`: it uses only backend APIs and the executor calls it).
- **Verified, not argued:** the binding table is byte-identical before and after (275 Vulkan entries, same SHA-256 of the sorted `op dtypes backend source generic revision-hash` dump; kept as `fuel-vulkan-dispatch/tests/golden/vulkan_binding_census.txt` with a test); test-name parity against the base commit (0 tests lost, 5 new); `fuel-tensor/tests/vulkan_install_before_snapshot.rs` fails if the install is removed or runs after the snapshot (each sabotage applied and seen red); 203 live tests, 2 examples and the `fuel-tensor` Vulkan bridge test pass under `gpu-run` on an RTX 4070 + AMD iGPU box. **Not CUDA-touching, so no CUDA hand compile.** The new tests moved with the code carried `#![cfg(feature = "vulkan")]`; that gate was removed (this crate has no such feature) or they would have compiled to nothing.

## v0.39.3 - 2026-11-04 (provisional; the PM allocates; was 0.38.2, then 0.39.1, before #613 took 0.39.2)

### Fixed

- `fuel-ir`: new `fuel_ir::round::{f16_from_f64, bf16_from_f64}`, exact round-to-nearest-even, and **every f64 -> f16 / bf16 conversion in Fuel now uses them** (26 sites in fuel-ir, fuel-graph, fuel-nn, fuel-cpu-backend, fuel-dispatch, fuel-tensor, including the two `with_dtype!` macros, `Scalar::from_f64` and the F16/BF16 oracle in `fuel-dispatch/src/fkc/verify/exact_ref.rs`). Cause: `half` 2.7.1 (`half::f16::from_f64`, `half::bf16::from_f64`) mis-rounds values that sit very close to, but not on, a tie between two neighbours (it rounds them as if on the tie). Measured on x86_64 Windows against two independent exact oracles (`fuel-ir/tests/f64_to_half_rounding.rs`, ~3.2M probes per format, the oracles agree on every probe): f16 0.0056% of ordinary random f64 inputs mis-round (45 of 800,000; 378,428 of 3,187,216 dense near-tie probes), bf16 0.0060% (48 of 800,000; 195,774 of 3,232,016); failures lie within about 6.1e-5 (f16) / 1.2e-4 (bf16) of the spacing from a tie, never exactly on one. The value reported as 0.04518128032270489 does NOT mis-round on this box (half returns 0x29c9, correct); the defect is real but is a different set of inputs. Not Breaking: no signature changes; a conversion result changes by one ulp for those rare inputs, toward the correctly rounded value. Two tests assert the `half` defect is still present and go red when upstream fixes it. Re-seeding the CPU ledger (`fuel-dev-tools seed-cpu`) with the fixed F16/BF16 oracle moved 0 of 283 `max_ulp` records; that is a null on a thin sample (random probes at a ~0.006% hit rate), not proof, and the 38 `vulkan-slang` (and any CUDA) F16/BF16 records were not reseeded (GAP-373). Which `half` path ran: f16 on this host is expected to be the f16c hardware route (f64 -> f32 -> f16, double rounding), not measured per branch; bf16 and the f16 fallback truncate the low 32 mantissa bits; the fix does not depend on the path. The f32 -> f16/bf16 path (`from_f32`) was not swept.

## v0.39.2 - 2026-11-03 (provisional; the PM allocates)

### Fixed

- `fuel-dispatch` verification ledger (GAP-374): the record key now includes the op name (`kernel_ref`). Before, `(backend, dtypes, kernel_revision_hash, claim)` was the whole key, and `kernel_revision_hash` is 0 for `ArgMaxDim`/`ArgMinDim` and for `Tril`/`Triu`/`Copy`, so the later writer erased the earlier op's verdict and one op's pass could stand for another. `VerificationLedger::upsert` keys on the op name too; `merge` drops a same-key record whose op is not in the fresh batch (a stale label); `has_pass` answers true only when every record under the key passes; new `has_pass_for(kernel_ref, ...)` is the exact per-op question. The checked-in `fkc-verified-ledger.json` was re-seeded (`fuel-dev-tools seed-cpu`): 1847 -> 1863 records (the 6 colliding keys now hold one record per op), the 16 records carrying pre-#279 gelu names are relabelled, no verdict changed (same result on all 1847 old keys). Records were also reordered (upsert appends), so the file diff is large. New tests fail when two ops share a key (`the_embedded_ledger_has_one_verdict_per_op`) and when a sibling's verdict can stand in for another op's. Not Breaking: `has_pass` is stricter only where records disagree.

## v0.38.1 - 2026-11-03

### Added

- Docs: `docs/design-notes/2026-11-03-row137-step6-plan.md`, the read-and-plan note for ROADMAP row 137 step 6 (move backend-gated code out of `fuel-dispatch`). Measured at `origin/main` 043de464: the 266-cfg-line figure understated it; the backend-gated modules are 30,184 of 124,674 lines (24%), mostly two whole-file-gated modules (`vulkan_dispatch.rs` 8,503, `baracuda_dispatch.rs` 7,258) behind one cfg line each. The coupling cycle with `fkc` is thin (the backend modules are named from backend-gated modules except three lines). Recommends the aocl/mkl pattern (crates above `fuel-dispatch`, explicit registrars), a PR sequence Vulkan, CUDA bindings, JIT, leftovers, each with a binding-table census as its oracle and a hand CUDA compile where CUDA is touched, and lists the decisions needed first. No code change.

## v0.38.0 - 2026-11-03

### Breaking

- `fuel-backend-contract`: **removed `InplaceOp1`, `InplaceOp2`, `InplaceOp3`** (the `inplace_op` module and its re-exports) **and `Storage::inplace_op1`, `Storage::inplace_op2`, `Storage::inplace_op3`**. They were the trait objects behind the retired eager `Tensor::inplace_opN` API: no backend implemented them and nothing in the workspace, on crates.io (12 reverse dependencies, all Fuel members) or in the other projects on this machine (Lightbulb uses only `backend::BackendRuntime`) named them. Census, code only, from the repository root: `git grep -n -E "InplaceOp[123]|inplace_op[123]" -- '*.rs' ':!fuel-backend-contract'` finds only comments; the same command restricted to `fuel-backend-contract` at the previous commit finds the definitions (positive control). A caller that implemented or called them must stop; there is no replacement. **`BackendCapabilityProvider` is deliberately kept**: it has no implementation and no caller either, but the architecture document (`docs/architecture/05-backend-contract.md`, Tier 1) specifies it and the dlpack extension spec depends on it; amending the constitution is not part of this change. `DynBackendStorage` is also kept (it is reached from `fuel-graph`'s host-data boundary; see the S3 note).

## v0.37.19 - 2026-11-03

### Changed

- `fuel-backend-contract`: the crate documentation no longer says `DynBackendStorage` / `DynBackendDevice` are "at the heart of dispatch" and "the contract Fuel dispatches through" (the executor matches the closed `fuel_memory::BackendStorage` enum); a Status section says they are kept, not extended, and still live at `fuel-graph`'s host-data boundary (`NodeHandle::from_*` builds a `Box<dyn DynBackendStorage>` through `DynBackendDevice::storage_from_host_buffer_owned_dyn`). It records the evidence behind keeping them: code-only caller counts across the workspace, crates.io reverse dependencies (12, all Fuel members) and the one outside project on this machine (Lightbulb, `BackendRuntime` only). Documentation only; no item changes. ROADMAP row 137 step 5 and section 6d of the S3 design note carry the full evidence, including that `InplaceOp1/2/3` and `BackendCapabilityProvider` are unreached and could be deleted in a separate Breaking PR.

## v0.37.18 - 2026-11-03

### Added

- Docs: ROADMAP row 137 records step 4 (identity in place of index) as done with its PRs and versions, and states what was measured on this box and what was not (one CUDA device; no automated cross-build test; the iGPU's UUID stability unchecked). GAP-371 and row 142 now say the counter fix is merged and the row stays open until a runner executes the test. No code change.

## v0.37.17 - 2026-11-03

### Added

- `fuel-dispatch`: `DeviceRegistry::registered_vulkan_by_identity` and `registered_cuda_by_identity`, ROADMAP row 137 step 4b: look up a registered handle by the physical GPU's identity (UUID, else PCI address), whatever ordinal this process enumerated it at, and across APIs (a Vulkan identity finds the CUDA device). Nothing is stored: the lookup asks the registered handles for their identity. Exactly one match returns it; none, or more than one, returns `None` (never the first of several); a handle with no identity never matches. Pure `unique_by_identity` core with 3 unit tests (sabotage seen red). **CUDA-gated code is touched, so it was compiled and run by hand** (no runner exists, board item 366): `cargo clippy -p fuel-dispatch -p fuel-tensor --features fuel-dispatch/cuda,fuel-dispatch/vulkan,fuel-tensor/cuda,fuel-tensor/vulkan --all-targets` through a `cuda-build.ps1` slot, exit 0, compiler artifacts for both crates, 0 error-level diagnostics and none in the changed files; then under `gpu-run` on the RTX 4070 + AMD iGPU box: the unit tests, `residency_eviction_live` (CUDA lookup) and `vulkan_bridge_realize_live` (both adapters registered, each found by identity; the two-GPU path ran, it did not skip). Live checks sit inside existing ignored tests: no new `#[ignore]`. One CUDA device on this box, so the CUDA lookup cannot tell a right ordinal from 0; the pure tests cover ordering.

## v0.37.16 - 2026-11-03

### Added

- `fuel-hardware`: `inventory::location_of(inventory, backend, identity)`, row 137 step 4a: resolve a physical GPU's identity to its `DeviceLocation` for a backend in this process, through `fuel_ir::probe::resolve_identity_ordinal`. Works across APIs (a CUDA device's identity finds its Vulkan ordinal), returns the entry's own `device_index` (not its position), and declines on no match, on ambiguity and on a backend without GPU ordinals. Pure; unit-tested on synthetic inventories in both Vulkan orders. Nothing calls it yet. No CUDA-gated code touched.

## v0.37.15 - 2026-11-03

### Added

- `fuel-cuda-backend`: `probe::ordinal_of_identity` and `CudaDevice::new_by_identity`, the CUDA counterpart of row 137 step 4a. The identity may come from another API (a Vulkan device's UUID names the same GPU). Fails on no match and on more than one match. `fuel-tensor`: `cuda_backend::new_device_by_identity` (a typed `NotCompiledWithCudaSupport` error without the `cuda` feature). Pure unit tests on synthetic enumerations; the live check is added to `fuel-hardware`'s existing `live_inventory` test (no new `#[ignore]`). **CUDA code is touched, so this was compiled by hand before the PR** (no runner exists, board item 366): `cargo clippy -p fuel-cuda-backend -p fuel-hardware -p fuel-tensor --features fuel-hardware/cuda,fuel-hardware/vulkan,fuel-tensor/cuda --all-targets` through a `cuda-build.ps1` slot, compiler-artifact lines present for all three crates; the pre-existing CUDA-backend clippy warnings (448, none on the added lines) are not CI-gated. Run on this box (one RTX 4070 as the only CUDA device, so ordinals 0 == 0 and the live check cannot tell an always-0 answer from a right one; the unit tests cover ordering). No other CUDA behaviour changes.

## v0.37.13 - 2026-11-03

### Added

- `fuel-vulkan-backend`: `DeviceSelection::Identity(DeviceIdentity)`, row 137 step 4a for Vulkan. `VulkanBackend::with_selection` resolves the identity to this process's enumeration ordinal through `fuel_ir::probe::resolve_identity_ordinal` and fails on no match or more than one match; `gpu_id` stays the in-process handle. A new public variant: no other crate matches on `DeviceSelection` (`git grep`), so `-p fuel-vulkan-backend --all-targets` is the gate. Unit tests on synthetic enumerations; live check inside the existing ignored `tests/adapter_inventory_live.rs` (no new `#[ignore]`: the count is a ratchet): each adapter opens by its own identity at its own ordinal; the no-match error is covered by the unit test. The CUDA counterpart, an inventory `location_of(identity)` and `DeviceRegistry` by identity (4b) are not done. No CUDA code touched.

## v0.37.11 - 2026-11-03

### Added

- Docs: GAP-372, `scripts/provenance.py generate` crashes with a `KeyError` on any staged-but-uncommitted file (it enumerates the index and reads content from `HEAD`). No code change.

## v0.37.10 - 2026-11-03

### Added

- `fuel-loaders`: `quantized::arch::Architecture::Qwen35` (`general.architecture = qwen35`), detected by its declared name and its own `qwen35.*` key prefix; a header fixture from the 4B file derives the generic fields. Row 118. Adding a public enum variant: only `fuel-loaders` refers to `Architecture` (`git grep` over `*.rs` at `22d3faab`), so `-p fuel-loaders --all-targets` is the gate. The derived config has no head dimension, partial-rotary or DeltaNet fields yet; no loader wiring.

## v0.37.9 - 2026-11-03

### Added

- `fuel-ir`: `probe::resolve_identity_ordinal` and `IdentityResolveError`, the pure half of ROADMAP row 137 step 4a: resolve a `DeviceIdentity` to this process's enumeration ordinal, declining on no match and on more than one match. Unit-tested on synthetic enumerations in both orders. Nothing calls it yet; the `DeviceSelection::Identity` selectors and live oracles wait for the GPU-build hold.

## v0.37.8 - 2026-11-03

### Added

- `fuel-loaders`: `quantized::qwen35_names::map_qwen35_gguf_name`, the GGUF `qwen35` tensor-name -> Hugging Face name map for the text decoder (ROADMAP row 118 step two). Names come from the installed 4B file's header; value rules (norm `+1`, `ssm_a` vs `A_log`) are returned as `Unverified*` hypotheses pending the HF oracle run. Unit tests on a 426-name fixture reproducing the header note. No loader wiring, no `Architecture` variant yet.

## v0.37.7 - 2026-11-03

### Fixed

- `fuel-dispatch`: `defer_evicted_vulkan_buffer` now counts a deferred eviction retained on a non-empty OPEN Vulkan batch, not only one retained on in-flight batches. The buffer was already retained correctly (no host block); only the `deferred_eviction_retains` counter missed it, so `vulkan_deferred_eviction_live::vulkan_release_open_batch_deferred_deletion_no_drain` read `before=0, after=0` (GAP-371, ROADMAP row 142). Both tests in that file pass on the RTX 4070 box with the fix; the unmodified test is red at `d9839486`. Vulkan CPU-side behaviour and values are unchanged. No CUDA code touched.

## v0.37.4 - 2026-11-01

### Added

- Docs: the S3 design note 6c now records that the judge cache is keyed by hardware class and driver release (EquivalenceKey), not by an ordinal, so step 4c is not needed for it. No code change.

## v0.37.3 - 2026-11-01

### Added

- Docs: step 4 of ROADMAP row 137 (identity in place of index) read and written up as section 6c of the S3 design note: what exists (row 125 step one), where an ordinal is a key or a selector (measured), three levels of change and a recommendation. No code change.

## v0.37.2 - 2026-11-01

### Added

- Docs: ROADMAP row 137 states where it stands after step 3c (done: steps 1 to 3; remaining: 4 identity for index, 5 park DynBackendStorage, 6 backend-gated code out of fuel-dispatch, with measured sizes). No code change.

## v0.37.1 - 2026-11-01

### Added

- Docs: GAP-371 and ROADMAP row 142 for `vulkan_deferred_eviction_live::vulkan_release_open_batch_deferred_deletion_no_drain`, red on the published v0.36.7 (the A2.1 eviction counter never advances), with the bisect plan. No code change.

## v0.37.0 - 2026-11-01

### Breaking

- fuel-dispatch / fuel-tensor (ROADMAP row 137, seam S3 step 3c). **The executor no longer finds a GPU device handle by scanning its storage cache.** A graph that allocates on, or copies to, a CUDA or Vulkan place must hand the executor the devices it holds in a `DeviceRegistry` (`DeviceRegistry::with_cuda` / `with_vulkan`) through a `*_with_devices` entry point (`realize_with_devices`, `realize_many_with_devices`, `realize_with_optimized_with_devices`, `realize_with_optimized_picking_env_with_devices`, `realize_with_optimized_picking_cached_env_with_devices`, `realize_many_with_optimized_picking_env_with_devices`); a place nobody registered is an error naming the place ("no CUDA/Vulkan device registered for this place"). The plain entry points (`realize`, `realize_many`, ...) are unchanged and are for CPU graphs. **Removed:** `fuel_tensor::pipelined_bridge::device_seed_storage` (the 0-byte anchor storage that existed only to be found by that scan); `fuel_dispatch`'s private `find_cuda_device_in_cache` / `find_vulkan_backend_in_cache`. Callers that seeded a cache with a GPU storage and called a plain entry point on a GPU graph must register the device instead. CUDA code in this release was compiled by hand (cuda-build slot, cargo json), not by CI: no runner is registered for this repository (board item 366).

## v0.36.16 - 2026-11-01

### Changed

- fuel-tensor: the remaining device-handle anchors are gone. `KvCache::with_capacity`, the latent and paged KV caches, `DeviceKvPool::new` and the bridge's transient const upload no longer push a 0-byte anchor storage and an `Op::Const` node into a graph and cache; they hand the executor a `DeviceRegistry` built from the `Device` (`realize_many_with_devices`). `pipelined_bridge::device_seed_storage` now has no caller in the workspace and is deleted in the next step. ROADMAP row 137, seam S3 step 3b-5.

## v0.36.15 - 2026-11-01

### Changed

- fuel-tensor: `realize_one_as_multi_device` no longer pushes an anchor storage and an `Op::Const` node per extra device into the graph and cache; the extra devices are registered in the `DeviceRegistry` the executor receives, next to the primary's and the plan-placed GPUs' (`seed_extra_device_handles` is deleted; one `register_device` helper serves all three). A place the registry already holds is not derived again by the plan-driven path. The `device_seed_storage` callers in `inference_context.rs` and `kv_block_pool_device.rs` are unchanged. ROADMAP row 137, seam S3 step 3b-4.

## v0.36.14 - 2026-11-01

### Changed

- fuel-dispatch: `DeviceRegistry` and the two cache-scan lookups move out of `pipelined.rs` into their own module `device_registry.rs` (`pipelined::DeviceRegistry` still names it). fuel-tensor: the CPU-pinned mixed realize no longer pushes a 0-byte anchor storage and an `Op::Const` node per placed GPU into the graph and cache; it registers each placed device's handle in the registry the executor receives (`seed_placed_device_handles` is replaced by `register_placed_devices`). The extra devices passed to `realize_one_as_multi_device` still use anchors (next step). ROADMAP row 137, seam S3 step 3b-3.

## v0.36.13 - 2026-11-01

### Changed

- fuel-tensor: the realize bridge now hands the executor the primary device's own handle (a `DeviceRegistry` built from the `Device` it holds) through the `_with_devices` entry points instead of relying on a storage in the cache to find it (ROADMAP row 137, seam S3 step 3b-2). `fuel-dispatch`: `DeviceRegistry::registered_cuda` and `registered_vulkan` read back what a caller registered. Extra devices of a multi-device graph still use the anchor nodes until 3b-3. No output change intended.

## v0.36.12 - 2026-11-01

### Added

- Docs: cuDNN backend documentation read added to the Nvidia terms note (section 5c) and ROADMAP row 141 updated. No code change.

## v0.36.11 - 2026-11-01

### Added

- fuel-dispatch: `DeviceRegistry::with_cuda` / `with_vulkan` and five additive entry points ending in `_with_devices` (`realize_with_optimized`, `realize_with_optimized_picking_env`, `realize_with_optimized_picking_cached_env`, `realize_many`, `realize_many_with_optimized_picking_env`) so a caller can hand in the CUDA or Vulkan devices it already holds instead of relying on a storage in the cache (ROADMAP row 137, seam S3 step 3b-1). The existing entry points are unchanged and use an empty registry; the lookup still falls back to the cache scan.

## v0.36.10 - 2026-11-01

### Added

- fuel-dispatch: `DeviceRegistry`, the device handles found during one realize keyed by `DeviceLocation` (ROADMAP row 137, seam S3 step 3a). The four CUDA and Vulkan handle lookups in the executor ask it; a lookup remembers the first handle the old cache scan found and the scan itself is unchanged, so behaviour is identical. Parts 3b and 3c replace the scan and delete the seeding.

## v0.36.9 - 2026-11-01

### Added

- Docs: step 3 of ROADMAP row 137 (the device registry) broken into parts 3a to 3c in the S3 design note, with the lookup sites measured and the reason the first part must keep a scan's answer. No code change.

## v0.36.8 - 2026-11-01

### Added

- Docs: follow-up read of the cuBLAS documentation added to the Nvidia terms note (outer-vector and block scaling modes), and ROADMAP row 141 for what is still unread. No code change.

## v0.36.7 - 2026-11-01

### Fixed

- `fuel-dispatch --features cuda` did not compile (E0433: `fuel_quantized` unresolved in `baracuda_dispatch.rs`, the CUDA host-fallback dequantize) because `fuel-quantized` was only a dev-dependency. It is now an optional dependency pulled in by the `cuda` feature. Present in 0.35.2 through 0.36.5; the self-hosted CUDA compile workflow had never completed a run, so nothing caught it.

## v0.36.6 - 2026-11-01

### Added

- fuel-memory: `BackendStorage::copy_from(&mut self, src)`, the one place the per-pair transfer lives (CPU from CPU, CUDA, Vulkan; CUDA to CUDA writes into the existing buffer, Vulkan to Vulkan replaces it with one buffer copy; any other pair returns an error naming both backends). The executor's `Op::Copy` wrappers for CUDA and Vulkan sources are now thin calls to it, so their per-variant matches are gone (ROADMAP row 137, seam S3 step 2). No behaviour change intended.

## v0.36.5 - 2026-11-01

### Added

- Docs: `docs/design-notes/2026-11-02-nvidia-licence-read.md`, a read of the published Nvidia terms (CUDA Toolkit EULA, cuDNN, CUTLASS, CuTe DSL, NCCL, TensorRT-LLM) with pinned sources and UNREAD marks. Not legal advice; no verdict.

## v0.36.4 - 2026-11-01

### Changed

- Baracuda dependencies move to the 0.1.0-alpha.80 family (Baracuda yanked `baracuda-kernels-sys` 0.0.1-alpha.158): every `baracuda-*` crate Fuel names, including `baracuda-kernels-sys`, `baracuda-kernels-types`, `baracuda-cutlass` and `baracuda-cuda-seam` (now `=0.1.0-alpha.80`). They move together because `baracuda-kernels-sys` and `baracuda-cutlass` both link `baracuda_cutlass_kernels`. No Fuel source changes.

## v0.36.3 - 2026-11-01

### Added

- fuel-memory: `BackendStorage::backend_id()` and `BackendStorage::location()` (the designed storage queries, ROADMAP row 137 S3 step 2). `fuel-dispatch` names the backend in seven error messages with `backend_id()` instead of printing an opaque `Discriminant(n)`. No behaviour change otherwise.

## v0.36.1 - 2026-11-01

### Changed

- One definition of the two mappings between `BackendId` and `DeviceLocation` (`DeviceLocation::backend()`, `BackendId::default_location()`) in `fuel-ir`, replacing eight hand-written copies across `fuel-dispatch`, `fuel-graph` and `fuel-tensor` (ROADMAP row 137, seam S3, step 1). Behaviour is unchanged; the public `plan::default_device_for` and `plan::backend_for_device` remain as thin wrappers. The new match is exhaustive, so adding a backend now fails to compile until it is given a default place.

## v0.36.0 - 2026-11-01

### Breaking

- The per-vector-scaled integer dot kernels are removed from `fuel-quantized` and the floating-point route is the only quantized CPU matmul (ROADMAP row 140, board 307). Removed: `GgmlType::vec_dot`, `vec_dot_unopt`, the `VecDotType` associated type, `DIRECT_COPY` and `direct_copy`, the `avx` and `neon` modules, the `float-dot` and `neon-dotprod` features and the `FLOAT_DOT` constant. `matmul` and `matmul_f16` now convert each weight row to f32 and take a plain f32 dot with the f32 activation row: no activation quantisation, no integer multiply, no scaling of an integer block sum. Every block format still reads, writes and dequantizes as before. Versions of `fuel-quantized` before this one were yanked.

## v0.35.18 - 2026-11-01

### Added

- ROADMAP rows 136 to 139 and a design note (`docs/design-notes/2026-11-01-seams-and-cleanup-program.md`) for the work of splitting more of Fuel into separate projects, in a fixed order: measure the structure (136), clean up separation of concerns near the candidate seams (137), define the seams as tested interface crates (138), and only then split, one seam at a time and with its own go (139). Documentation only.

## v0.35.17 - 2026-11-01

### Added

- Stable device identity (ROADMAP row 125, step one): `fuel_ir::DeviceIdentity` (UUID and PCI address) with a matcher that treats an all-zero UUID as absent and never calls an unknown pair the same card; `device_identities()` for the CUDA and Vulkan backends and `VulkanBackend::identity()`; `DeviceMemory.identity` in the device inventory. On this box the CUDA and Vulkan views of the RTX 4070 report the same UUID. The two-GPU Vulkan probe now picks its GPUs by identity instead of by enumeration index, because Vulkan's device order differs between builds here.

## v0.35.16 - 2026-11-01

### Added

- ROADMAP row 118 step one: a design note records what an installed `qwen35` GGUF actually contains (metadata keys, tensor names, types, the 24 Gated DeltaNet and 8 full-attention layers, tied output head, Q6_K and Q8_0 weights, no Q4_K). Read-only; no code changes.

## v0.35.15 - 2026-11-01

### Added

- Vulkan: a Q8_0 QMatMul with one activation row (decode) now runs a fused dequantize-in-the-dot-product gemv (`qmatvec_q8_0`) instead of dequantizing the whole weight to an f32 scratch buffer first (ROADMAP row 119, slice 1). Prefill (more than one row) is unchanged. Q6_K QMatMul now has a Vulkan path at all (`qmatvec_q6_k`, slice 2; it re-reads the weight once per row when there is more than one row, and before it `qmatmul_vk` returned a "not wired" error). Both are checked against an exact host oracle on the RTX 4070. Measured on the same card: single-row Q8_0 decode is 4.3x to 5.4x faster than the old dequantize-then-matmul path on Qwen3.5-4B shapes (ssm_out 467 to 108 us, a 9216 x 2560 projection 1094 to 204 us).

## v0.35.14 - 2026-11-01

### Added

- `fuel_hardware::inventory::inventory()`: one call listing every device of every compiled-in backend with its name, total bytes and FREE bytes (CUDA `cuMemGetInfo`, Vulkan `VK_EXT_memory_budget`, host available memory), keyed by backend and device index, so a placement layer need not probe the OS itself (ROADMAP row 131). `free_bytes` is `None` when a device cannot report it. Checked live on this box for the CPU, CUDA and both Vulkan GPUs (Vulkan device index order was not stable between two runs, so identify devices by name, not index).

## v0.35.13 - 2026-11-01

### Fixed

- `unary_f64.spv` now carries NoContraction on every float add, subtract and multiply, so a driver cannot fuse the double-double `a * b + c` into one FMA. Software Vulkan (Lavapipe) did, which moved f64 sin, cos and sin(1e10) off the reference; those three tests now pass there and their CI skips are gone. `compile.sh` adds the decoration for a kernel marked `// no-contraction`, through the new `no_contraction.py`, because slangc cannot emit it. Checked on the 4070: all 34 Vulkan unary live tests pass.

## v0.35.12 - 2026-11-01

### Fixed

- A realize that spans two devices of one backend (for example Vulkan GPU 0 and GPU 1) no longer fails at device seeding: `seed_extra_device_handles` de-duplicated extra devices by backend, so the second Vulkan GPU never got a handle. It now de-duplicates by device location. A new live check (`two_gpu_graph_realizes`, inside the ignored `deep_chain_realize_on_vulkan_matches_reference`) realizes a graph pinned across two Vulkan GPUs and checks the bytes; it failed before this change (ROADMAP row 114).

## v0.35.10 - 2026-11-01

### Added

- Sampling controls, slice 4 (ROADMAP row 133): `PagedSessionScheduler::add_session_sharing_prefix_with_params` admits a prefix-sharing session with full `SamplingParams`, checking them before the prefix is spliced so a refusal leaves the pool untouched. Tested on CPU against the strategy variant, including logprobs.

## v0.35.9 - 2026-11-01

### Added

- Sampling controls, slice 3 (ROADMAP row 133): a session admitted with `SamplingParams::logprobs` records one `TokenLogprob` per generated token, read through `session_logprobs` on the serial and paged schedulers and `HybridSession::logprobs`. Sessions that did not ask record nothing; an oversized count finishes only that session. Tested on CPU with a tiny model, including `step()` against `step_batched()`. No GPU path was run.

## v0.35.8 - 2026-11-01

### Added

- ROADMAP row 133, slice 2: `add_session_with_params(prompt, SamplingParams, eos_ids, max_new)` on `SessionScheduler`, `PagedSessionScheduler` and `HybridSessionScheduler`, and `fuel::sampling` on the facade. A session admitted with params samples through `sample_with_params` over its own token history (prompt plus generated), so top_k, top_p, min_p and the presence, frequency and repetition penalties apply per session; the legacy `add_session` path is unchanged. One shared `sample_next` serves the three arms. A temperature-only `SamplingParams` reproduces the `Temperature` strategy's tokens (tested in all three schedulers). `logprobs` is refused at admission (slice 3). A sampling error (non-finite logits, a history token outside the vocabulary) finishes that session with the error and leaves the others running.

## v0.35.7 - 2026-11-01

### Fixed

- CI: the portfolio job's licence rule reported 9 source files with no SPDX line. Five `fuel-examples` Python scripts are traced and stamped: four are byte-identical to `huggingface/candle` at `2cf0e66d` (stamped `MIT OR Apache-2.0`, SHA-256 of each recorded in THIRD-PARTY-NOTICES.md), and `marian-mt/python/convert_slow_tokenizer.py` is candle's last version (`d5fee525`) adapted from `huggingface/transformers`, so it is stamped `Apache-2.0` with the HuggingFace attribution line and a new transformers section in THIRD-PARTY-NOTICES.md. They leave the SPDX ratchet's grandfather list; the marian file joins its Apache-only and notice-accounted lists. The four llama.cpp-derived `fuel-quantized` sources stay deliberately unstamped (their headers say they derive from MIT ggml) and are waived by one `[[allow]]` in `.coderipper.toml`.

## v0.35.6 - 2026-11-01

### Fixed

- CI: the portfolio job's unused-return-values rule reported two Medium findings: `DeviceTopology::add_device` (`fuel-parallel/src/topology.rs`, all 8 call sites drop the returned id) and `InferenceContext::remove` (`fuel-tensor/src/inference_context.rs`, all 15 call sites drop the returned storage). Both return values are real API (an index a caller who wires links keeps; the evicted entry, as `HashMap::remove` does); changing a published signature to unit for a lint would be a breaking change. Waived with one `[[allow]]` each, with the reason, in a new `fuel-parallel/.coderipper.toml` and `fuel-tensor/.coderipper.toml` (a workspace sweep reads each member's own file, not the root's). Clears those two only; the two Low findings of the same rule are untouched.

## v0.35.5 - 2026-11-01

### Fixed

- CI: the portfolio job's ci-security rule reported `.github/workflows/checkpoint-tests.yml`, job `qwen35-gated-deltanet`, for running on a self-hosted runner while naming no GPU. It is deliberately self-hosted and CPU-only (ROADMAP row 130; the standing instruction that tests GitHub cannot run go to a self-hosted run), and the rule's concern, a pull request running its own workflow text on the machine, does not apply: it triggers only on push to main and workflow_dispatch and has no secrets. One `[[allow]]` entry in `.coderipper.toml` with that reason. Clears that finding only.

## v0.35.4 - 2026-11-01

### Fixed

- CI: the portfolio job's SUP-004 rule (an include or path read that leaves its crate) reported 10 sites in four test files: `fuel/tests/facade_disjoint.rs`, `fuel/tests/feature_forwarding.rs`, `fuel-cpu-backend/tests/kiss_int_wrap.rs`, `fuel-tensor/tests/kiss_nan_conformance.rs`. All four are workspace-only tests a published tarball cannot compile anyway, already recorded with the same counts in the ratcheted `scripts/packaged-escapes-allowlist.txt`. Four file-level `[[allow]]` entries in `.coderipper.toml`, each with the reason; no directory-wide exclusion. Clears SUP-004 only.

## v0.35.3 - 2026-11-01

### Fixed

- CI: the portfolio job's SEC-002 step (gitleaks) reports one `generic-api-key` finding at `fuel-dispatch/src/dispatch.rs:5008`. It is a false positive in history, not in the tree: a code comment in commit `734febbdd` on main (an earlier copy of the same change, `ea224011d`, is on other branches only). One `[[allow]]` entry in `.coderipper.toml` (rule, that file, that line, with the reason) waives it; no path-wide exclusion. The line cannot drift because the finding is in that immutable commit. This clears SEC-002 only: the same job still reports other findings of medium severity or above (SUP-004, reachability, licence, ci-security, unused-return-values), which are not part of this change.

## v0.35.2 - 2026-11-01

### Fixed

- ROADMAP row 135: `softmax_f64` called the native `exp` on a double, which GLSL.std.450 does not define (the NVIDIA driver accepted it at about f32 accuracy; Lavapipe returned `inf` for the whole row). The double-double exp moved from `unary_f64.slang` to a shared `fuel-kernels-source/kernels/f64_dd_exp.slangh`; `unary_f64.spv` rebuilds byte-identical and `softmax_f64.slang` now calls `poly_exp_d`. The live test tolerance is 1e-13 (was 1e-7; the old kernel misses it by 1.2e-9 on the RTX 4070, checked) and it also runs a `[3, 1024]` row. The by-name Lavapipe skip for `vulkan_dispatch_softmax_last_dim_f64` is removed.

## v0.35.1 - 2026-10-31

### Added

- ROADMAP row 134, slice 1: `.github/workflows/lavapipe-vulkan.yml` runs every live Vulkan test (`vulkan_dispatch_live`, `--ignored`) on Lavapipe (subgroup size 8) on a hosted Linux runner, a CPU job.

### Fixed

- ROADMAP row 134, slice 2: the cross-subgroup combine in 27 Vulkan kernels (softmax, softmax backward, rms_norm, rms_norm backward, layer_norm, layer_norm backward, reduce_last_dim, each in its dtypes; `qmatvec_q4_0`; `matmul_q4_0_tiled`) read one partial per thread of the first subgroup, so on a device whose subgroup has fewer than 16 lanes (Lavapipe: 8) partials past the first `lane_count` were dropped. The combine now strides (`for (sgi = tid; sgi < n_sg; sgi += WaveGetLaneCount())`) and the per-subgroup groupshared arrays hold 64 slots (32 for the 128-thread kernels), enough down to 4 lanes. Born red on Lavapipe (the 1024-column checks in the f32 softmax, rms_norm, layer_norm and reduce tests, and the Q4_0 matvec and tiled tests); the `.spv` files are rebuilt from the sources. Not covered: a subgroup under 4 lanes. The six non-subgroup Lavapipe failures (conv2d bf16 and f16, sin, cos, sin of 1e10, and `softmax_f64`, which calls a native double `exp` that GLSL.std.450 does not allow: new ROADMAP row 135) are skipped by name in the workflow, with a step that fails when one starts passing. They are not fixed by this change. `FUEL_REQUIRE_VULKAN=1` makes `backend_or_skip` panic when no device is found instead of skipping every test green. The leg is expected to be RED on main until the subgroup partial-combine kernels are fixed (slice 2); it is not a required check.

## v0.35.0 - 2026-11-01

### Changed

- **Breaking:** `unpopped-vocab` 0.38.1 -> 0.40.0 (`fuel-kernel-seam` and the `jit` glue in `fuel-dispatch` name it; `fuel-kernel-seam` re-exports its vocabulary types, so a consumer of those types moves with it). No Fuel source change was needed: `Stmt` and `AtomicRmw` are not named anywhere in Fuel's `*.rs` (`git grep -w -E 'Stmt|AtomicRmw' -- '*.rs'` finds nothing), so there is no exhaustive match to add an arm to. `baracuda-kernels-types` (alpha.158) still resolves its own `unpopped-vocab` 0.22 for the telemetry/cuda paths until Baracuda publishes its family.

## v0.34.8 - 2026-10-31

### Added

- ROADMAP row 133, slice 1: `fuel_tensor::sampling` adds `SamplingParams` (temperature, top_k, top_p, min_p, presence, frequency and repetition penalties, seed, logprobs) and the pure host sampler `sample_with_params(logits, &params, history, &mut rng) -> Sampled { token, logprob, top_logprobs }`. Order: penalties, then greedy if temperature <= 0 or NaN, else softmax, top_k, top_p, min_p. With only a temperature set it reduces to `sample_logits` on the same RNG stream (tested). Logprobs are the model's own `log_softmax` of the input logits, unaffected by the controls. Invalid params, empty or non-finite logits and out-of-vocabulary history are typed errors. Not wired into any scheduler (slice 2), no logprobs through the batched arm (slice 3); `SamplingStrategy` and `sample_logits` are unchanged.

## v0.34.7 - 2026-10-31

### Docs

- ROADMAP rows 132 (KV export and restore for Lightbulb checkpoints, lightbulb#275), 133 (sampling controls: top_k, top_p, min_p, penalties, logprobs) and 134 (subgroup partial-combine drops partials below 16 lanes, read from source in 27 kernels). Nothing is built; all three rows are NOT STARTED.

## v0.34.6 - 2026-10-31

### Fixed

- `SamplingStrategy::Temperature { temp: 0.0 }` is documented as "effectively greedy" but `sample_logits` set the inverse temperature to 1.0 and sampled from the UNSCALED softmax, so a caller asking for greedy through the temperature knob got random tokens (the fix is in `fuel-tensor/src/lazy.rs`). `temp <= 0.0` and NaN are now greedy. New `fuel-tensor/tests/sampling_temperature_zero.rs`: temp 0.0 failed on every draw before the fix; a positive-temperature control proves the harness can see non-greedy output. Not changed: `spec_softmax_temp` (speculative decode) has the same `temp == 0.0` shortcut and is a separate decision (a one-hot distribution would change the accept rule).

## v0.34.5 - 2026-10-31

### Fixed

- Vulkan f64 `exp` (and `sigmoid`, `silu`, `tanh` through it) returned 0.0 or a huge garbage double of either sign for `x < ~-708.4`: `poly_exp_d` scaled by `2^k` through `pow2_int`, whose bit pattern is valid only for `k >= -1022`, and the clamp at `x = -745` lets `k` reach -1075. Reported by vulkane (PR 132) for its copy of the same code. `unary_f64.slang` now scales in two steps (`2^(k+200)`, then `2^-200`) below `k = -1022`, so the result rounds once into the subnormal range; `unary_f64.spv` is regenerated. `vulkan_dispatch_unary_exp_f64` now also runs a 3001-point sweep over [-745, -700] (no new `#[ignore]`): 2418 points wrong before the fix, 0 after, on the local Vulkan adapter via `scripts/gpu-run.ps1`. `softmax_f64` is not affected (it calls the native `exp`, not `poly_exp_d`). Only `exp` is swept; sigmoid, silu and tanh at large arguments share the fix but are not swept.

## v0.34.4 - 2026-10-31

### Added

- ROADMAP row 117, scheduler: `fuel_inference::hybrid_session` adds `HybridDecodeModel` (an associated `Cache`, `new_cache`, `step`), `HybridSession` and `HybridSessionScheduler` (round-robin, per-session sampler and RNG, eos and budget, `reap_finished`, `resident_bytes`), and an impl for `Qwen3_5Model` over its existing `Qwen3_5Cache`. `DecodeModel`, `SessionScheduler` and their impls are unchanged. `step` must leave the cache unchanged on `Err`; a failed step finishes only that session. Checked on a toy hybrid model against a whole-history reference, with a negative control for the all-or-nothing rule. Not run on a real Qwen3.5 checkpoint through the scheduler, not batched, and plan-once decode for a hybrid is still unbuilt.

## v0.34.3 - 2026-10-31

### Added

- ROADMAP row 117, step 4 (container): `fuel_inference::hybrid_state::FixedState` holds the fixed-size state of a hybrid model's session, one f32 buffer per `FixedSlot` of a `HybridGeometry`. `FixedState::replace` swaps a step's output buffers in as one unit and leaves the previous state untouched when a layer count, slot count or element count is wrong (the functional rebind of the design note, section 4). A non-f32 slot is refused at construction. Checked on a toy hybrid (two recurrent layers and an attention layer): per-token decode equals the whole sequence at every position, the state bytes do not grow, a bad step changes nothing. Not wired into `SessionScheduler`, and not measured on Qwen3.5; plan-once decode for a hybrid is still unbuilt.

## v0.34.2 - 2026-10-31

### Added

- ROADMAP row 117, steps 2 and 3: `LayerStateSpec::Fixed(Vec<FixedSlot>)` and `FixedSlot { shape, dtype }` (`fuel-inference/src/decode_state_spec.rs`) describe state that is overwritten every step and never grows (a Gated DeltaNet layer's `(S, conv window)`), with `LayerStateSpec::fixed_slots()`. `slots()` returns nothing for a `Fixed` layer, `kv_dims()` stays `None`, and `collapse_uniform` still refuses a model with one. `HybridGeometry::from_specs` builds the scheduler's view of a hybrid model (the attention layers' uniform `(n_kv_heads, head_dim)` plus per-layer kinds) and refuses an empty list, a model with no attention layer, non-uniform attention layers and `Slots` layers. The `Fixed` variant is matched only inside `decode_state_spec.rs` (no other `match` on `LayerStateSpec` exists in the workspace at this ref). No scheduler consumes it yet.

## v0.34.1 - 2026-10-31

### Added

- ROADMAP row 115, step 5: cached decode for Qwen3.5. `Qwen3_5Model::new_cache` / `decode(&mut Qwen3_5Cache, &[u32]) -> Vec<f32>` (`fuel-transformers/src/models/lazy_qwen3_5_decode.rs`) feed `T` tokens after the ones already consumed, carrying each full-attention layer's keys and values and each Gated DeltaNet layer's `(S, conv window)` between calls as host data; `gated_full_attention_cached` (`lazy_qwen3_5_attn.rs`) takes the past keys and values and positions the new tokens after them. Composed unfused f32 CPU path, one graph per call; NOT the plan-once decode session (row 117). `Qwen3_5Model::forward` stays a typed refusal because it is stateless; its message now points at `prefill_logits` / `decode`. `docs/gaps.md` GAP-368 is NARROWED, not closed (no fused kernel, no GPU path, no chunked prefill). Tests in `tests/qwen3_5_forward.rs` on the REAL `Qwen/Qwen3.5-0.8B` weights: token-at-a-time decode matches HuggingFace's own cached decode (top-10 token ids identical at all 8 steps, values within 2.6e-6 relative); 5 tokens then 3 from the carried cache equal the whole-sequence rows within 1.8e-6, while the last 3 from a fresh cache are 0.54 off. Like the other checkpoint tests it SKIPS on GitHub and runs in `checkpoint-tests.yml` (ROADMAP row 130, not yet run anywhere); the numbers are from a by-hand `FUEL_REQUIRE_HUB=1` run. Not covered: bf16, Vulkan, CUDA, speed (per-token cost grows with the unrolled graph; chunked prefill is row 116). Docs: ROADMAP row 131 (one device inventory with free memory, for Lightbulb).

## v0.34.0 - 2026-10-31

### Changed

- **Breaking (pre-1.0 minor):** the workspace pin `unpopped-vocab` moves 0.36.0 -> 0.38.1 (upstream breaking in 0.37 and 0.38). `fuel-kernel-seam` re-exposes the vocabulary types, so its consumers see the 0.38 types; Baracuda moves to 0.38 after the seam trio is published, so one vocab copy remains in `baracuda-cuda-seam`. `baracuda-kernels-types` (alpha.158) still resolves `unpopped-vocab` 0.22 for the telemetry/CUDA paths until Baracuda publishes a 0.38 family. No source change: the code compiles untouched. Checked: `cargo check -p fuel-kernel-seam -p fuel-dispatch --features fuel-dispatch/jit --all-targets` and `cargo test -p fuel-kernel-seam`. Not run: CUDA/Vulkan builds, workspace test suite (CI).

## v0.33.2 - 2026-10-31

### Added

- ROADMAP row 115, step 4: `fuel-transformers/src/models/lazy_qwen3_5_forward.rs` composes the Qwen3.5 decoder layer (`decoder_layer`: zero-centred input norm, the Gated DeltaNet or gated full-attention mixer, residual, post-attention norm, SwiGLU MLP, residual) and the whole 24-layer prefill from position 0 (`Qwen3_5Model::prefill_stages`, `prefill_logits`). `Qwen3_5Model::forward` still returns its typed refusal (GAP-368 narrowed, NOT closed): cached decode needs KV-cached attention and the carried Gated DeltaNet state wired through the stack. Oracle `tests/qwen3_5_forward.rs` (3 tests) on the REAL `Qwen/Qwen3.5-0.8B` weights against committed activations (`tests/fixtures/qwen3_5_0_8b_forward_reference.safetensors`, 199 KB, `scripts/qwen35_reference/forward_ref.py`; activations and top-10 logits only): embedding exact, layers 0, 1, 3, 23 and the final norm within 5e-6 relative, top-10 token ids per position identical to HuggingFace with values within 3.9e-6; Fuel layer 1 against reference layer 3 is 0.51 off. f32 CPU only. The reference also stores top-10 logits of token-at-a-time cached decode, unused until decode lands. The test needs the checkpoint, so it SKIPS on GitHub and is a step of `checkpoint-tests.yml` (ROADMAP row 130, not yet run anywhere); the numbers above are from a by-hand `FUEL_REQUIRE_HUB=1` run. Not covered: cached decode, bf16, Vulkan, CUDA, speed (the Gated DeltaNet token loop is unrolled into graph nodes; chunked prefill is row 116).

## v0.33.1 - 2026-10-31

### Added

- ROADMAP row 115, step 3: `fuel-transformers/src/models/lazy_qwen3_5_attn.rs` composes the Qwen3.5 gated full-attention token mixer (`gated_full_attention`: per-head query/gate split of `q_proj`, zero-centred q/k norms, rotate-half rotary on the first `int(head_dim * partial_rotary_factor)` dimensions, GQA, causal softmax, `sigmoid(gate)`, `o_proj`) from base lazy ops. Prefill from position 0 only (no KV cache yet); not wired into `Qwen3_5Model::forward` (typed refusal stays, GAP-368 narrowed, not closed). Oracle `tests/qwen3_5_attention.rs` (3 tests) on the REAL `Qwen/Qwen3.5-0.8B` weights against committed activations (`tests/fixtures/qwen3_5_0_8b_attn_reference.safetensors`, `scripts/qwen35_reference/attn_ref.py`): layers 3 and 7 match HuggingFace within 1.2e-6 and 3.0e-7 relative; a layer-7-weights control is 1.34 off; a 3-token prefix equals the first 3 rows of the 8-token run (6e-8). By hand (not kept as tests): dropping the `sigmoid` moved layer 3 to 34 relative error and rotating all `head_dim` instead of the partial width to 0.066. Like the Gated DeltaNet oracles it needs the checkpoint, so it SKIPS on GitHub and runs in `checkpoint-tests.yml` on the self-hosted runner (ROADMAP row 130), which has not run anywhere yet; the numbers above are from a by-hand `FUEL_REQUIRE_HUB=1` run. Not covered: KV-cached decode, the decoder layer and whole forward, bf16, Vulkan, CUDA.

## v0.33.0 - 2026-10-31

### Changed

- **Breaking (pre-1.0 minor):** the workspace pin `unpopped-vocab` moves 0.35.0 -> 0.36.0 (upstream breaking, unpopped 0.36.0). `fuel-kernel-seam` re-exposes the vocabulary types, so its consumers see the 0.36 types; Baracuda is held on this so a 0.36 emitter and the seam share one vocab copy. `baracuda-kernels-types` (alpha.158) still resolves `unpopped-vocab` 0.22 for the telemetry/CUDA paths until Baracuda publishes a 0.36 family. No source change: the code compiles untouched. Checked: `cargo check -p fuel-kernel-seam -p fuel-dispatch --features fuel-dispatch/jit --all-targets` and `cargo test -p fuel-kernel-seam`. Not run: CUDA/Vulkan builds, workspace test suite (CI).

## v0.32.1 - 2026-10-30

### Added

- ROADMAP row 115, steps 1-2: `fuel-transformers/src/models/lazy_qwen3_5_gdn.rs` composes the Qwen3.5 Gated DeltaNet recurrence and one token mixer (`gated_delta_net_mixer`, with a carried `GdnState`) from base lazy ops, token loop unrolled, correct-but-slow (chunkwise prefill is row 116). Not yet wired into `Qwen3_5Model::forward`, which still returns its typed refusal (GAP-368 narrowed, not closed). Oracles: `tests/qwen3_5_gdn_recurrence.rs` (4 tests against HuggingFace vectors, including an f64 defect-sensitivity reference; sabotaging the decay reddened them) and `tests/qwen3_5_gdn_mixer.rs` (3 tests on the REAL `Qwen/Qwen3.5-0.8B` weights against committed activations in `tests/fixtures/qwen3_5_0_8b_gdn_mixer_reference.safetensors`, produced by `scripts/qwen35_reference/mixer_ref.py`): layers 0 and 1 match within about 1.1e-6 relative, a carried-state run equals the whole-sequence run, and a wrong-layer control is 0.42 off. **Where the checkpoint tests run:** GitHub-hosted CI has no checkpoint, so they declare a skip there; no self-hosted test job exists yet (only the compile check) and Fuel has no measurements file, so they are run by hand with `FUEL_REQUIRE_HUB=1 cargo test --release -p fuel-transformers --test qwen3_5_gdn_mixer` on a machine with `Qwen/Qwen3.5-0.8B` cached, and the output is pasted in the PR. The job is `.github/workflows/checkpoint-tests.yml` (self-hosted Windows, push to `main` + `workflow_dispatch`, `FUEL_REQUIRE_HUB=1`, fetches the checkpoint with `huggingface_hub`), tracked as ROADMAP row 130; it has NOT run anywhere yet because no runner is registered. Not covered: gated full-attention, full decoder layer, decode, bf16, Vulkan.

## v0.32.0 - 2026-10-30

### Changed

- **Breaking (pre-1.0 minor):** the workspace pin `unpopped-vocab` moves 0.34.3 -> 0.35.0 (upstream breaking: tree-sitter 0.27 in `Frontend::parse`, which needs Rust 1.90; the pinned toolchain is 1.98). `fuel-kernel-seam` re-exposes the vocabulary types, so its consumers see the 0.35 types, and a `baracuda-cuda-seam` emitter on 0.35 now shares one vocab copy with the seam. Fuel calls no parse API: no source change. `baracuda-kernels-types` (alpha.158) still resolves `unpopped-vocab` 0.22 for the telemetry/CUDA paths until Baracuda publishes a 0.35 family. Checked: `cargo check -p fuel-kernel-seam -p fuel-dispatch --features fuel-dispatch/jit --all-targets` and `cargo test -p fuel-kernel-seam` (3 passed). Not run: CUDA/Vulkan builds, workspace test suite (CI).

## v0.31.7 - 2026-10-30

### Changed

- Q8_0, Q4_K and Q6_K GGUF weights now stay quantized (`WeightStorage::Ggml`) in nine more loaders: `lazy_quantized_{gemma3,glm4,lfm2,phi3,qwen2,qwen3,qwen3_moe,smollm3,t5}` (ROADMAP row 124 step 2). Before, those loaders expanded every non-`Q4_0` tensor to f32 at load. Verified end to end for Qwen3 only (`tests/gguf_resident_quantized_qwen3.rs`: resident bytes under a third of f32, logits within 4% of the dequantized model, a 10% scale error caught, red without the change); the other eight are checked by compile and clippy.

## v0.31.6 - 2026-10-30

### Changed

- Docs only: `docs/design-notes/2026-10-30-qwen35-composed-forward-row-115.md` (ROADMAP row 115 before code: the Gated DeltaNet and gated-attention formulas read from the HuggingFace reference, the op mapping, the oracle plan, and an f32 CPU reference run of `Qwen/Qwen3.5-0.8B` whose whole-sequence and cached-decode logits agree to 1.8e-5).

## v0.31.5 - 2026-10-30

### Changed

- Docs only: `docs/design-notes/2026-10-30-hybrid-decode-state-row-117.md` (ROADMAP row 117 design before code: a `Fixed` state variant, functional state rebind, scheduler limits) and a correction to the Qwen3.8-27B audit note, which wrongly said `LayerStateSpec::Slots` could describe a Gated DeltaNet layer's state (`Slots` is a per-token growing buffer; GDN state is fixed-size).

## v0.31.4 - 2026-10-30

### Added

- `WeightStorage::Ggml { qtype, .. }`, `WeightStorage::from_ggml_bytes` and `WeightStorage::resident_bytes` (ROADMAP row 124, step 1): a Q8_0, Q4_K or Q6_K weight tensor of a GGUF now stays quantized from load to `Op::QMatMul` in `QuantizedLlama3Model::from_gguf` instead of being expanded to f32 (4x or more the memory; a tensor whose `in_features` is not a whole number of blocks still takes the f32 path). Other `lazy_quantized_*` loaders are unchanged. `WeightStorage` gained a variant, so an exhaustive `match` on it needs an arm (`fuel-nn`'s `Conv2d::absorb_bn` got one); `fuel-tensor`, `fuel-nn` and `fuel-transformers` build and `clippy --tests -D warnings` clean, other crates were not compiled and name no variant that would need one. Test `fuel-transformers/tests/gguf_resident_quantized.rs` (CPU only; no GPU run, no real GGUF).

## v0.31.3 - 2026-10-30

### Changed

- CUDA `QMatMul` now carries a ledger-backed accuracy claim, so the production realize reaches it (ROADMAP row 128, GAP-154, GAP-335). Why it did not before: the importer downgrades any numeric precision claim with no passing verification-ledger record to UNAUDITED, and the planner's `AccuracyPreferenceFilter` then dropped the unclaimed, non-bit-stable CUDA kernel in favour of the bit-stable CPU one, so `realize_one_as` ran QMatMul on the CPU at m=6,k=128,n=64 and at m=140,k=2048,n=2048 (found by bisecting with a temporary print in `plan.rs`: two candidates enumerated, one after the filter chain). Now `kernel-contracts/cuda/qmatmul.fkc.md` declares `max_relative: 0.0004` and `max_absolute: 0.0004` (the ledger's metric: per element, `rel = |err| / max(|ref|, 1)`, inputs uniform in [-1, 1)), earned by `fuel-dev-tools seed-cuda-accuracy` (new `fkc/verify/accuracy_qmatmul.rs`): Q4_0, Q8_0 and Q4_K, 11 shapes, seeds 1 to 4, `k` up to 8192, both routes, RTX 4070 Laptop. **Measured worst: abs 3.8e-5 and rel 3.2e-5, both at k=8192; small-k cases are around 1e-7; the bound has about 10x margin and the error grows with k, so k above 8192 is not covered.** Two new ledger records (`fkc-verified-ledger.json`). The production realize now reaches the binding at both shapes (probe `gap029_step0_q4_0_cuda_prefill_probe` asserts it; before the claim the same run left the route counters unchanged). `tests/baracuda_qmatmul_audit.rs` is the independent audit: scale-relative error (`max|err|/max|ref|`) vs the f64 product, worst 4.3e-7 on the device route, with the CPU kernel alongside, and an injected 1% block-scale error must exceed the declared bound. Cost ranking is untouched (both static costs are 0; the Judge bootstraps), so reach on a given model still depends on the Judge's measurements; time to first token is NOT re-measured.
- **Behaviour change, not Breaking:** the CUDA `QMatMul` host fallback (a `k` off the format's 64-column read chunk, which in practice means Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 with `k % 64 == 32`; the K-quants need `k % 256 == 0` anyway) now dequantizes the weights on the host and multiplies in f64 instead of calling the CPU kernel, so it is as accurate as the device route (about 4e-8 scale-relative instead of 3e-3 to 8e-3). It was introduced in 0.30.10 and never released with the old numerics; `git grep` finds no caller or test comparing against the CPU kernel's values (the live test's fallback cases used a 5e-3 limit and now use 1e-5). `Q8_1` keeps the CPU kernel (no dequantization, GAP-125; not a weight format any GGUF stores) and is outside the claim. **Cost, measured in the unoptimized test profile on the RTX 4070 box** (`host_fallback_cost_on_the_shapes_that_take_it`): Q4_0 n=2048 k=2080, one row 376 ms vs 5.7 ms for the CPU kernel alone, 140 rows 1.60 s (copies included) vs 670 ms. A decode-shaped fallback call is therefore about 66x slower than before in that profile; a release-profile number was not taken. Which real models hit it was not measured: it needs a hidden or intermediate size that is 32 mod 64.

## v0.31.2 - 2026-10-30

### Added

- CUDA `QMatMul` binding (ROADMAP row 105): `(QMatMul, [F32, U32, F32], Cuda)` is now registered, from `fuel-dispatch/kernel-contracts/cuda/qmatmul.fkc.md`, onto baracuda's GGUF MMVQ kernels for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K: one activation row uses `mmvq_<fmt>`, several rows use the new `fuel_cuda_backend::baracuda::gguf::mmvq_rows_<fmt>` (baracuda's batched MMVQ launcher with one expert and identity routing), and `Q8_1` or a `k` that is not a multiple of the format's read chunk computes on the host through the CPU kernel. `fuel_cuda_backend::baracuda::gguf::mmvq_supports(dtype, ncols)` is the new public predicate for that choice; `fuel_dispatch::dispatch::qmatmul_cpu_by_type` is the CPU kernel choice now shared by the CPU wrapper and the fallback (no behaviour change). **What is verified:** on an RTX 4070 Laptop, `pwsh scripts/gpu-run.ps1 -Project fuel -- cargo test -p fuel-dispatch --features cuda --test baracuda_qmatmul_live` passes 6/6: Q4_0, Q8_0 and Q4_K cases against an f64 reference (device routes within about 1e-7 of the largest output, limit 1e-5; the host fallback, whose CPU kernel quantizes activations to 8 bits, within 6e-4 to 8e-4, limit 5e-3), route counters proving device versus host, a rotated-reference sabotage, and one timing (Q4_0 rows=140 n=2048 k=2048: 3.06 ms on the device including readback against 685 ms for the CPU kernel alone). **What is NOT verified, and is a defect:** the production lazy realize (`realize_one_as`, cost placement on) did NOT reach this binding in `gap029_step0_q4_0_cuda_prefill_probe`, at m=6,k=128,n=64 or at m=140,k=2048,n=2048 (route counters unchanged); with placement suppressed it does. So a model realized in production is not shown to use the binding, and time to first token is NOT re-measured. Why the placer does not choose it is not established; ROADMAP row 128 owns it and GAP-335 stays open for the reach half. Also: the host-side contract test `qmatmul_cuda_contract` and the guard `gap335_cuda_qmatmul_binding` (the old no-binding detector, flipped on purpose) run in CI; no CI leg builds CUDA. GAP-154 is re-opened as the numerical audit of the now-existing route.

## v0.31.1 - 2026-10-30

### Changed

- Docs only: `docs/design-notes/2026-10-30-qwen35-27b-audit.md` and ROADMAP rows 114 to 124 (Qwen3.8-27B re-audit; row 40 updated). Largest finding: `WeightStorage` keeps only `Q4_0` quantized and `QuantizedLlama3Model::from_gguf` dequantizes every other GGML dtype to f32 at load (row 124, first in the PM's order). Sizes in the rows are estimates; the note tags each fact as read, arithmetic or not measured. No code changed.
 Rig facts added (CireSnave, 2026-10-30): audit note section 4b; first target is single-card (Vulkan MI50, then CUDA P40 behind Baracuda SA-13); rows 114, 120, 121 deferred, row 119 raised; rows 125 (device selector) and 126 (Linux gpu-run/cuda-build design) added; row 127 (A770 Vulkan vs oneMKL-via-SYCL measurement plan) added.

## v0.31.0 - 2026-10-30

### Changed

- **Breaking for the dependency:** `unpopped-vocab` is pinned to `0.34.3` (was `0.32.1`), crates.io only, so `fuel-kernel-seam` (and the `jit` glue in `fuel-dispatch`) now require `unpopped-vocab ^0.34.3`. The published `fuel-kernel-seam 0.28.0` requires `^0.32.1`, which gave Baracuda two vocabulary copies and type-identity errors (baracuda#288); the seam crates must be republished from this version. Unpopped 0.34.0's adopter-leaf additions (`ScalarExpr::Exec`, `Stmt::Barrier`, `Place::Alloc`, `KernelFn.launch/allocs`, `DagNode`/`DagKey::Exec`) live in the `unpopped` IR crate, which Fuel does not depend on; Fuel names only `unpopped-vocab`, and a `git grep` of the tree finds those names only in three comments of `fuel-kernel-seam-types`, so no exhaustive match needed an arm. Checked: `cargo check -p fuel-kernel-seam -p fuel-kernel-seam-types -p fuel-kernel-seam-announce --all-targets` and `cargo check -p fuel-dispatch --features jit,baracuda-types,telemetry --all-targets` clean; seam crate tests 63/0, `fuel-dispatch --features jit,baracuda-types,telemetry --lib` 976/0. `baracuda-kernels-types` (alpha.158) still resolves `unpopped-vocab 0.22`, so a `--features cuda` or `baracuda-types` graph carries two vocab copies until Baracuda publishes a 0.34 family; that is not changed here and the CUDA-feature builds were NOT re-run.

## v0.30.9 - 2026-10-30

### Added

- Gate `fuel-ir/tests/registrar_callers.rs` (ROADMAP row 66 step c): a kernel registrar (`pub fn register_*kernels*`) or an optimizer pass (`insert_*`/`fuse_*`/`promote_*`/`lower_*` in `fuel-graph/src/opt.rs` and `fuel-dispatch/src/optimize.rs`) with no production caller fails unless `registrar_caller_allowlist.tsv` has an owned row with an expiry date. A row fails when its name is gone, when it gains a production caller, or when it expires. Measured at this commit: 19 in the population, 15 called; the four rows are `fuse_linear`, `insert_evict_reload`, `lower_const_placement` and `promote_views_for_liveness` (expiry 2026-12-31). It cannot see a caller that is itself never called (so `fuel_tensor::scheduling`'s wrappers of `insert_copies` satisfy it), and it counts a caller behind a cargo feature. Metal has no registrar to find: ROADMAP row 113 records that, NOT STARTED. Test-only change.

## v0.30.8 - 2026-10-30

### Added

- `fuel_tensor::cpu_accel` (ROADMAP row 66, AOCL step): with `--features aocl`, the first lazy realize probes AMD AOCL BLIS once (`probe_aocl_loadable`) and, if it loads, adds `register_aocl_cpu_kernels` to the global binding table, the same once-only install and `cpu_accel_report()` entry (`aocl`) as oneMKL in 0.30.7. Wired, NOT run on hardware by CI: no hosted runner has AOCL, so only the feature-independent once-only tests run there. Locally the feature-on build compiles, but its test exe exits `STATUS_DLL_NOT_FOUND` even with `amd-blis\lib\LP64` on `PATH`, so the AOCL feature-on test has NOT been run anywhere. A `--features aocl` binary needs the AOCL DLL at load time. Metal and the CI check for unregistered kernels are the remaining PRs of row 66.

## v0.30.7 - 2026-10-30

### Added

- `fuel_tensor::cpu_accel` (ROADMAP row 66, MKL step): with `--features onemkl`, the first lazy realize probes oneMKL once (`probe_mkl_loadable`) and, if it loads, adds `register_mkl_cpu_kernels` to the global binding table, so MKL's matmul is offered to the judge (it had no production caller). A library that is not loadable is not an error: nothing is registered, the scalar CPU kernels stay in force, and `cpu_accel_report()` returns `NotLoadable(why)`. Wired, NOT run on hardware by CI: no hosted runner has oneMKL, so only the feature-independent once-only tests run there (registers once across repeated calls; a failed probe registers nothing and stays failed); the feature-on test passed locally only (ROADMAP row 112 adds a self-hosted job). `mkl_rt` is a load-time import: a `--features onemkl` binary without the MKL bin directory on `PATH` exits `STATUS_DLL_NOT_FOUND` before any probe, so the silent fallback holds only where the DLL is discoverable. AOCL, Metal and the CI check for unregistered kernels are the next PRs of row 66.

## v0.30.6 - 2026-10-30

### Changed

- `fuel-lazy-examples`: all 21 binaries meet the standard command-line contract (ROADMAP row 111, CodeRipper `OPS-011`). New `fuel_lazy_examples::cli::standard`, called first in every `main`: `--version`/`-V` print the version and exit 0, `--help`/`-h` print usage and exit 0, an unknown option exits 2 with the message on stderr; nothing is loaded, opened or written before the arguments are understood (`probe` used to write a file named after its first argument, five binaries hung on any probe, four feature-gated stubs treated flags as positionals). The Vulkan binaries declare their own flags (`--list-devices`, `--device=`, `--gguf=`, `--tokenizer=`). Positional arguments are unchanged.
- `SECURITY.md` (new): the supported-versions policy. The latest release line receives security fixes; an older line receives a backport when it is small, otherwise the advisory says that line is not fixed and recommends upgrading; no support period is promised (CireSnave 2026-10-29).

## v0.30.5 - 2026-10-29

### Changed

- Licence compliance, step 2 of 2: every tracked file is now classified against candle in `docs/provenance/FILES.tsv` (own / candle / candle-modified / ggml / not-traced / data / copy, with the evidence per row), generated by `scripts/provenance.py` from this repository's history alone. The fork point is the last pure-candle commit here (`b4b15281b`), whose tree hash equals upstream `huggingface/candle@097655a2`'s. Measured at `origin/main` 6a2c9aca0 plus the interim PRs: of 2029 files, 118 candle, 212 candle-modified, 253 not-traced (not yet judged by a person: the `fuel-transformers` model files and `fuel-lazy-examples` binaries mirror candle's directories, plus files sharing a candle file's name or 10%+ of its lines), 4 ggml, 1133 own (no lineage and no meaningful verbatim overlap: NOT a proof of independent authorship), 180 data, 129 packaged copies. 20 of the 45 workspace members (19 of the 43 publishable) have no candle, candle-modified or not-traced file. New gate `candle_provenance_table_covers_every_tracked_file` in `fuel-ir/tests/spdx_header_ratchet.rs`: a tracked file without a row, a row without a file, or an unknown class fails. No code changed.

## v0.30.4 - 2026-10-29

### Changed

- Dependencies: `zip` 9.0.5 -> 9.1.3 (workspace pin; used by `fuel-formats` pickle reading, `fuel-ir`, `fuel-tensor`), with `typed-path` 0.12.3 -> 0.13.0 in the lock. Ran: `cargo test -p fuel-formats`, `cargo test -p fuel-ir --lib`, `cargo check -p fuel-tensor --all-targets`. No source change.

## v0.30.3 - 2026-10-29

### Changed

- CI (`.github/workflows/rust-ci.yml`): build cache (`Swatinem/rust-cache`, keyed by a CPU-feature hash because `.cargo/config.toml` builds with `target-cpu=native`) on the Test Suite legs, Clippy and Check (ubuntu-latest); the Linux disk-space cleanup deletes its four directories in parallel; the Windows and macOS test legs skip their build and test steps for a PR that changes only documentation and workspace version numbers (`scripts/ci_change_class.py`; required contexts and job names unchanged, `main` pushes always run everything).

## v0.30.1 - 2026-10-29

### Removed

- `fuel-cuda-backend`: the unused `CUDA_QUANTIZE_BLOCK_SIZE` and `CUDA_DEQUANTIZE_BLOCK_SIZE` constants (inherited from the Candle CUDA path; the Baracuda-backed launches size their own blocks, and `git grep` at origin/main finds no reader). They were two of the dead-code findings the `portfolio` sweep reports; that check has ~520 other Medium+ findings and is not required, so this does not turn it green. Not compiled here (the crate needs the CUDA toolchain and the forge); a pure deletion of two `pub const` items that nothing in the workspace names.

## v0.30.0 - 2026-10-29

### Added

- ROADMAP row 67, increment I2 (`fuel-dispatch`): `device_budget` turns a device into a byte budget for `PlanOptions::device_budget_bytes` and says which rule produced it. `resolve_device_budget(explicit, env, available, fraction)` takes an explicit value first, then the `FUEL_DEVICE_BUDGET_BYTES` override, then the probed free bytes times a reserve fraction (`DEFAULT_RESERVE_FRACTION` = 0.9, the design note's proposal); it returns `None` when the device gives no finite figure, and a malformed override or a fraction outside `(0, 1]` is a `BudgetError`, never a silent fallback. `device_budget_from_env` is the opt-in the realize path calls (`pipelined_bridge`): with `FUEL_DEVICE_BUDGET_BYTES` set, the plan gets that budget and the eviction pass runs; unset, the plan is byte-identical. `PlanOptions::with_resolved_device_budget` attaches the result, and the rule reaches `EvictionOutcome::budget_source` so a plan report names its budget's origin.
- **Not on by default**: only the environment override reaches the realize path (the probed rule is built and unit-tested but no production caller uses it). The eviction pass reloads eagerly and the delayed reload is row 67 I3 (design-gated), so a default-on budget would add copies and not lower the analysed peak. The design note's decision 1 (default ON for a pinned CUDA/Vulkan device) stays with the PM until I3 lands.
- Source-level note: `PlanOptions` and `EvictionOutcome` each gain a public field (`device_budget_source`, `budget_source`); `EvictionOutcome` also stops deriving `Eq` (it now holds an `f64`). `EvictionOutcome` is now `#[non_exhaustive]` (it is an output, so downstream only reads it) so a later field never breaks again; a struct literal of `PlanOptions` outside this crate would need the new field. The lane found no literal of either in the workspace or in the sibling checkouts (lightbulb defines its own, unrelated `EvictionOutcome`).
- Docs only: `docs/SLANG-SEAM-REQUIREMENTS.md` records the measured `Params` layout rule (146 `Params` structs, scalar fields only, so std140 and scalar offsets coincide), with the scan method and what was not checked; an earlier note of four fixed-array `Params` kernels is retracted.
## v0.29.0 - 2026-10-29

### Removed

- **Breaking** (`fuel-kernel-seam-announce`): the deprecated plain-AND `negotiate()` and `SEAM_CAP_JIT_ON_REQUEST` (bit 16, in the KISS EXT experimental range) are gone, as the 0.26.33 deprecation notices promised. Use `negotiate_with_role` (a FEAT bit such as `SEAM_CAP_PROVISION_ON_REQUEST` belongs to the provider alone) and `SEAM_CAP_PROVISION_ON_REQUEST` (FEAT bit 32). The test pinning the old plain-AND behaviour is deleted with it; the profile-selection tests now run through `negotiate_with_role`.

## v0.28.1 - 2026-10-29

### Changed

- Docs only: an internal review record updated for the three seam crates, with corrections, including its opening line, which said nothing of Fuel was on crates.io: `fuel-kernel-seam-types`, `fuel-kernel-seam` and `fuel-kernel-seam-announce` 0.26.12 are.

## v0.28.0 - 2026-10-29

### Changed

- `fuel-kernel-seam` moves from `unpopped-vocab` 0.22 to **0.32.1** (PM task, 2026-10-29): the published `fuel-kernel-seam` 0.26.12 asks for `^0.24` and Baracuda's `baracuda-cuda-seam` carries its own vocab copy, so `OperandDesc`/`ElementKind`/`ArchSku`/`TargetId` were two types in one graph (E0308/E0277). The seam's own source needed no change at 0.32.1 (`cargo check -p fuel-kernel-seam --all-targets`). Its public vocabulary types are re-exported from that dependency, so this is **breaking for seam consumers** (pre-1.0: second digit). `fuel-kernel-seam-types` and `fuel-kernel-seam-announce` do not use the vocabulary and change only in version.
- `fuel-dispatch` (feature `jit`): the JIT glue (`jit_adopt`, `jit_carrier`, `jit_ingest`, `jit_ingest_probe`, `tests/jit_synth_kernel_live.rs`) now names the vocabulary types from `unpopped_vocab` directly (new optional dependency, enabled by `jit`) instead of through `baracuda_kernels_types`, which at alpha.158 is still on vocab 0.22. `element_kind_to_dtype` declines the new MX element kinds `F4E2M1`, `F6E2M3`, `F6E3M2` (typed decline; no new emit, Slang seam hold stands). The `telemetry`/`baracuda-types` path and `fuel-cuda-backend` stay on the baracuda-resolved vocab 0.22 until Baracuda publishes a vocab-0.32 family.
- Known and not fixable here: `jit-synth` (`baracuda-cuda-seam`) cannot compile against vocab 0.32 until Baracuda publishes a `baracuda-cuda-seam` that depends on the new `fuel-kernel-seam` and vocab 0.32 (its published alpha.25 is `unpopped-vocab ^0.24` and `fuel-kernel-seam =0.26.12`). Not compiled here (needs the CUDA toolchain).

## v0.27.1 - 2026-10-29

### Added

- Docs only: `docs/SLANG-SEAM-REQUIREMENTS.md`, what the Slang side needs from Unpopped's Frontend/Backend seam that CUDA does not (CireSnave, 2026-10-28, via the PM): a structured binding/ABI manifest (every one of the 147 kernels uses descriptor set 0 with an explicit binding order and a trailing `Params` uniform block), SPIR-V plus the flags that built it, entry names and workgroup size, subgroup operations (27 files), shared memory and atomics (36 and 19 files), packed 16-bit and quantized storage (89 and 6 files), and strided access carried in run-time `Params` (31 kernels). States where ROADMAP row 101 stands (not started) and what Fuel needs from Unpopped to start. Measurements are regex counts over `origin/main` `2eed77789`, with the definitions beside each number.

## v0.27.0 - 2026-10-28

### Changed

- Re-vendored `structure_key_vectors.json` and `dtype_manifest.json` from KISS `bafbe07` (KISS#713, board 315 item 5 option A: `generated_from` now names the emitting program and the `source_commit` member is gone, so `kiss_structure_key_byte_match.rs` no longer asserts it). Fuel's copy was at `86196f7`, so the re-vendor also brings the MX element rows (KISS-CLASSIFY-6.1-0014..-0016; recognition 24 to 27, usable 21 to 24) and the `i32`/`ix64`/`warp` pair vectors: the byte-match now constructs the six new cells (34 positives, all matched or named exclusions) and 27 declines. `fuel_ir::sk4_token` now spells `F4` as `f4e2m1`, `F6E2M3` as `f6e2m3` and `F6E3M2` as `f6e3m2`; `fuel_ir::SK4_DTYPE_TOKENS` grows from 24 to 27 entries (its array type changes: **breaking in the strict sense, PM-allocated 0.27.0: second digit, pre-1.0 breaking**). The structure-key deriver declines an MX element dtype in an accumulator position with the new `DeriveDecline::ElementDtypeAsAccumulator` (6.1-0016; the enum is `#[non_exhaustive]`), asserted by a test whose sabotage (the guard disabled) was seen red. `structure_key_derivation_vectors.json` stays at its `86196f7` blob: at `bafbe07` it also carries 37 contraction-role vectors the harness cannot feed yet (ROADMAP row 109).

## v0.26.33 - 2026-10-26

### Added

- `fuel-kernel-seam-announce`: `negotiate_with_role(local, remote, Role)`, the role-aware live capability word of KISS-ANNOUNCE-7.3-0003: `(local & remote & !FEAT) | (provider & FEAT)`, FEAT = bits `[24, 48)` (`SEAM_CAP_FEAT_MASK`, `SEAM_CAP_PROVIDER_ONLY_MASK`), masked by axis not by recognition. New `Role`, `SEAM_CAP_{EXT,FEAT,SUB}_MASK`, `SEAM_CAP_PROVISION_ON_REQUEST` (bit 32) and `SEAM_CAP_CONTRACT_QUERY` (bit 33). The 56-byte envelope is unchanged (no role on the wire). Tests include both orientations of the KISS corpus worked vector (`0x0011_0003_0000_0001`, where a plain AND gives `0x0011_0000_0000_0001`) and a sabotage sibling (a FEAT bit only the consumer sets is never live).

### Deprecated

- `fuel-kernel-seam-announce`: `negotiate()` (a plain AND, wrong for provider-only bits) and `SEAM_CAP_JIT_ON_REQUEST` (bit 16 is in the KISS EXT experimental range, not the registry; the registry bit is FEAT 32, a different position). Both are removed in 0.27.0; the deprecated `negotiate()` is pinned by a test until then. `examples/gap315_seam_probe.rs` uses the new function. Bit 16 to 32 moves nothing downstream: the PM grepped baracuda and Unpopped at origin/main for `JIT_ON_REQUEST` and found no hits.

## v0.26.32 - 2026-10-26

### Changed

- Docs only (weekly roadmap sweep): the 18 open ROADMAP rows that were stale (latest dated entry more than 14 days old or none, and no owner, blocker or gate named: rows 48, 52, 54, 56, 58, 59, 61, 62, 73, 79, 82, 85, 90, 91, 93, 96, 98, 99) now name the Fuel lane as owner (not scheduled). Row 90 (plan-fragment memoization and horizontal fusion) also carries a design gate: no horizontal-fusion rule family until CireSnave rules.

## v0.26.31 - 2026-10-26

### Changed

- Docs only: corrections to an internal review record, and two design gates until CireSnave rules (ROADMAP rows 67 and 90).

## v0.26.30 - 2026-10-25

### Added

- `fuel-quantized` feature `float-dot` (OFF by default; no default behaviour changes): the CPU quantized matmul converts each weight row to f32 and dots it with the f32 activation row instead of quantising the activations and using the per-block integer `vec_dot`. A measuring instrument for the cost of not using per-block-scaled integer dot products. Measured on TinyLlama-1.1B-Chat Q4_0, CPU (Ryzen 9 7940HX, 32 logical processors, `target-cpu=native`), 24-token prompt then 48 greedy tokens, three alternating runs per build, other lanes building (CPU load 6 to 37% before each run, not idle): **decode 125 to 131 ms/token with the integer dot (7.65 to 7.98 tok/s) against 169 to 177 ms/token with float-dot (5.65 to 5.93 tok/s): float-dot is about 36% slower per decoded token (mean 127.4 ms against 173.5 ms)**; **24-token prefill 2.95 to 3.55 s (6.8 to 8.1 tok/s) with the integer dot against 2.48 to 2.61 s (9.2 to 9.7 tok/s) with float-dot: float-dot is about 21% faster at m = 24** (the weight row is converted once and reused for 24 activation rows). Greedy token ids are deterministic within each build and agree for the first 23 of 48 tokens on this synthetic repeating-token prompt, then diverge (near-tie logits; 30 of 48 positions equal overall), so this is a speed measurement, not an accuracy one. On `main` only Q4_0 reaches this path (Q8_0 is dequantised to f32 at load; the native Q8_0 draft PR #495 would add it). Two tests: the float-dot driver equals the f32 matmul of the dequantised weights, and the default matmul stays within the activation-quantisation error of the same reference.

## v0.26.28 - 2026-10-25

### Added

- Docs only: an internal review record extended to the block-scaled integer dot products of `fuel-quantized`. No code changed.

## v0.26.26 - 2026-10-25

### Added

- ROADMAP row 67, increment I1: `PlanOptions::device_budget_bytes` (default `None`, builder `with_device_budget_bytes`). With a pinned device and a budget, `optimize_graph` runs the residency-eviction pass (`insert_residency_evictions_in`, a `&mut Graph` form of `insert_residency_evictions`; `fuel_graph::opt::insert_evict_reload_in` likewise) after the residency-copy pass. With no budget the graph is unchanged (tested). The pass had no production caller before this.

### Fixed

- `ResidencyPlanner::analyze_on(graph, roots, device)`: the eviction loop now measures the executor's own order (`execution_plan`) and counts only nodes resident on the planned device; the old `analyze` (plain topological order, every output counted, unchanged and still used for KV-pool sizing) could not see an eviction's effect.
- A second run of the eviction pass no longer evicts a source that already feeds an eviction `Op::Move`: two destructive Moves of one source made `execution_plan` panic with "cycle in ordering edges".

### Known limitation

- One eviction round does NOT yet lower the analysed device peak: the reload `Op::Copy` runs right after its `Op::Move` because `Graph` has no way to add a "run after" constraint (64 -> 64 bytes on the test graph). Pinned by `residency::tests::today_the_reload_runs_eagerly_so_the_device_peak_does_not_drop`, which row 67 I3's PR must flip to assert a drop. Not run on a GPU; nothing here sets a budget by default.

- Review fixes (Pip, advisory, on PR #498; each verified against the code before changing it): the eviction pass now stops at the first round that does not lower the analysed device peak and returns an `EvictionOutcome` (`peak_before`, `peak_after`, `fits()`, the chains), which `optimize_graph` surfaces as `OptimizedGraph::eviction`; before, a same-device budget could never be met (the reload runs right after its Move until row 67 I3) and the pass inserted a transfer pair per candidate, up to 16, then discarded the result. A realize root is never evicted (a `Move` consumes its source and the caller reads the root afterwards). `analyze_on` no longer counts a node stamped for another device or an `Op::Alloc` aimed elsewhere. A comment that cited a test that does not exist was corrected. New tests: root never evicted, stalled pass stops and reports, a consumer reading the candidate twice is rewired in both slots; each of the first two was made to fail by removing its fix.

## v0.26.24 - 2026-10-25

### Added

- Docs only: the first pass of an internal review CireSnave ordered before any release (board 286). The record is kept privately.

## v0.26.22 - 2026-10-25

### Changed

- Licence compliance, interim step 1 of 2 (this repository began as a fork of candle, MIT OR Apache-2.0; both licences require the licence text and notice to travel with derived code, and a crates.io release ships source): `THIRD-PARTY-NOTICES.md` now reproduces candle's `LICENSE-MIT` and `LICENSE-APACHE` verbatim (upstream `549eacb0`) and says plainly that the fork's file-level tracing is in progress and untraced files are untraced. Every one of the 43 publishable crates now ships `LICENSE-MIT`, `LICENSE-APACHE` and `THIRD-PARTY-NOTICES.md` (byte-identical copies written by the new `scripts/sync-packaged-notices.py`; previously only the three seam crates carried licence files, and none carried the ledger). Gates: `fuel-ir/tests/spdx_header_ratchet.rs` now derives the publishable crates from the manifests and pins every copy to the root file; CI's "Packaged crates" job gains `verify-packaged-crates.py notices`, which fails if a built tarball lacks any of the three files. Step 2 (a per-file own / candle / ggml via candle / not traced table and a ratchet on new files) follows.

## v0.26.21 - 2026-10-25

### Changed

- Provenance only (no behaviour change): `fuel-quantized`'s `k_quants.rs`, `utils.rs`, `avx.rs`, `neon.rs` and (in part) `cpu.rs` now say they derive from candle (`candle-core/src/quantized/`, MIT OR Apache-2.0, upstream commit `549eacb0`), and `THIRD-PARTY-NOTICES.md` gains a "candle" section: the evidence (the repository's own history blobs for the four files are byte-identical to upstream; 77-96% of the current non-blank lines of those files appear verbatim upstream), the upstream contributors, and what was NOT derived (`dequant.rs`, `awq_repack.rs`, `lib.rs`). The ggml section now says the Q4_0 / Q8_0 / k-quant files reach ggml through candle's port, and that only `BlockQ4_0::from_float` was compared against ggml's source. New gate `candle_derived_files_still_name_their_origin` in `fuel-ir/tests/spdx_header_ratchet.rs`. Other candle-derived files elsewhere in the repository are not traced by this change.

## v0.26.19 - 2026-10-25

### Fixed

- `fuel-model-phi --features cuda` did not compile: its cuda-gated `forward_with_kv_context_captured` names `fuel_dispatch::pipelined::{CapturedDecodeSession, StorageCache}` but the crate did not depend on `fuel-dispatch` (4 x E0433), and called `invalidate_decode_pair_if_stale` unqualified (E0425; the helper is `fuel_tensor::lazy::invalidate_decode_pair_if_stale`, shared with `LlamaModel` by design). Found by the first slot build of the feature: `fuel-model-llama --features cuda` compiled (after 0.26.2's `host_buffer_to_bytes` visibility fix), `fuel-model-phi --features cuda` had these 5 errors. **Compiles with `--features cuda` (slot build at `origin/main@991b93702` plus this change, 0 errors); NOT run on a GPU** (neither crate's captured-decode path has been executed on a device in this change).

## v0.26.18 - 2026-10-25

### Changed

- Docs only: ROADMAP rows 105 (`QMatMul` CUDA kernels for Q4_0 and Q8_0), 106 (CUDA paged attention) and 107 (the scheduler probe's per-op table) from the first CUDA TTFT profile (RTX 4070 Laptop, box idle floor 6-8%, `origin/main@991b93702` plus the phi cuda fix: with #493, without #492 and #496). Row 34 gains the gate that native Q8_0 (PR #495) may not be released until the loader keeps f32 on CUDA devices or a CUDA Q8_0 `QMatMul` exists. Headline numbers: scheduler path SmolLM2-135M Q8_0 145 tokens 14.2 s (lightbulb's 264-298 s was the 0.25.10 per-token re-plan); Q4_0 28.2 s and TinyLlama-1.1B Q4_0 90.6 s, dominated by `Copy` items because `QMatMul` runs on the CPU.

## v0.26.17 - 2026-10-25

### Changed

- CI only: retraction and one declared skip for the Portfolio check. The first hosted run on the 0.9.37 pin (fuel#499, run 40186542506) printed `installed: coderipper 0.9.37; CODERIPPER_VERSION: 0.9.37`, and read a 145G runner (59G used / 86G free before the sweep, 65G / 80G after; `coderipper-build` 4442 MB, `~/.cargo` 449 MB, `coderipper-bin` 24 MB) and `45 members analysed, 1 with errors`. The earlier stated cause (a ~14 GB hosted runner out of disk with 23 of 45 members analysed, in the 0.26.5 entry, the `rust-ci.yml` comment and ROADMAP row 102) came from one run of the 0.9.14 sweep and did not reproduce; all three places are corrected. The one member not judged, `fuel-metal-kernels` (compiles to nothing off macOS, so coderipper's per-run positive controls cannot fire), is now a declared `[[skip_member]]` in the new `.coderipper.toml` (`needs = "xcrun"`, owner the fuel lane): printed "not judged (declared skip)", not a failure, and no finding of any built member is hidden.

## v0.26.14 - 2026-10-25

### Changed

- CI only: the advisory Portfolio check is pinned to coderipper's workflow commit `33bd9292` (read inside that commit: `CODERIPPER_VERSION: 0.9.37`, a step that fails the job when the installed binary is not that release, and `df -h /` / `du -sm` log lines before and after the sweep). The 0.26.5 pin (`0688a6f7`, the commit of tag `v0.9.24`) actually installed 0.9.20; its comment claimed 0.9.24. The first hosted run's installed-version line and df/du numbers go into the PR and to the coderipper lane.

## v0.26.13 - 2026-10-25

### Changed

- CPU `matmul_f32` / `matmul_f32_capacity` run through the `gemm` crate (already a `fuel-cpu-backend` dependency) when `m * n * k >= 16384`, multi-threaded above about a million multiply-adds; smaller products keep the plain `(i, k, j)` loop. The plain loop ran at ~1.3 GFLOP/s and was the whole remaining cost of a CPU prefill: it was every launch of a dequantized (Q8_0, F16, BF16 upcast) model and the LM head. Measured on SmolLM2-135M, 140-token contiguous persistent prefill, CPU release, OMP 4, base `origin/main@c39b9e53` against this change, host 40-60% busy (executables proven different with cmp), alternating runs: Q8_0 (dequantized to f32) 38.4 s and 30.4 s -> 2.2 s and 2.1 s; Q4_0 10.9 s and 10.5 s -> 3.6 s and 3.7 s. The m = 1 matvec (`half_matvec_speed` example, three Qwen3-0.6B projection shapes) 3.5-5.2 ms -> 0.19-0.30 ms. Numerics: the reduction order changed, so results differ from the old loop in the last bits (first logit Q8_0 11.318165 -> 11.318174; Q4_0 10.814059 -> 10.958599 because the quantized layers round activations to Q8_0 blocks and a last-bit difference can move a block boundary; the sampled tokens were identical on 60 tokens for both). `fuel-cpu-backend/tests/matmul_f32_gemm.rs` pins the error against an f64 reference (worst 0.030 of the f32 accumulation bound over six shapes, tolerance 0.1; a transposed weight and a dropped k-block fail it by more than 100x) and that capacity tail rows stay zero. 95 test binaries (cpu-backend, dispatch, tensor, nn, model-llama, inference, transformers, model-phi) passed: 3144 passed, 0 failed, 4 ignored.

## v0.26.8 - 2026-10-25

### Changed

- Docs only: ROADMAP rows 45-95 carry CireSnave's board-282 rulings and placements (2026-10-25, relayed by the PM), with three new rows: 102 (the Portfolio check is advisory-red for fuel), 103 (`QMatMul` for m > 1 by tile dequantization and gemm), 104 (the placement order). Row 49 answers CireSnave's question about the MKL, AOCL and Metal registries with evidence at `origin/main@991b93702`: the kernels exist, the registrars `register_{mkl,aocl}_cpu_kernels` have no caller (since their creation on 2026-05-30), Metal has no binding-table registrar, and the `fkc::ENTRY_POINTS` registries the contracts name never existed; static evidence only, none of the three backends has been run on hardware. Row 67 records that `insert_residency_evictions` has no production caller and nothing prefetches. New design note `docs/design-notes/2026-10-25-larger-than-vram.md` gives the four-increment build order for row 67.

## v0.26.6 - 2026-10-25

### Changed

- `fuel_tensor::persistent_decode::build_decode_graph`: when the caller wants the last position's logits (every `forward_with_kv_context*` prefill), the final norm and the LM head now run on that one row, not on all `seq` rows with the last sliced out afterwards. Logits are bit-identical (CPU f32). Measured on SmolLM2-135M, 140-token contiguous persistent prefill, CPU, release, host 40-65% busy, base `origin/main@c39b9e53` against this change (executables proven different): Q4_0 10.3-10.5 s -> 4.4-4.6 s (the LM-head launch 5.6 s -> 0.03 s, input 322560 B -> 2304 B); Q8_0 29.2 s -> 19.4 s. Pinned by `fuel-model-llama/tests/prefill_last_position.rs` (born red: 7 rows into the head before, 1 after).

## v0.26.5 - 2026-10-25

### Changed

- CI only: the advisory Portfolio check is pinned to coderipper 0.9.24 (was 0.9.14) and `rust-ci.yml` records why the job is red for fuel. [Corrected in 0.26.17: the cause first stated here, a ~14 GB hosted runner running out of disk with 23 of 45 members analysed, did not reproduce; see the 0.26.17 entry.] It stays visible and advisory.

## v0.26.2 - 2026-10-25

### Fixed

- `fuel_tensor::pipelined_bridge::host_buffer_to_bytes` is `pub` (was `pub(crate)`): `fuel-model-llama` and `fuel-model-phi` call it from their `cuda`-feature code in other crates, so `--features cuda` on those crates failed with E0603 (reported by lightbulb on 0.25.10). Not yet re-built with the feature: needs a cuda build slot.

- `PagedSessionScheduler` prefill re-planned the graph for every prompt token: `prefill_pass` called `forward_paged_step` per token, and only `decode_one` used the plan-once route (`forward_paged_step_persistent`) although the scheduler's default plan is `PlanOnce`. Prefill now takes the same route, so the first prompt token builds and optimizes the held graph and the rest rebind it (decode keeps using it). Measured through the scheduler on SmolLM2-135M, CPU release, host 40-65% busy, base `origin/main@c39b9e53` against this change (executables proven different, optimizer calls counted): Q8_0 145-token prompt time to first token 159.5 s (146 optimizer calls) -> 27.0 s (1 call); Q4_0 60 tokens 30.1 s -> 5.0 s; same sampled tokens. Pinned by `paged_prefill_plans_once_not_per_token` (born red: 13 optimizer calls for a 12-token prompt plus 2 decode tokens). The remaining Q8_0 time is f32 matmul over dequantized weights (ROADMAP row 34 follow-ups).

## v0.25.15 - 2026-10-24

### Added

- ROADMAP row 34: `fuel-cpu-backend/examples/half_matvec_speed.rs` times the m = 1 CPU matmul with f32, bf16 and f16 weights. Measured at `origin/main@ac29b53c`, release, median of 15, three Qwen3-0.6B projection shapes: bf16 0.22-0.36 ms, f16 0.19-0.28 ms, `matmul_f32` 3.5-5.2 ms. Example and ROADMAP text only; no kernel change.

## v0.25.14 - 2026-10-24

### Changed

- Changelog/ROADMAP text only (spec-to-roadmap audit, PM task): ROADMAP rows 44-100 record work that about 180 design docs describe and the roadmap did not carry, each marked open/held/done with its source; the roadmap's claims that `hopfield_retrieve` and the early-exit step driver are on main are corrected (both were deleted in B6, 50f0a41c3; row 45). No code, contract or ledger change
## v0.25.13 - 2026-10-24

### Added

- ROADMAP row 34: native CPU mixed-precision matmul kernels `matmul_f32_bf16` and `matmul_f32_f16` (f32 activation x half weight -> f32; the weight widens to f32 as it is read, f32 accumulate), registered at `[F32, BF16, F32]` and `[F32, F16, F32]` from `kernel-contracts/cpu/matmul.fkc.md`, with a bit-stability ledger record each. Worst error 0.021 of the f32 accumulation bound against an f64 reference of the widened weight (four shapes, `fuel-cpu-backend/tests/matmul_f32_by_half.rs`)

### Changed

- `NodeHandle::matmul` accepts an F32 lhs with an F16 rhs (was F32 x BF16 only)
- `optimize_graph` plans a CPU `[F32, BF16, F32]` / `[F32, F16, F32]` matmul natively: it no longer inserts a `Cast(F32)` on the weight, so a half weight stays half-width in memory instead of becoming a resident f32 copy. The `Cast` fallback for a backend WITHOUT the native key is unchanged and still tested

## v0.25.12 - 2026-10-24

### Added

- ROADMAP row 39: `verify/accuracy_half.rs` measures the registered f16 and bf16 CUDA `MatMul`, `RmsNormLastDim` and `SoftmaxLastDim` against an f64 reference of the same half-rounded inputs; `fuel-dev-tools check-cuda-accuracy` prints them (not asserted). RTX 4070 Laptop worst relative error: f16 rms 4.9e-4, f16 softmax 2.1e-4, bf16 rms 3.9e-3, bf16 softmax 8.7e-4; half `MatMul` sits at its output-rounding floor (f16 4.9e-4, bf16 3.9e-3) except `m >= 32, n = 1024, k >= 4096` (f16 1.5e-2, bf16 1.2e-1: cuBLAS split-K reducing in half precision, GAP-369). The half gemm also failed with `status 5` whenever the harness dropped a CUDA context and created another (a baracuda handle-pool bug fixed in alpha.16, GAP-370); the hook now shares one device per process. No claim is earned, no contract or ledger change

### Changed

- Nothing in the published crates' behaviour changes: the measurements are dev-tool code

## v0.25.11 - 2026-10-24

### Changed

- `--features jit-synth` compiles again: `baracuda-cuda-seam` is pinned at `=0.1.0-alpha.15` (was `=0.1.0-alpha.2`), which requires `fuel-kernel-seam{,-types} ^0.25` and was built on 0.25.10. This closes the 0.25.0 "`jit-synth` does not compile" gap (ROADMAP row 41a). Verified on the RTX 4070 Laptop: `cargo test --no-run -p fuel-dispatch --features jit-synth` builds (0 compiler errors, `baracuda-cuda-seam@0.1.0-alpha.15` in the graph); `jit_synth_kernel_live --ignored` under `gpu-run` 6 passed, 0 failed

## v0.25.10 - 2026-10-24

### Added

- ROADMAP row 39: `fuel-dev-tools check-cuda-accuracy` now also measures the bf16 CUDA `FlashAttn` decode kernel (`flash_decoding`) against an f64 reference of the same bf16 inputs: worst 7.63e-4 absolute and relative on the RTX 4070 Laptop over the same 5 cases as f16 (f16 unchanged at 1.2e-4), inside the 1e-3 default bound by about 1.3x. One device and one shape set. Evidence only: no ledger record is written and no claim is earned. Hook-backed, not CI-backed (ROADMAP row 43)

## v0.25.9 - 2026-10-24

### Changed

- Changelog text only: the CUDA accuracy claims of 0.23.2 (`matmul_f32`), 0.24.1 (`rms_f32`, `softmax_f32`), 0.25.3 (elementwise) and 0.25.6 (reductions) now say they are hook-backed, not CI-backed (ROADMAP row 43). No code, contract or ledger change

## v0.25.8 - 2026-10-24

### Added

- ROADMAP row 39: `verify/accuracy_attention.rs` measures the registered f16 CUDA `FlashAttn` decode kernel (`flash_decoding`) against an f64 reference of the same f16 inputs: worst 1.2e-4 absolute and relative on the RTX 4070 Laptop over 5 cases (GQA, `k_len < sk`), inside the 1e-3 default bound. Evidence only: no ledger record is written, no claim added. The live run is `fuel-dev-tools check-cuda-accuracy` (prints and asserts it, writes nothing); `the_measurement_sees_a_perturbed_output` is the retained sabotage sibling. The claim is hook-backed, not CI-backed until ROADMAP row 43 (run it on the self-hosted GPU runner)

### Changed

- `flash-attn-cuda.fkc.md`: the `max_absolute: 0.001` of `flash-attn` and `flash-attn-varlen` is marked UNBACKED in comments. It cited `flash_attn_tests.rs` of the dissolved `fuel-flash-attn-cuda` crate, and neither contract binds a kernel (`fuel_flash_attn_cuda` is not a crate). No field changed

## v0.25.7 - 2026-10-24

### Changed

- Dependencies: `libc` 0.2.190 -> 0.2.191 (lockfile only; supersedes dependabot #470)

## v0.25.6 - 2026-10-24

### Added

- ROADMAP row 39: the CUDA f32 axis reductions carry earned numeric accuracy claims (RTX 4070 Laptop; ledger 1819 -> 1843 records: 8 accuracy records and the first `bit_stable` passes of all 16 reduce entries). `max` and `min` claim 0 (measured exact), `mean` 1e-5 relative and absolute (measured worst 7.5e-8), `sum` 1e-4 relative and absolute (measured worst 4.3e-5 absolute, 3.2e-6 relative, over 65536-element rows). `reduce.fkc.md` is split into an F32 section per op (carries the claim) and the F16/BF16/F64 remainder. The claims hold only over the measured inputs (uniform [-1, 1)) and the nine layouts in `verify/accuracy_reduce.rs` (last, first and middle axis, several axes, full reduction, with and without `keepdim`); `the_measurement_sees_a_perturbed_output` there is the retained sabotage sibling These claims are hook-backed, not CI-backed: only `fuel-dev-tools check-cuda-accuracy` (needs a GPU) checks them, until ROADMAP row 43 runs it on the self-hosted runner.

## v0.25.4 - 2026-10-24

### Changed

- Docs only: sha256 digests and re-verified licences for the `bnb_double_quant` fixtures, a new `qwen3_0_6b_cpu_reference.PROVENANCE.md`, and the seam-crate versioning proposal (`docs/design-notes/2026-10-24-seam-crate-versioning.md`)

## v0.25.3 - 2026-10-24

### Added

- ROADMAP row 39: the 22 CUDA f32 elementwise unary kernels and the 8 binary ones carry earned numeric accuracy claims (measured on the RTX 4070 Laptop; ledger 1643 -> 1819 records). The exact ops (`neg`, `abs`, `relu`, `step`, `sign`, `floor`, `ceil`, `round`, `maximum`, `minimum`) claim 0; the rest claim 1e-5 relative and absolute, except `exp_f32` at 1e-5 relative and 1e-4 absolute (its results reach 148; measured abs 1.8e-5). Every claim is inside `DEFAULT_ACCURACY_BOUND`. `unary.fkc.md` and `binary.fkc.md` are split into an F32 section per op (carries the claim) and the F16/BF16/F64 remainder, as `norm.fkc.md` was in 0.24.1 These claims are hook-backed, not CI-backed: only `fuel-dev-tools check-cuda-accuracy` (needs a GPU) checks them, until ROADMAP row 43 runs it on the self-hosted runner.
- The claims hold only over the measured inputs: `exp` over [-10, 5), `pow` with base [0.5, 4) and exponent [-3, 3), shapes (1,1) (1,1000) (1,3072) (448,1024) (4,8192) plus edge values. `verify/accuracy_elementwise.rs` holds the specs and f64 references; `the_measurement_sees_a_perturbed_output` is the retained sabotage sibling
- `seed_cuda_ledger` builds `bit_stable` probes for `PowElementwise` and `RemElementwise`, so their F32 entries earn `bit_stable` passes

## v0.25.1 - 2026-10-24

### Changed

- CI: the advisory CodeRipper `portfolio.yml` caller is repinned to `d14a22b6` (installs coderipper 0.9.14; the previous pin installed 0.9.6)

## v0.25.0 - 2026-10-24

### Breaking

- MLMF move, slice D (ROADMAP row 42; CireSnave 2026-10-24: "Move any loading/saving portions to MLMF."): fuel's own GGUF parser is deleted. `fuel_formats::gguf::{Content, read_string, VersionedMagic::read, Value::read}` and `fuel_loaders::quantized::gguf_file::Content::read` no longer exist. The one reader is `Content::open(path)` / the new `Content::from_bytes(bytes, path)` over `mlmf-gguf`; `MmapedContent::from_path` and `from_gguf_bytes` use it. `fuel-formats` keeps the wire types (`Value`, `ValueType`, `TensorInfo`, `VersionedMagic`) and the writer; `fuel-tensor-tools` and the `gguf-tokenizer` example are repointed
- **GGUF v1 files are no longer readable** (32-bit counts, written by llama.cpp before mid-2023; `mlmf-gguf` refuses them on purpose and fuel keeps no second parser): a typed error that names "GGUF v1" and says to re-export the model with a current llama.cpp (PM ruling 2026-10-24)

### Changed

- Equivalence, run before the deletion on the 31-file local corpus (`C:\Models\gguf-corpus`): `Content::open` and the old `Content::read` agreed on the magic, the whole metadata map, the tensor-info table, the unsupported-tensor table and the data offset for 30 files; the 31st is the v1 file. The agreement is frozen as `fuel-loaders/tests/fixtures/gguf_corpus_digests.json` (hashes produced by the old reader) and checked by `tests/gguf_corpus_equivalence.rs`; the four known metadata-decode differences (duplicate keys keep the first, a trailing NUL is kept, a bool byte 2..=255 is accepted, a non-UTF-8 key or tensor name is refused) do not occur on any of the 30. The hand-built `gguf_open_mlmf_adapter.rs` tests now assert absolute values instead of comparing with the deleted reader

### Known


### Fixed

- CI: the advisory CodeRipper `portfolio` job is repinned to coderipper `30e012b7`
- GAP-205 closed by deletion (the old parser panicked on `general.alignment = 0`, made unbounded allocations from declared lengths, lossily decoded names and kept the last of duplicate keys); GAP-345 (the `open` vs `read` parity differences) closed with it

## v0.24.5 - 2026-10-24

### Changed

- ROADMAP row 41a: `jit-synth` is back on a single seam copy: `baracuda-cuda-seam` `=0.1.0-alpha.2` (requires `fuel-kernel-seam{,-types}` ^0.24.0) replaces `=0.0.1-alpha.161` (^0.23.0). Control: `jit_synth_kernel_live` 6 of 6 in 3 of 3 default (parallel) runs on the RTX 4070. The next breaking bump of the seam crates needs another republish of that crate

## v0.24.4 - 2026-10-24

### Changed

- MLMF move, slice B (ROADMAP row 42): `fuel_loaders::safetensors::{MmapedSafetensors, BufferedSafetensors}` read the header and tensor directory with `mlmf-safetensors` instead of the upstream `safetensors` deserializer. The public API and the `safetensors::TensorView` it returns are unchanged (226 files reference the type). Equivalence, run against the old reader first and again after the swap (`fuel-loaders/tests/safetensors_equivalence.rs`): identical tensor names, dtypes, shapes and bytes for all 15 dtypes plus an empty and a scalar tensor, two-shard last-wins routing, and the real Qwen3-0.6B-AWQ (702 tensors) and Qwen3.5-0.8B (488 tensors) checkpoints; a flipped byte is caught
- Two known differences: a tensor whose dtype `mlmf-safetensors` cannot resolve is unreachable by `get` (the error names it) where the old reader returned a view; and the upstream reader's contiguity validation of the data region is not replicated (each tensor's range is still checked to lie inside the file, so a truncated file is still refused at open)

## v0.24.3 - 2026-10-24

### Added

- MLMF move, slice A (ROADMAP row 42): `fuel_loaders::awq::{awq_group_size, locate_awq_layers}`, AWQ configuration parsing and packed-layer discovery over `mlmf-awq` and `mlmf-safetensors` (one safetensors file; sharded AWQ is not merged yet). The oracle `qwen3_awq_oracle.rs` uses it instead of its own hand parser, which is deleted. Equivalence on the real `Orion-zhen/Qwen3-0.6B-AWQ` checkpoint, checked before the deletion (`fuel-transformers/tests/qwen3_awq_mlmf_slice_a.rs`): 196 layers located = the 196 projections `load_awq_from_mmapped` reads, every `(out, in)` equal, group size 128

### Changed

- `fuel-loaders`: `mlmf-core`, `mlmf-gguf`, `mlmf-source-file` 0.5.10 -> 0.5.11 (the `Content::open` adapter tests still pass 6 of 6)

## v0.24.2 - 2026-10-24

### Changed

- docs only: `docs/design-notes/2026-10-24-mlmf-move-survey.md`, step 1 of moving model loading and saving to MLMF (CireSnave, 2026-10-24: "Agreed on decision 265. Move any loading/saving portions to MLMF."), and ROADMAP row 42. No code, no API change

## v0.24.1 - 2026-10-24

### Added

- ROADMAP row 39: the CUDA f32 `RmsNormLastDim` (`rms_f32`) and `SoftmaxLastDim` (`softmax_f32`) carry earned numeric accuracy claims, `max_relative` = `max_absolute` = 1e-5 (measured worst 2.4e-7 abs / 1.6e-7 rel and 7.9e-8, over the decode and prefill shapes, RTX 4070 Laptop; ledger 1631 -> 1643: +4 accuracy records and +8 `bit_stable` passes at the re-keyed hashes). `norm.fkc.md` and `softmax.fkc.md` are split into an F32 section (carries the claim) and the F16/BF16/F64 section, as `gemm_dense.fkc.md` was in 0.23.2. `fuel-dev-tools seed-cuda-accuracy` / `check-cuda-accuracy` now cover MatMul, RmsNorm and Softmax These claims are hook-backed, not CI-backed: only `fuel-dev-tools check-cuda-accuracy` (needs a GPU) checks them, until ROADMAP row 43 runs it on the self-hosted runner.
- `verify/accuracy_common.rs` now holds the measurement functions, so the Vulkan and CUDA seeders run the same code through a `Runner` (the Vulkan numbers are unchanged: matmul 2.3e-4 / 8.8e-5, rms 2.3e-7, softmax 5.8e-8, rope 1.2e-7)

### Fixed

- The shared norm and softmax cases passed a flat `[rows * cols]` shape; the CUDA kernels take the row length from the last dimension of the layout, so every case with more than one row was normalised over the whole buffer (measured: softmax `rows=16 cols=22` abs error 0.67). They now pass `[rows, cols]`. Nothing was written to the ledger from the flat shape

## v0.24.0 - 2026-10-23

### Breaking

- `fuel-kernel-seam` depends on `unpopped-vocab` 0.22 instead of `baracuda-kernels-types`, so the types in its public API (`OperandDesc`, `ArchSku`, `TargetId`) are `unpopped-vocab` 0.22's: a consumer on an older vocabulary no longer type-checks against it

### Changed

- ROADMAP row 41a (`jit-synth` does not compile at 0.24.0 until `baracuda-cuda-seam` alpha.162 on `fuel-kernel-seam ^0.24` is published and the pin bumped; the figures below are from 0.23.3): `fuel-dispatch`'s `jit-synth` feature uses `baracuda-cuda-seam` (`=0.0.1-alpha.161`) for `BaracudaSynthesizer`, which left `baracuda-cuda-emit` in 0.20; the baracuda family moves to alpha.158 (nvrtc alpha.153; cudnn, curand, runtime stay at alpha.147, their latest), so one `unpopped-vocab` (0.22.0) is in the graph. Verified: `jit_synth_kernel_live` 6/6 on the RTX 4070 in 6 of 6 default (parallel) runs (`main` cannot build `jit-synth` at all at `3002b4e1`: two `unpopped_vocab` versions, so there is no baseline; before the fix below 5 of 5 parallel runs failed 1-3 of the 6 tests), `fuel-dispatch` lib 818 passed under `gpu-run`, `baracuda_awq_live` 2/2
- `fuel-dispatch/tests/jit_synth_kernel_live.rs`: the six live tests share the process-global JIT slot bank and kernel binding table (slot reclamation asserts on the whole bank; adoption binds by signature and saw another test's kernel as `Ambiguous`), so each now takes a process-wide lock on its first line and holds it until its thread ends
- `fuel-kernel-seam` names `unpopped-vocab` directly because `baracuda-kernels-types` only re-exports `ElementKind`, `OperandDesc`, `ArchSku`, `TargetId` from it: the published seam crate carries no baracuda dependency

## v0.23.3 - 2026-10-23

### Added

- ROADMAP row 40 stage 1: `fuel-transformers::models::lazy_qwen3_5` (`Qwen3_5Config`, `Qwen3_5Weights::load_from_mmapped`, `Qwen3_5Model`), the config and weight loader for the dense Qwen3.5 Gated DeltaNet / full-attention hybrid. Every tensor is shape-checked against the config; decoder RMS norms are stored as `1 + w` (zero-centred, measured on the real checkpoint). `Qwen3_5Model::forward` is a typed refusal until the recurrence exists (GAP-368). `tests/qwen3_5_loader_oracle.rs` loads `Qwen/Qwen3.5-0.8B` from `FUEL_QWEN35_DIR` (Hub skip when unset): 320 of 320 language-model tensors, 0 missing, 0 unread

## v0.23.2 - 2026-10-23

### Added

- ROADMAP row 39 (first claim): the CUDA f32 `MatMul` now carries an earned numeric accuracy claim, `max_relative` and `max_absolute` 2e-4 (measured worst 3.8e-5 and 5.0e-5 over 12 shapes, k up to 4096, against an f64 host matmul, RTX 4070 Laptop). `fuel-dev-tools seed-cuda-accuracy` earns it, `check-cuda-accuracy` measures without writing; the helpers shared with the Vulkan seeder moved to `verify/accuracy_common.rs` These claims are hook-backed, not CI-backed: only `fuel-dev-tools check-cuda-accuracy` (needs a GPU) checks them, until ROADMAP row 43 runs it on the self-hosted runner.
- `kernel-contracts/cuda/gemm_dense.fkc.md` is split into `matmul_f32` (carries the claim) and `matmul` (F16, BF16, F64). One section fanned over four dtypes, so a numeric claim there would have needed a pass for each, and F16/BF16 cannot meet the f32 bound. The dtype list is part of the revision hash, so the four MatMul entries are re-keyed: the ledger gains 4 `bit_stable_on_same_hardware` passes at the new hashes plus the 2 accuracy passes (the old-hash records stay, now unused)

### Changed

- CI: the CodeRipper `portfolio` job is repinned to coderipper `a48fc6cc` (sweeps every workspace member)

## v0.23.1 - 2026-10-23

### Added

- CI: an advisory, non-blocking CodeRipper `portfolio` job in `rust-ci.yml` (reusable workflow pinned to a coderipper commit SHA; not a required check)

### Changed

- `fuel-transformers`: `Qwen3Weights::load_layer` split further (`load_norm_gains`) to get under the cyclomatic-complexity limit; no behaviour change

## v0.23.0 - 2026-10-23

### Breaking

- `fuel-tensor`: `WeightStorage` gains a variant, `Awq(Arc<AwqHostWeight>)` (it is not `#[non_exhaustive]`, so an exhaustive `match` on it in downstream code no longer compiles; `fuel-nn`'s `Conv2d::absorb_bn` is updated in this change)

### Added

- `fuel-tensor`: `awq::AwqHostWeight`, a graph-independent AWQ linear in the kernel layout (`from_hf_buffers`, `load`, `matmul`), applied by `WeightStorage::apply_linear`
- `fuel-transformers`: `Qwen3Weights::load_awq_from_mmapped` loads a HuggingFace `*-AWQ` Qwen3 checkpoint; `load_from_mmapped` and it share one body
- ROADMAP row 31c: `tests/qwen3_awq_oracle.rs` runs `Orion-zhen/Qwen3-0.6B-AWQ` end to end and compares 16 greedy tokens with the independent HF/AutoAWQ reference (reads the checkpoint from `FUEL_QWEN3_AWQ_DIR`; a `Hardware::Hub` skip when absent). GAP-367 records the missing CPU `AWQ_MATMUL` binding

### Fixed

- `fuel-cuda-backend`: `awq_gemm_f16` now calls `awq_can_implement_f16` before any allocation or launch (it was already rejected by baracuda's `_run`, which repeats the check; measured on the RTX 4070: `n=96`, `split_k_iters` 0 and -1, `k=256` with `split_k_iters=7`, `group_size=96` and `k=200` all return `Err`, and the honest control runs). The sm_80+ requirement is not a shape check and is not enforced there
- Corrected overclaims about AWQ on CUDA (contract, wrapper comment, `fused.rs` KNOWN_GAPS text, `OpParams::AwqMatmul` doc, the 0.22.7 entry below): only F16 activations are bound, and an F32/BF16 `AWQ_MATMUL` fails with `NoBackendForOp` unless explicitly lowered to its decompose first (GAP-367)
- `fuel-dispatch/tests/baracuda_awq_live.rs`: a refusal test for the shapes above, and a run-to-run determinism check (two launches on identical inputs must match byte for byte) behind the contract's `same_hardware_bitwise` claim

## v0.22.10 - 2026-10-23

### Removed

- `fuel-tensor`: the committed slice of `Orion-zhen/Qwen3-0.6B-AWQ` (added in 0.22.5 with the AWQ loader). That checkpoint is GPL-3.0, not Apache-2.0 as its provenance note said, so no part of it is kept in the repository (git history was rewritten to drop it). The two real-bytes tests now cut the same slice in memory from `$FUEL_QWEN3_AWQ_DIR/model.safetensors` and declare a `Hardware::Hub` skip when it is absent (fatal under `FUEL_REQUIRE_HUB`). It was never in a published crate: fuel-tensor 0.22.4 is the newest on crates.io

## v0.22.9 - 2026-10-23

### Changed

- Docs only: `docs/method-rules.md` gains three architect-approved entries with their `CLAUDE.md` pointers (`an-error-count-is-a-count-of-surfaces-not-causes`, `a-hook-you-route-around-on-a-guess-is-a-hook-you-have-not-read`, `a-name-search-is-structurally-blind-across-a-seam`); GAP-366 narrowed to the six drafts still awaiting the architect; ROADMAP frontier item 41 schedules the adoption of unpopped 0.22.0

## v0.22.8 - 2026-10-23

### Changed

- Docs only: `docs/gaps.md` rows GAP-360..366 and notes on GAP-287/302/303 for eleven stale open issues, and ROADMAP frontier item 40 (Gated DeltaNet)

## v0.22.7 - 2026-10-23

### Added

- `OpKind::AwqMatmul` with a CUDA F16 binding (`baracuda_dispatch::awq::awq_matmul_f16`, W4A16 AWQ GEMM) registered from the FKC contract `kernel-contracts/cuda/awq_matmul.fkc.md`; `AWQ_MATMUL` bridges to it in the runtime fused-kernel table (ROADMAP row 31a). Only F16 activations are bound: F32/BF16 AWQ is reachable only through an explicit lowering to the op's decompose (GAP-367)

## v0.22.6 - 2026-10-23

### Changed

- `fuel-metal-kernels`: `objc2*` dependencies are target-gated to macOS/iOS and the library is empty elsewhere, so `cargo publish` verification builds on non-Apple hosts

## v0.22.5 - 2026-10-23

### Added

- `fuel-tensor`: `awq` module — `load_awq_layer` / `awq_from_hf_buffers` / `AwqWeight::matmul` load a HuggingFace `*-AWQ` (GEMM) layer into the `AWQ_MATMUL` kernel layout (ROADMAP row 31b)

## v0.22.4 - 2026-10-23

### Added

- `fuel-inference`: `PagedSchedulePolicy {AdmissionOrder, Priority}` with `PagedSessionScheduler::set_policy` / `policy`. Under `Priority`, `step` and `step_batched` visit ready sessions (prefill and decode) highest `set_priority` first, ties in admission order; `step_batched` runs the group holding the highest-priority session first. The default stays `AdmissionOrder`, so existing callers are unchanged, and per-session outputs are identical under both policies.

## v0.22.3 - 2026-10-23

### Added

- `fuel-transformers`/`fuel-inference`: `Qwen3Model` and `QuantizedQwen3Model` implement `PagedDecodeModel` (single-step and ragged batched paged decode, validate-first). A correctness slice, not a speed one: there is no fused CUDA `PagedAttn` kernel, so paged attention runs on CPU with D2H copies. Dense configs only (a sliding-window config is a typed `Err`) and the plan-once entry re-plans every token: GAP-359.

## v0.22.2 - 2026-10-23

### Added

- `fuel-inference`: `PagedSessionScheduler::session_new_tokens(id)`, the per-session incremental-token accessor `SessionScheduler` already had, so a streaming serving loop can read each token the tick it is produced instead of only at `reap_finished`.

## v0.22.1 - 2026-10-23

### Added

- `fuel-transformers`/`fuel-inference`: `Llama3Model` and `QuantizedLlama3Model` implement `PagedDecodeModel`, with the llama3-scaled RoPE frequencies threaded through the paged forwards (`LlamaModel::forward_paged_step{,_persistent,_batched}_inv_freq`, `Tensor::rope_tables_const{,_batched}_with_inv_freq`). A correctness slice, not a speed one: there is no fused CUDA `PagedAttn` kernel, so paged attention runs on CPU with D2H copies.

## v0.22.0 - 2026-10-22

### Changed

- **Breaking** `fuel-graph`: `Tensor::awq_matmul` / `AWQ_MATMUL` now take the baracuda kernel layout instead of the HF checkpoint layout: weight `[N, K/8]`, zeros `[N, zeros_w]`, scales `[N, 8*zeros_w]` in F16, group size 64 or 128 (`awq_zeros_w` gives the padded width). HF checkpoints are repacked once on the host by `fuel_quantized::awq_repack::repack_hf_awq_for_kernel`. The op is still decompose-only; the CUDA registration is the next step of ROADMAP row 31.

## v0.21.1 - 2026-10-22

### Fixed

- `fuel-loaders` `derive_config`: an absent `{arch}.rope.freq_base` now defaults to 10000.0, as llama.cpp does (`llama-model.cpp` initialises `rope_freq_base_train = 10000.0f` and reads the key as optional). A present key keeps its value; a present key of the wrong type still declines. Unblocks GGUF files that omit the key (e.g. stories15M).

## v0.21.0 - 2026-10-22

### Changed

- **Breaking** `fuel-dispatch`: the default placement preference is now by accuracy claim, not by bit-stability (board 240, option D). `BitStablePreferenceFilter` is removed and replaced by `AccuracyPreferenceFilter` (`DEFAULT_ACCURACY_BOUND`, `AccuracyBound`, `meets_accuracy_bound`) in `default_chain`: cost ranking now compares, across devices, the kernels whose accuracy claim is within 1e-3 relative and absolute, with a kernel that has an earned `bit_stable` ledger pass counting as reference-grade and a kernel with no claim not winning by default. `PrecisionRequirement { require_bit_stable }` (strict reproducibility) is unchanged. Default-mode graphs that place a claimed non-bit-stable GPU kernel are no longer bit-identical run to run in the last bits.
- `fuel-dispatch`: the Vulkan f32 `MatMul`, `RmsNormLastDim`, `SoftmaxLastDim` and `Rope` contracts declare measured `max_relative` / `max_absolute` claims (`vulkan/matmul.fkc.md`, `vulkan/norm.fkc.md`, `vulkan/rope.fkc.md`; the f32 binding is split out of the fanned norm and rope sections so it can carry its own precision block). `fkc-verified-ledger.json` gains the 8 accuracy records and 58 refreshed Vulkan `bit_stable` passes (records earned at the current kernel revisions; none replaced). New `fuel-dev-tools seed-vulkan-accuracy` and `check-vulkan-accuracy`.
- Qwen3-0.6B decode on Vulkan: all 253 matmuls, and the norms, rope and softmax, now place on Vulkan (decode step 4,271 ms to 36 ms median; ROADMAP item 21).

## v0.20.71 - 2026-10-22

### Changed

- Docs only: ROADMAP row 37 (GGUF `head_count_kv` default, done in 0.20.69) and row 38 (CUDA clippy lint debt).

## v0.20.70 - 2026-10-22

### Changed

- Dependencies: every `baracuda-*` pin goes from `0.0.1-alpha.116` to `0.0.1-alpha.147` (the padded OC-major AWQ layout, baracuda#219; ROADMAP row 31). `unpopped-vocab` 0.20.1 -> 0.20.19 follows transitively.

## v0.20.69 - 2026-10-22

### Fixed

- `fuel-loaders`: `derive_config` reads an absent `{arch}.attention.head_count_kv` as `attention.head_count` (llama.cpp's own convention) instead of declining; a present key keeps its value and a present key of the wrong type still declines (ROADMAP row 37, from Lightbulb's census: stories15M q4_0/q8_0 failed only on the missing key).

## v0.20.68 - 2026-10-22

### Added

- `fuel-quantized`: `awq_repack` (`repack_hf_awq_for_kernel`, `awq_zeros_w`, `HF_AWQ_PACK_ORDER`): host repack of a HuggingFace `*-AWQ` layer into the padded OC-major buffers baracuda's AWQ kernel reads (ROADMAP row 31, loader step). Tested against baracuda's documented read formula; no CUDA needed.

## v0.20.67 - 2026-10-22

### Added

- `fuel-inference`: `PagedSessionScheduler::stats()` (`PagedSchedulerStats`), `session_infos()` (`PagedSessionInfo`) and `set_priority()` (ROADMAP row 33). Mechanism only: the scheduler reports phase counts, KV free blocks and bytes, and lifetime admit/reap/evict/restore/step totals, and stores a per-session priority it never orders by.

### Changed

- Docs: ROADMAP row 31 records baracuda#219 (padded OC-major AWQ layout; the Marlin repack was wrong alpha.64-alpha.145, fixed alpha.146).

## v0.20.66 - 2026-10-22

### Changed

- Docs only: ROADMAP row 36 (un-ignore `t5_gpu_batched_flash_equals_serial_bf16` on a self-hosted GPU runner).

## v0.20.64 - 2026-10-22

### Added

- `fuel-kv-pool`: `CacheStats` and `KvBlockPool::cache_stats()` count block-index lookups, block hits and misses, commits and evictions (ROADMAP row 32). Mechanism only: the pool decides nothing from them.

## v0.20.63 - 2026-10-22

### Changed

- Docs only: ROADMAP rows 32-35 record the gaps Lightbulb found removing Candle (prefix-cache stats, scheduler observability, bf16 CPU weights, and the undecided remainder).

## v0.20.62 - 2026-10-22

### Changed

- Docs only: README records what the 0.20.61 publish covered. All 40 publishable crates went to crates.io at 0.20.61 from `6dded17a`, read back from crates.io (40 present, 0 yanked). Held at 0.20.14: `fuel-examples`, `fuel-lazy-examples`, `fuel-test-support`; the fixture crates are `publish = false`. Holes: the publish ran with `DOCS_RS=1`, so the CUDA kernel (`nvcc`), `mkl` and `aocl` builds were not verified, and `fuel-metal-backend` was published `--no-verify` (`gemm-f16` does not cross-compile on Windows). ROADMAP row 31 (AWQ) records baracuda's scale-layout finding (baracuda#218).

## v0.20.61 - 2026-10-22

### Fixed

- `fuel-dispatch` could not be packaged from a plain source archive (no `.git`): cargo drops hidden files from a non-git file walk, so `kernel-contracts/.fkc-verified-ledger.json`, `include_str!`d by `fkc/verify/ledger.rs`, was missing from the tarball and the verify step failed. The ledger is now `kernel-contracts/fkc-verified-ledger.json`. The 0.20.60 `Packaged crates` job could not see this: it packages from a git checkout, where hidden tracked files are included.

### Added

- `scripts/verify-packaged-crates.py`: a `src/` include of a hidden file (any path component starting with `.`) is now a hard failure, with a selftest control.
- ROADMAP row 31: AWQ/Marlin loader -> op -> kernel gap.

## v0.20.60 - 2026-10-21

### Added

- CI job `Packaged crates` and `scripts/verify-packaged-crates.py`: every publishable crate is packaged (`cargo package --workspace --locked --no-verify`), each `.crate` is scanned for `include_str!`/`include_bytes!`/`include!`/`#[path]` targets outside its own tarball (a `src/` or `build.rs` escape is a hard failure with no allowlist; `tests/`/`benches/`/`examples/` and runtime `CARGO_MANIFEST_DIR/..` escapes live in the shrink-only `scripts/packaged-escapes-allowlist.txt`, 12 entries today, and a stale entry fails), then every `.crate` is extracted into a throwaway workspace patched to itself and `cargo check`ed. Known-bad controls run first (`selftest`). Named holes, printed by the job: the CUDA/forge compile is not verified (`DOCS_RS=1`), and the `WORKSPACE_EXCLUDES` crates are not built. This closes the gap that let `fuel-dispatch` 0.19.1/0.20.0/0.20.14 publish unbuildable (fixed in 0.20.59).

### Changed

- `fuel-dispatch` `fkc::validate` test: the FDX code table (`fuel-ir/src/dlpack/codes.rs`) is read at run time from the workspace instead of `include_str!`d from outside the crate. A tarball cannot run that test; it fails loudly rather than skipping.

## v0.20.59 - 2026-10-21

### Fixed

- `fuel-dispatch` did not build from its published crate: 86 `include_str!` sites in `src/` embedded `docs/kernel-contracts/**`, a path outside the crate that a packaged tarball does not contain. The contract corpus now lives at `fuel-dispatch/kernel-contracts/` (one copy; `docs/kernel-contracts/README.md` is a pointer), and every `include_str!`, the 7 runtime `CARGO_MANIFEST_DIR` reads, the source-scan tests and the live docs follow it. Still outside their crate and test-only (not a consumer build break, but `cargo test` from a tarball fails): `fuel-dispatch` `fkc::validate` reads `fuel-ir/src/dlpack/codes.rs`; `fuel-tensor` and `fuel-cpu-backend` read `fuel-dispatch/fixtures/kiss-corpus`; `fuel` reads sibling manifests. Tracked for follow-up PRs.

## v0.20.58 - 2026-10-21

### Security

- `zip` 8.6.0 -> 9.0.5 (RUSTSEC-2026-0367..0369, fixed in >=9.0.0); `zip::ZipArchive::file_names` now yields `Result`s, handled in `fuel-formats` `read_pth_tensor_info`.
- Lock-only: `rustls` 0.23.45 -> 0.23.46 (RUSTSEC-2026-0346..0349), `rustls-webpki` 0.103.15 -> 0.103.16, `webpki-roots` and `webpki-root-certs` -> 1.0.10 (RUSTSEC-2026-0381..0383); `cargo audit`: no vulnerabilities (3 unmaintained warnings: `paste`, `ttf-parser`, `unsafe-libyaml`).

## v0.20.57 - 2026-10-21

### Changed

- Vulkan: `Pipelines::new` (1,457 lines, cyclomatic complexity ~594) is now driven by one `pipelines!` table in `fuel-vulkan-backend/src/pipelines.rs`: a row is `pipeline_field, layout_field, SHADER, descriptor_layout, kind;` with kind `required`, `gated` or `coop`, built by `Build` methods, so adding a kernel is one row. The 176 `Pipelines` field names, types and drop order are unchanged (no call-site edits); the file shrank from 2,125 to about 550 lines. The `spirv_caps` source scan now counts the `gated`/`coop` rows (49, as before). ROADMAP row 30.

## v0.20.55 - 2026-10-21

### Changed

- Vulkan: a kernel whose shader needs an optional device feature the device does not report (`uniformAndStorageBuffer16BitAccess`, `shaderInt16`, `shaderBufferInt64Atomics`, `vulkanMemoryModel`, `vulkanMemoryModelDeviceScope`) is no longer created. `Pipelines::new` reads each module's `OpCapability` words (new `spirv_caps`, a `Gate` helper outside `Pipelines::new`), so no hand-kept table can drift, and the 49 affected pipeline fields are now `Option`; reaching one on a device that lacks the feature returns a typed `KernelUnavailable { kernel, missing_feature }` (via `Pipelines::pipeline`, listed in `Pipelines::unavailable`). Behaviour on the RTX 4070 and AMD 610M (which report all five) is unchanged. Tests inject each feature absent and assert the declined kernels, with a sabotage sibling that enables the feature and asserts the kernel is offered. Not done: placement does not yet avoid such a kernel before execution (the Vulkan kernel binding table is device-independent); see ROADMAP row 26.

## v0.20.54 - 2026-10-21

### Changed

- Vulkan buffer recycler: the 512 MB total cap is now enforced when a buffer is freed (`VulkanBuffer::drop`, destruction outside the pool lock), not only at the next allocation, so a mass free can no longer park more than the cap. ROADMAP row 28.

## v0.20.53 - 2026-10-21

### Changed

- Vulkan realize: `ContiguizeOf` work items are backend-neutral for chunking (their `Cpu` target is a placeholder, which made every use look like a Vulkan-to-Cpu switch and forced a batch submit); a Vulkan kernel item arms the async path itself, so a pure-Vulkan realize now uses deferred eviction (the evicted buffer is retained on the open batch via `VulkanBackend::retain_in_open_batch`, with no submit) instead of the blocking per-eviction flush, and submits the open batch once it holds 48 dispatches. Single-device Vulkan graphs therefore take the deferred path.
- Fixed a latent write-after-read in the Vulkan buffer recycler that larger batches expose: a buffer freed inside the open batch could be handed out again and written in the same batch while an earlier dispatch still read it. Parked buffers now carry the batch epoch they were freed in (bumped at every submission) and are reused only after a batch boundary.
- Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070, per-device preference of the unmerged #426 applied locally), alternating runs in a quiet window: step 43-54 ms -> 30-36 ms. CPU-fixture check unchanged (max logit difference 9.2e-5, 0 of 64 tokens differ); Khronos synchronization validation reports 0 hazards. Not tested: CUDA+Vulkan mixed graphs, more than one Vulkan device.
- ROADMAP row 28: enforce the recycler cap at free time.

## v0.20.52 - 2026-10-21

### Changed

- New example `recycler_pool_probe` and the measured worst-case VRAM of the Vulkan buffer recycler after the depth change: with 64 distinct sizes (2 KiB to 24 MiB) freed at once the pool parks 1,260 MiB until the next allocation, then trims to 511 MiB (the unchanged 512 MB cap). Documentation and example only.

## v0.20.50 - 2026-10-21

### Changed

- Vulkan decode host time: the buffer recycler's per-bucket depth now scales with buffer size (as many as fit in 16 MiB, between 4 and 1,024; it was a flat 4) and trimmed buffers are destroyed outside the pool lock, so a decode step's hundreds of same-sized temporaries are recycled instead of destroyed and recreated; and `upload_host_buffer_to_device` stages directly on Vulkan instead of realizing a transient graph per buffer. New phase timers `decode.token_host_compute` and `decode.token_upload`. Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070, per-device preference of the unmerged #426 applied locally), alternating runs: step 59-62 ms -> 43-45 ms. CPU-fixture check unchanged (max logit difference 9.2e-5, 0 of 64 tokens differ). The pool can hold more, smaller buffers within its existing 512 MB cap; VRAM held was not re-measured.

## v0.20.49 - 2026-10-21

### Changed

- ROADMAP rows 26 (kernels unavailable when a declared Vulkan feature is absent) and 27 (test plan for the 11 numerics-changing SPIR-V validation errors). Documentation only.

## v0.20.47 - 2026-10-21

### Fixed

- Vulkan device creation now probes and enables, only when the device reports them, the features the committed SPIR-V already declares: `uniformAndStorageBuffer16BitAccess`, `shaderBufferInt64Atomics`, `shaderInt16`, and on the cooperative-matrix path `vulkanMemoryModel` with `vulkanMemoryModelDeviceScope`. The Khronos validation layer reported 131 errors on a Qwen3 decode; it now reports 11 (one run). CPU-fixture check unchanged (max logit difference 9.2e-5, 0 of 64 tokens differ). A device lacking one is not given it (`VulkanBackend::declared_features_absent`, plus a warning); device creation does not fail. Remaining: shared memory above 32,768 bytes in three flash-attention shaders and f64 `Exp` in `softmax_f64` (numerics, reported). New `scripts/spirv_audit.py` (static per-shader capability audit) and `docs/research/vulkan-spirv-validation.md`.

## v0.20.46 - 2026-10-21

### Changed

- Vulkan batches are now ordered structurally: `Recorder::record_inter_batch_barrier` starts every batch with a compute/transfer memory barrier whose first synchronization scope covers all earlier submissions on the queue, and the pipelined executor no longer waits on the host for in-flight Vulkan batches before recording the next Vulkan op (the old "Invariant E", in both executor loops). The GPU now runs submitted batches while the host records the next. Measured on Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070, 5 runs, per-device bit-stable preference of the not-yet-merged PR #426 applied locally): step 122 ms to 71 ms; with the column-parallel matvec of PR #430 stacked, 62 ms (about 16 tokens/s). CPU-fixture check unchanged (max logit difference 9.9e-5, 0 of 64 greedy tokens differ). Vulkan synchronization validation: 0 hazards with the barrier, 20 with it removed (control) on the real decode. New example `batch_order_probe`. Not tested: more than one queue or device, mixed CUDA and Vulkan graphs.
## v0.20.45 - 2026-10-21

### Changed

- `fuel-vulkan-backend`: new column-parallel f32 GEMV kernel `matvec_cols` (`matvec_cols.glsl`) for `m == 1` matmuls with `n % 4 == 0`, replacing the per-column-workgroup `matvec` for those shapes (the old kernel remains for other N and as `set_matvec_cols(false)`). The old kernel read the row-major weight matrix with neighbouring threads N floats apart; the new one has threads own columns, loads `vec4`s and reduces K in a fixed order. Measured: 1.9x to 2.9x on the Qwen3-0.6B layer shapes and 3.6x to 6.6x on the LM head (up to 218 GB/s, about 85% of nominal) at kernel level, within 2.5e-7 of an f64 reference; on the decode step matvec GPU time per step 82.6 ms to 15.2 ms and GPU time per step 86.5 ms to 20.9 ms; step 122 ms to 91 ms median on a local stack with #429 and #426 (CPU-fixture check: max logit difference 9.2e-5, 0 of 64 greedy tokens differ). Result bits differ from the old kernel (different K reduction order). Example `matvec_probe`. ROADMAP item 24.

## v0.20.44 - 2026-10-21

### Changed

- `fuel-dispatch`: `auto_contiguize` on Vulkan storage now materializes the layout with the existing `strided_copy_signed_*` kernels (`vulkan_dispatch::contiguize_vulkan`, 2/4/8-byte elements) instead of downloading to the host, walking it on the CPU and uploading, which also forced a flush and a wait on the open batch each time (123 round trips and about 150 ms of a Qwen3-0.6B decode step). The host round trip remains as the fallback for other element widths, empty tensors, offsets past 32 bits and storages without a backend handle. Measured on Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070, 5 runs, with the not-yet-merged per-device bit-stable preference of PR #426 applied locally): step 253 ms to 122 ms (2.1x; 4.0 to 8.2 tokens/s); CPU-fixture check unchanged (max logit difference 9.9e-5, 0 of 64 greedy tokens differ). New example `contiguize_vulkan_check` compares the kernel path with the CPU reference byte for byte (21 of 21 layout/width cases identical).

### Added

- Executor host-phase names per work-item kind (`item.<Kind>`) and inside kernel items (`kernel.gather_inputs`, `kernel.alloc_output`, `kernel.execute_compiled`) for `op_profile::PhaseTimer`. ROADMAP item 23 updated.

## v0.20.43 - 2026-10-21

### Changed

- `fuel-dispatch` executor: work items that touch no device (`Op::Const` adoption, metadata-only views, slot views) no longer take part in the chunk-boundary backend-switch logic. A `Const` is always stamped `Cpu`, so every weight sitting between two Vulkan kernels looked like a Vulkan-to-Cpu-to-Vulkan switch: the executor armed `multi_backend`, submitted the open Vulkan batch, and waited for it before the next Vulkan op, about 400 submit-and-wait round trips per decode step. Applies to both executor loops. Measured on Qwen3-0.6B Q4_K_M decode on Vulkan (RTX 4070, 5 runs, with the not-yet-merged per-device bit-stable preference of PR #426 applied locally): step 343 ms to 251 ms (27% less; 2.9 to 4.0 tokens/s); verified against the CPU fixture (max logit difference 9.9e-5, 0 of 64 greedy tokens differ). Graphs that genuinely mix CUDA and Vulkan were not run.

### Added

- `fuel-dispatch`: `compiled::op_profile::PhaseTimer` and `take_phases` (opt-in named host phases; off by default, one relaxed atomic load each), wired into the pipelined executor, the realize bridge and the persistent-decode rebind. `qwen3_vulkan_profile` prints a host-phase table and gains `QWEN3_VERIFY=1` (the M0/M1 CPU-fixture comparison on Vulkan). ROADMAP item 23 updated.

## v0.20.42 - 2026-10-21

### Added

- `fuel-vulkan-backend`: opt-in GPU timing from Vulkan timestamp queries: `VulkanBackend::set_gpu_timing(bool)` (returns `false` if the compute queue family has no timestamp support), `gpu_time_snapshot()` (`(op, dispatches, ns)`, longest first, plus a `BATCH_TOTAL` row) and `reset_gpu_time()`. Off by default; when on, each batch records one timestamp at its start and one after every dispatch plus one query pool per batch. The per-dispatch figure is a serialised view (overlapping dispatches are charged to whichever retires last). Examples: `gpu_time_probe` (cross-check against the host clock) and a per-op GPU table in `qwen3_vulkan_profile`. Measured with them: of a 306 to 334 ms Qwen3-0.6B Q4_K_M decode step on Vulkan the GPU is busy about 86.5 ms and 95% of that is the M = 1 matmul (the measurement used the per-device bit-stable preference of the not-yet-merged PR #426). ROADMAP items 22 and 23 added. `Recorder::record_batch_dispatch` takes the op name.

## v0.20.41 - 2026-10-21

### Added

- `fuel-dispatch`: `compiled::op_profile::{set_trace, take_trace, LaunchRow}`, an opt-in ordered launch trace (op, backend, source and destination storage, bytes, host time). `fuel-vulkan-backend` example `copy_cost_probe` (bare Vulkan copy cost by size). `qwen3_vulkan_profile` now prints a one-step copy anatomy and the planner's transfer estimates. Measured with them (`docs/research/qwen3-vulkan-decode-profile.md`, "Copy anatomy"): a Qwen3-0.6B decode step on Vulkan reads 2.39 GB from the GPU to the host, mostly the model's own f32 weights (197 large copies, about 55% of the step), because the matmuls are stamped to the CPU; none of the 253 matmuls is Q4_K. ROADMAP item 21 updated. No behaviour change.

## v0.20.40 - 2026-10-21

### Added

- `fuel-dispatch`: `compiled::op_profile`, an opt-in (off by default, one relaxed atomic load per launch) per-`(OpKind, backend)` accounting of HOST wall time of kernel launches. It charges enqueue cost for kernels that only enqueue (Vulkan, CUDA), so it is not a device timeline. `fuel-transformers` gains a `vulkan` feature (forwarded by the `fuel` facade, as `fuel/tests/feature_forwarding.rs` requires) and the example `qwen3_vulkan_profile`. Measured with them: a Qwen3-0.6B Q4_K_M decode step on the Vulkan backend is 4,271 ms, 62% `Copy/Vulkan` and 26% CPU `MatMul`; attention is negligible at that context. ROADMAP items 20 (conditional, not worth starting on this evidence) and 21 (the copies and CPU matmuls) record it; details in `docs/research/qwen3-vulkan-decode-profile.md`.

## v0.20.38 - 2026-10-21

### Changed

- `fuel-vulkan-backend` / `fuel-dispatch`: bf16 and f16 split-KV decode attention (ROADMAP item 17, H12), completing the f32 path of 0.20.32/0.20.34. New shaders `flash_attn_{split,combine}_{bf16,f16}` and `VulkanBackend::flash_attn_{bf16,f16}_split_bytes`; the `FlashAttn` bf16/f16 dispatch uses the same `decode_splits` rule as f32 (`sq == 1`, `b*hq <= 16`, `2048 <= sk <= 4096`, 8 splits). Partials stay f32 and the output is narrowed once at the store. Results in that region are NOT bit-identical to the unsplit half kernels (a few outputs differ by one half-ulp; max abs 4.8e-7 bf16, 6.0e-8 f16 in the route check). `flash_attn_split_probe check|latency` takes a dtype; `flash_attn_route_check` covers all three. Per-call speedup measured (1.3-2.2x at `h_q <= 16`, `Sk >= 2048`, one run, includes readback). Qwen3 on Vulkan does NOT reach this route (its builders emit no `FlashAttn` node and the dispatch rejects capacity-K `k_len != sk`; see the research note), so no model-level speedup is claimed.

## v0.20.37 - 2026-10-21

### Added

- Docs only: ROADMAP item 19 records that CI never lints the Metal crates (`fuel-metal-kernels` 10 and `fuel-metal-backend` 2 clippy errors under `--target aarch64-apple-darwin`, measured locally) and the two steps to fix that. No row started.

## v0.20.36 - 2026-10-21

### Fixed

- `fuel-metal-kernels` tests: `cos_strided_random` compared Metal and CPU `cos` after rounding both to 4 decimals, on unseeded `rand::random` inputs, so a value near a rounding boundary failed it at random (macOS CI, 0.7316 vs 0.7317, on an unrelated Dependabot PR). It now draws from a seeded `StdRng` and compares with `fuel_test_support::assert_all_close` (abs 1e-5). The other unseeded draws in the file (the `reduce_*` shuffles, `const_fill`) are seeded too. Fixed-input comparisons against literal constants are unchanged. macOS behaviour is verified by CI only.

### Added

- `fuel-test-support`: `all_close` / `assert_all_close`, a `|got - want| <= abs + rel*|want|` comparison (NaN-safe, length-checked) with unit tests that run on every platform, including the rejection of an off-by-1e-3 value and the acceptance of the pair that flipped the rounded comparison.

## v0.20.35 - 2026-10-21

### Changed

- `fuel-examples` marian-mt: every pin in `examples/marian-mt/python/requirements.txt` moved to the latest PyPI release (certifi 2026.10.19 as in Dependabot #418, plus 20 more; urllib3 was already current). The old file was not installable as written (uv reported `transformers==5.13.1` incompatible with the other pins); the new one installs and `convert_slow_tokenizer.py` runs on Python 3.12.13 and writes working `tokenizer-marian-base-{fr,en}.json` (encode/decode round trip checked). Supersedes #418.

## v0.20.34 - 2026-10-20

### Changed

- `fuel-dispatch`: the f32 Vulkan `FlashAttn` kernel now takes the split-KV path (ROADMAP item 17, H12) for decode steps with `sq == 1`, `b*hq <= 16` and `2048 <= sk <= 4096` (8 splits; heuristic `decode_splits`, read off the measured table, one device). Results in that region differ from the unsplit kernel in the last bits (deterministic; max abs 5.6e-9 against it in the route check). bf16/f16 attention is unchanged. Adds the live-GPU example `fuel-dispatch/examples/flash_attn_route_check.rs`. Model-level speed is NOT measured. Not bit-identical to the unsplit path (4.6e-9 vs an f64 reference), so exact-output comparisons across versions will see a change; the routed shape is rarely hit by real (bf16/f16) decode today, so no end-to-end claim.

## v0.20.33 - 2026-10-20

### Fixed

- Docs only: corrects the H24 n-gram drafter proxy note (`docs/research/ngram-draft-probe.md`), ROADMAP item 17 and the v0.20.30 entry below. The note said the 1.3-accepted-tokens-per-step hypothesis was "met by a wide margin" by comparing 1.3 to tokens per step, which includes the target's own token. Accepted per step is one lower: prose edits 1.7-6.3, code edits 1.1-2.4 (code edit-10% and edit-30% at draft 3 are 1.24 and 1.08, under 1.3), unrelated control 0.2-0.4. Still a ground-truth proxy upper bound, not a real-model result.

## v0.20.32 - 2026-10-20

### Added

- `fuel-vulkan-backend`: `VulkanBackend::flash_attn_f32_split_bytes`, a split-KV decode attention path (ROADMAP item 17, H12). The key range is cut into `splits` chunks that run as separate workgroups (`flash_attn_split_f32`), then `flash_attn_combine_f32` merges the partials in fixed order. Not wired into any route: nothing selects it yet. Results differ from the unsplit kernel in the last bits (the merge reorders float adds); both match an f64 CPU reference to about 6e-8 on the tested cases. Measured on an RTX 4070 Laptop GPU: per-call latency at `h_q = 8`, `Sk = 4096` fell from about 1.03-1.10 ms to 0.55-0.65 ms (1.7-1.9x, readback included); 1.2-1.25x at 32 and 64 heads; no measured cell got slower. End-to-end decode speed was not measured. See `docs/research/split-kv-decode-measurement.md`.

## v0.20.31 - 2026-10-20

### Added

- `fuel-kv-pool`: a content-addressed block index (ROADMAP item 17, H20). `commit_block` registers a FULL block under a caller-computed 128-bit key (`BlockHash`); `lookup_chain` / `splice_cached_chain` find and share the longest cached run of a request's hash chain at any block boundary; `evictable_cached` lists blocks only the index references, least recently used first; `release_cached` drops the index's reference; `chain_block_hash(parent, tokens, extra)` is a convenience (non-cryptographic) chained hash. New `KvAllocError::{BlockNotFull, UnknownCachedBlock}` variants. Mechanism only: what goes in a key, when to commit and what to release are the caller's. Measured on a synthetic multi-turn trace in `docs/research/block-chain-index-measurement.md`: 86.2% of prompt tokens served with no boundary annotations, against 0% for whole-prefix keys stored at request end and a tie with annotated whole-prefix keys.

## v0.20.30 - 2026-10-20

### Added

- `fuel-inference`: `ngram_draft::NgramDrafter` (longest-recent-n-gram "prompt lookup" drafting, no second model) and `one_hot_logprobs` (the point-mass draft distribution the existing `speculative::verify_draft` needs). Policy-layer, additive, not yet wired into a decode loop. A proxy measurement (ground-truth target, so an upper bound; see the v0.20.33 correction of its hypothesis reading) is in `docs/research/ngram-draft-probe.md` with the `fuel-examples` `ngram_draft_probe` example that produced it (adds `fuel-inference` as a dependency of `fuel-examples`). ROADMAP item 17, H24.

## v0.20.29 - 2026-10-20

### Added

- Docs only: ROADMAP item 18 records that Judge profiles on a machine whose discrete GPU swings between a slow and a fast mode (2-3x, unrelated to measurement order) are not comparable run to run, with the evidence and four candidate fixes (none started).

## v0.20.27 - 2026-10-20

### Fixed

- `fuel-graph`: `NF4_MATMUL`, `AWQ_MATMUL` and `CAUSAL_CONV1D` are now `BackwardKind::Decompose` (they were `NotDifferentiable`, so any `backward()` through them panicked with "no backward arm wired yet"). Autograd lowers them through their total `decompose`; the quantized weights stay constants, so the activation gradient (what QLoRA-style fine-tuning and Mamba training need) is defined. Finite-difference tests in `fuel-tensor` were red on `main` and are green (NF4 and AWQ activation gradient; causal conv1d input, weight and bias gradients, with and without SiLU). PM ruling 2026-10-20; the registry docs that recorded `NotDifferentiable` now say what changed and why. `QMATMUL` and `PAGED_ATTN` are unchanged.

## v0.20.26 - 2026-10-20

### Fixed

- `fuel-graph`: `NodeHandle::backward` now lowers EVERY fused op whose registry entry declares `BackwardKind::Decompose` (previously a hard-coded pair of SSM ids). `FusedSoftmaxCrossEntropy` declared `Decompose` but panicked with "no backward arm wired yet" on any `backward()`, including through `fuel_training::loss::fused_softmax_cross_entropy`; it now differentiates (checked against a finite difference). A pinned-set test makes adding or flipping a `Decompose` op deliberate. ROADMAP item 17, H11.

## v0.20.25 - 2026-10-20

### Fixed

- Docs: withdrew the claim in `docs/research/judge-measurement-notes.md` (0.20.24) that measuring the CPU class before the Vulkan classes biases the Judge. Seven interleaved runs show no order effect; the discrete GPU's readings are instead bimodal from run to run (2-3x), unrelated to order. The notes, ROADMAP item 17 H15 text and the 0.20.24 entry were rewritten.

## v0.20.24 - 2026-10-20

### Added

- Docs/tooling only: `docs/research/judge-measurement-notes.md` records the Judge's own noise floor (84-87% winner agreement between identical runs), that the proposed early-stop does not cut wall time (timed iterations are ~12% of it); `scripts/judge_compare.py` compares two Judge reports. No library code change.

## v0.20.23 - 2026-10-20

### Added

- `fuel-kv-pool`: `KvBudget`, `KvGeometry::fit_to_budget` / `block_bytes`, `non_kv_resident_bytes` and `KvSizingError` — size a pool to the most whole blocks a device budget allows instead of guessing `num_blocks` (ROADMAP item 17, H19). `fuel-tensor`: `kv_block_pool_device::fit_geometry_from_residency` feeds it from a `ResidencyPlanner` report of the decode graph built with a small probe pool. Output bytes only: backend workspace is not counted (H8), so keep `utilization` below 1.

## v0.20.22 - 2026-10-20

### Fixed

- `fuel-tensor` NF4 loader (`load_nf4_layer`): **real bitsandbytes checkpoints now load correctly.** (1) Double-quantized NF4 (`bnb_4bit_use_double_quant=True`; U8 `absmax` plus `nested_absmax`, `nested_quant_map`, `nested_blocksize`, `nested_offset`) is decoded at load by the new `dequantize_nested_absmax` instead of being refused. (2) bitsandbytes packs the even-k code in the UPPER nibble while Fuel's fused NF4 op reads the LOWER one; the loader now swaps nibbles, so single-level NF4 checkpoints, which previously dequantized to garbage (relative RMS error 1.42 against the original weights), now land at 0.09. `nf4_from_bytes` still takes bytes in Fuel's order. `BnbQuantState` gains a `nested` field. FP4 remains refused (it needs its own codebook). Verified against a 16-row real excerpt of `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` checked against the original `Qwen/Qwen3-0.6B` weights; see `fuel-tensor/tests/fixtures/bnb_double_quant/PROVENANCE.md`.

## v0.20.21 - 2026-10-20

### Fixed

- `fuel-graph`: backward through `Op::GeluTanh` and `Op::GeluTanhInplace` no longer panics ("inference-only"); the gradient `0.5(1+t) + 0.5x(1-t²)·c(1+3kx²)` is built from existing primitives and checked against finite differences in `fuel-tensor` (with a retained sabotage sibling). Found by the 2026-10-19 library harvest (ROADMAP item 17).

## v0.20.20 - 2026-10-19

### Changed

- Docs only: ROADMAP items 16 (Strata-derived experiments) and 17 (ideas harvested from 23 ML libraries), none started, with evidence in `docs/research/strata-ideas.md` and `docs/research/ml-library-harvest.md`. No code change.

## v0.20.19 - 2026-10-19

### Changed

- CI: new `cuda-metal-compile-check.yml` (self-hosted Windows runner, push-to-main + workflow_dispatch only, no secrets) that `cargo check --all-targets` the cuda/jit configs hosted runners cannot build. Metal and Accelerate remain unverified there.

## v0.20.18 - 2026-10-19

### Changed

- Dead-code retirement: `allow(dead_code)` removed from fuel-vulkan-backend (`SubmittedBatch` lifetime anchors are now `_`-named), fuel-model-llama (decode helpers gate on `cuda`/test) and the musicgen, yolo-v8 and dp_diff examples (unused `KP_CONNECTIONS` and `print_breakdown` deleted). New `fuel-ir/tests/suppression_ratchet.rs` fails on any new `allow(dead_code)` not in its reasoned list and holds `#[ignore]` to a ceiling of 500.

## v0.20.17 - 2026-10-18

### Changed

- Dead-code retirement (cpu-backend, tensor, ir, graph, transformers): 17 `allow(dead_code)` removed. Deleted unused code: `Device::{rand_uniform,rand_normal,zeros}*` (crate-private, superseded by GAP-023), `FusedOpRegistry::by_pattern_hash`, the cpu-backend `conv2d_direct`/`Conv2dImpl` selector (behaviour unchanged: tiled im2col was already the only reachable default), `f64_to_f32`/`f32_to_f64`. `fuel-cpu-backend/src/mkl.rs` module-wide allow removed. `AttnRecompute` keeps one documented allow (fields read only by tests).

## v0.20.16 - 2026-10-18

### Changed

- fuel-dispatch: all 41 `allow(dead_code)` retired. `jit_ingest`/`jit_ingest_probe` and their `fkc::verify` re-exports now compile only under `cuda` or `jit`+test; removed never-read `DiffOutcome.max_ulp` and `StreamingPick.lookup` (public `realize_with_optimized_picking*` signatures unchanged); `kiss_corpus` is test-only. No behaviour change.

## v0.20.15 - 2026-10-18

### Changed

- GGUF (GAP-211 C): new `GgmlDType::Tq1_0`/`Tq2_0`/`Mxfp4`/`Nvfp4` (ggml codes 34, 35, 39, 40) with CPU dequantization (`fuel_quantized::tq_mx_types`, MIT notice in `THIRD-PARTY-NOTICES.md`). Dequantization compared bit-for-bit with llama.cpp compiled C on random blocks. DECODE-ONLY like the grid-table IQ types: quantizing to them is a typed error, CUDA/Metal matmul decline them. New FDX_GGML_* codes mirror the ggml numbers. Codes 41 and 42 (Q1_0, Q2_0) stay unsupported and are still reported by name.

## v0.20.14 - 2026-10-18

### Changed

- GGUF (GAP-211 B2): new `GgmlDType::Iq2Xxs`/`Iq2Xs`/`Iq2S`/`Iq3Xxs`/`Iq3S`/`Iq1S`/`Iq1M` (ggml codes 16, 17, 22, 18, 21, 19, 29) with CPU dequantization (`fuel_quantized::iq_grid_types`; lookup tables generated from llama.cpp `ggml-common.h` @9d57ce456c by `scripts/gen_iq_grids.py`, MIT notice in `THIRD-PARTY-NOTICES.md`). Dequantization compared bit-for-bit with llama.cpp compiled C on random blocks. DECODE-ONLY: quantizing to them is a typed error (`GgmlDType::check_quantize`); CUDA/Metal matmul decline them. New FDX_GGML_* codes mirror the ggml numbers.

## v0.20.13 - 2026-10-17

### Changed

- GGUF (GAP-211 B1): new `GgmlDType::Iq4Nl` (ggml code 20) and `Iq4Xs` (23) with CPU dequantization (`fuel_quantized::iq4`, verified against llama.cpp `ggml-common.h`/`ggml-quants.c` at 9d57ce456c; MIT notice in the module), so IQ4_NL/IQ4_XS GGUFs load. FDX gains `FDX_GGML_IQ4_NL`=20 and `FDX_GGML_IQ4_XS`=23. The quantizer is a simple nearest-codebook one, not llama.cpp's scale search. CUDA matmul (MMVQ) and Metal matmul decline these types; other IQ types are still reported by name.

## v0.20.12 - 2026-10-17

### Changed

- GGUF (GAP-211, structural half): an unknown ggml type code (every IQ*/TQ* code, F64, the integer codes) no longer aborts `Content::read`/`Content::open`; the tensor is recorded in the new `Content::unsupported_tensors` (name -> raw code) and loading it fails with an error naming the tensor and the code. IQ dequantization is still open.

## v0.20.11 - 2026-10-17

### Changed

- Test infrastructure: the Qwen3 yardstick fixture regenerator and speed harness stop being `#[ignore]`d tests and become `examples/qwen3_yardstick_tool.rs` (new `fuel-transformers` feature `dev-tools`; shared machinery in `fuel_transformers::dev_tools::qwen3_yardstick`, which the yardstick tests now import). #[ignore] retirement step 2b.

## v0.20.10 - 2026-10-17

### Changed

- Lint policy: all 256 per-item `too_many_arguments` attributes removed (242 `#[allow]`, 14 `#[expect]`); `clippy.toml` threshold 10 -> 22, the measured kernel-dispatch maximum (compiler max 20 in CI scope; Metal `call_sdpa_full` 22 hand-counted), with the method and numbers in the file. ROADMAP item 14 row (e). PM ruling 2026-10-17.

## v0.20.8 - 2026-10-17

### Changed

- CI: every `cargo check`/`cargo test`/`cargo clippy` step in `rust-ci.yml` now passes `--locked` (24 invocations; SUP-001), so a build can no longer resolve dependencies differently from the tracked `Cargo.lock`. The two `cargo metadata --no-deps` calls are left as they are (no resolution to lock).

## v0.20.7 - 2026-10-16

### Changed

- Dependencies: tokio 1.53.2 -> 1.53.3 (lock only).

## v0.20.6 - 2026-10-16

### Changed

- Dependencies: adopt the baracuda family at 0.0.1-alpha.116 (latest published; all 18 workspace pins, 21 locked crates; transitive unpopped-vocab 0.14.4 -> 0.20.1). `baracuda-cuda-emit` stays on its own 0.11 line. Verified: `cargo check --all-targets` of fuel-dispatch (cuda, jit) + fuel-cuda-backend, 0 errors; live GPU suite NOT re-run.

## v0.20.5 - 2026-10-16

### Changed

- Docs: ROADMAP item 14 (#[ignore] and #[allow(dead_code)] retirement, self-hosted GPU runner).

## v0.20.4 - 2026-10-16

### Changed

- Test infrastructure: new `Hub` hardware family (`FUEL_REQUIRE_HUB`, Permissive by default) with `fuel_test_support::hub`; the three timm `from_hub_smoke_*` tests and `fuel-datasets` `test_dataset` run when the checkpoint/network exists and otherwise declare a loud `SKIP[hub]`; seven empty `#[ignore]`d `from_hub_smoke_*` tests removed (#[ignore] retirement step 2).

## v0.20.3 - 2026-10-16

### Changed

- fuel-dispatch: the ledger seeders (cpu/cuda/vulkan) and the two GAP-228 contract tools move from #[ignore]d tests to a fuel-dev-tools binary behind the non-default, #[doc(hidden)], semver-exempt dev-tools feature (CI now builds it). Removed the ignored gap_hedges regenerate_allowlist: it erased the 16 hand-written reason columns of the committed allowlist, and the gap-hedge gate already fails on both new and stale keys. #[ignore] retirement, step 3.

## v0.20.2 - 2026-10-16

### Changed

- The six gap315 measurement probes move from ignored tests to examples (cargo run -p <crate> --example gap315_*), and their outcome enums drop six allow(dead_code). #[ignore] retirement, step 4.

## v0.20.1 - 2026-10-16

### Changed

- fuel-dispatch: candidate admission verifies on every admission probe (seeded fill + NaN/inf special values), GAP-236 increment 2; identical NaN/inf now agree under MaxAbsolute/MaxRelative in verify_precision_bound.

## v0.20.0 - 2026-10-16

### Changed

- feat(fuel-dispatch)!: structure_key deriver sk5 -> sk6 (KISS #588): GemCell gains scale_dtype (trailing /q<sdt>), sk5_dtype_token renamed sk6_dtype_token (Breaking)

## v0.19.12 - 2026-10-15

### Changed

- deps: rand 0.10 and rand_distr 0.6; bf16/f16/F8E4M3 random fills sample f32 then convert (half/float8 implement SampleUniform for rand 0.9 only).

## v0.19.11 - 2026-10-15

### Changed

- ci: actions/checkout v7.0.1 and actions/setup-python v7.0.0 (pinned SHAs); repoint 45 stale `fuel-core::<module>` comment paths to `fuel-tensor` (comment-only).

## v0.19.10 - 2026-10-15

### Changed

- docs: ROADMAP 13(c) extensible cost dimensions recorded as deferred (PM ruling).

## v0.19.9 - 2026-10-15

### Changed

- fuel-tensor: strict reproducibility mode (`fuel_tensor::reproducibility`); the realize path now threads a bit-stable floor into the planner when enabled (ROADMAP 13(b)).

## v0.19.8 - 2026-10-15

### Changed

- coderipper triage: `fuel-inference` tests assert discarded found-flags; deliberate `StepReport` discard named.

## v0.19.7 - 2026-10-15

### Changed

- Re-vendored KISS `structure_key_derivation_vectors.json` (36 vectors, blob 697aa543); Fuel's sk5 deriver passes all, incl. `[8,0]`.

## v0.19.6 - 2026-10-15

### Changed

- GAP-326 closed (PR 3/3): decoder rank-3 guards routed through `dims3()`, `--gap326-gate` runs in CI, registry row deleted.

## v0.19.5 - 2026-10-15

### Changed

- GAP-326 PR 2/3: vision rank-4 and channel input guards routed through `input_guard::image_nchw`.

## v0.19.4 - 2026-10-14

### Changed

- Workspace dev-dependencies are path-only; CI check for versioned ones (publish ordering).

## v0.19.3 - 2026-10-14

### Changed

- CI: `cargo metadata --locked` step fails a stale tracked `Cargo.lock`.

## v0.19.2 - 2026-10-14

### Changed

- KISS `ops-int-wrap` (440 integer cells) conformance through the CPU binary op, GAP-356 filed; tracked `Cargo.lock` regenerated (was 0.18.7 + fuel-core).

## v0.19.1 - 2026-10-14

### Changed

- CI/hygiene (CodeRipper triage SUP-008, WSP-001, DOC-009): every GitHub Action pinned to a full commit SHA at the ref the workflows already named (checkout/setup-python v6, trufflehog main), top-level `permissions: contents: read`, `.github/CODEOWNERS`, `GLOSSARY.md`. No behaviour change.

## v0.19.0 - 2026-10-14

### Changed

- BREAKING: `fuel-core` is dissolved and deleted (GAP-348). The `fuel` facade now re-exports the former `fuel-core` surface by explicit name from the crates that own each item (`fuel-tensor`, `fuel-ir`, `fuel-hardware`, `fuel-dispatch`, `fuel-backend-contract`, `fuel-cpu-backend`), and forwards the ten backend features to `fuel-tensor` 1:1. A dependent that named `fuel-core` must name `fuel` (or the owning crate); `fuel::` paths are unchanged. The 13 remaining gated integration tests moved to `fuel-tensor/tests/` earlier (0.18.15); the six unreferenced torch/numpy fixture files under `fuel-core/tests/` are deleted. CI: the vulkan-gated compile step now names `fuel-tensor`. docs: architecture 02-layers status, decisions-log entry, README install snippet.

## v0.18.15 - 2026-10-14

### Changed

- Tests moved (GAP-348 c, batch 2): the 13 feature-gated integration tests under `fuel-core/tests/` (CUDA, Vulkan, aocl, mkl/onemkl) now live in `fuel-tensor/tests/` with `fuel_core::` rewritten to the real crates. Run on an RTX 4070 before the move was rebased: 7 CUDA files 19 passed, vulkan and cuda+vulkan files and the overlap bench passed; the 3 aocl/onemkl files were compile-checked only. GAP-358 filed (fuel-transformers model methods over Codacy complexity limits).

## v0.18.14 - 2026-10-14

### Changed

- Repointed `fuel_core::` to fuel-ir / fuel-tensor / fuel-loaders in fuel-transformers (GAP-348 step 3); manifest no longer depends on fuel-core.

## v0.18.13 - 2026-10-14

### Changed

- Repointed `fuel_core::` to fuel-ir / fuel-tensor in fuel-nn (GAP-348 step 3); registry: GAP-357 filed (phi loader complexity), GAP-305 ownership and KISS-side facts recorded. GAP-355 closed and its row deleted (a struck row cannot carry an owner and the owner-less ceiling only goes down): the quiet-NaN fix for the remaining direct-libm ops landed in fuel#360, and the macOS CI legs (`Check` and `Test Suite`, macOS-latest) were green on fuel#360 and on fuel#361 head 9659d4a0, the instrument the row named.

## v0.18.12 - 2026-10-14

### Changed

- Repointed `fuel_core::` to the real crates in fuel-model-llama, fuel-model-phi, fuel-datasets and fuel-posttrain (GAP-348 step 3, batch A); their manifests now depend on fuel-tensor / fuel-ir instead of fuel-core.

## v0.18.11 - 2026-10-14

### Changed

- ops-transcendental-nan re-vendored at KISS ff9f52f5 (13 vectors, +tcId 13 f64 log of a signalling NaN); x86: 199 vectors, 163 pass, 0 fail, 36 not exercised. No library change.

## v0.18.10 - 2026-10-14

### Changed

- CPU backend quiets a signalling NaN operand for Erf/Floor/Ceil/Round/Sqrt/Pow (and the dyn_impl paths), as KISS-OPS-6.16 requires; GAP-355.

## v0.18.9 - 2026-10-14

### Changed

- sk5 deriver now declines (typed `DeriveDecline`) a collapsed reduction output and an out-of-range reduced axis, as KISS requires; derivation vectors 28 pass + 5 not-expressible (canonicalized 29 + 4). GAP-354.

## v0.18.8 - 2026-10-14

### Changed

- KISS derivation vectors (33, re-vendored at KISS ae16d2a7) run through the sk5 deriver in fuel-dispatch tests; GAP-354 filed. No library change.

## v0.18.7 - 2026-10-14

### Changed

- Tests moved (GAP-348 c, batch 1): the 16 CPU-only, un-gated integration tests under `fuel-core/tests/` now live in `fuel-tensor/tests/`
  with `fuel_core::` rewritten to the real crates; `fuel-core` drops its now-unused `fuel-conv` dev-dependency. 47 passed + 2 ignored in the
  new location, the same counts as before. No library change.

## v0.18.6 - 2026-10-14

### Changed

- Docs only: ROADMAP item 6 and the contraction-tuple note name KISS's `MathFidelity` (not `MathPrecision`); the GAP-349 row
  records what KISS-CLASSIFY-6.1-0001/-0013 say about reserved `f8e6m2`; `docs/outreach/kiss-conformance-and-divergences.md` gets a
  dated staleness banner; registry rows GAP-352 (8-bit float NaN behaviour unverified) and GAP-353 (no `copysign` op) are filed.

## v0.18.5 - 2026-10-14

### Fixed

- CPU `exp`/`log`/`sin`/`cos`/`tanh` (`fuel-cpu-backend` chassis and the `dyn_impl` path) now return a QUIET NaN for a
  signalling-NaN operand. They called `libm` directly, and Apple's `logf` returns `log(sNaN)` as the signalling
  `7F800001` unchanged (found by the new KISS NaN evaluator on the macOS CI leg; x86 libm already quieted). A
  NaN result has its quiet bit set; payload and every non-NaN value are untouched.

### Changed

- Tests, fixtures and docs: the KISS NaN-operand / minmax-NaN / rounding vectors (`ops-narrow-move-nan`, `ops-narrow-select-nan`,
  `ops-transcendental-nan`, `ops-minmax-nan`, `ops-rounding`, KISS `0af5d3b6`) are run through the lazy `Tensor` on CPU by
  `fuel-tensor/tests/kiss_nan_conformance.rs` (198 vectors: 162 pass, 0 fail, 36 not exercised: 8-bit floats, `copysign`).
  The f32/f64 prop-vs-ieee tripwire is replaced by a positive assertion; a `kiss_clause_ledger` row is added for
  KISS-CONFORM-6.8-0010; the `trunc` doc no longer says no KISS vector checks it.

## v0.18.4 - 2026-10-14

### Changed

- Lint-only: `cargo clippy -p fuel-dispatch --features jit --all-targets -- -D warnings` is green again. 17 items in
  `jit_ingest.rs`/`jit_ingest_probe.rs` that are dead under `--features jit` without `cuda` take the module's existing
  `#[cfg_attr(not(feature = "cuda"), allow(dead_code))]` pattern, and the minmax cell map in `kiss_corpus` tests gets a
  type alias for `clippy::type_complexity`. No behaviour change.

## v0.18.3 - 2026-10-14

### Changed

- Vendors the KISS NaN-operand conformance vectors (`ops-narrow-move-nan`, `ops-narrow-select-nan`,
  `ops-transcendental-nan`) and the 122-op `op_manifest.json` at KISS `5b28bf51`; `kiss_corpus` loads them and its
  prop-vs-ieee minmax tripwire is replaced (8 discriminating cells, narrow dtypes only; f32/f64 still blind). Tests and
  fixtures only, no runtime change.

## v0.18.2 - 2026-10-14

### Changed

- Manifest fixes so `cargo publish --workspace` can package: `fuel-kiss-ref-backend` gains license/repository and
  versioned path deps (`fuel-dispatch`'s optional dep on it too); `fuel-training` and `fuel-inference` gain the README.md
  their manifests already named. No code change.

## v0.18.1 - 2026-10-14

### Changed

- `extern crate intel_mkl_src` / `accelerate_src` (the `mkl`/`accelerate` link glue) move from `fuel-core` to
  `fuel-cpu-backend`, beside the `extern "C"` FFI they serve; `fuel-core` drops its two optional `-src` deps and its
  features still forward. No public API change. GAP-348 (b); the GAP-348 row and ROADMAP item 2 now carry the plan.

## v0.18.0 - 2026-10-13

### Changed

- **Breaking:** the `fuel-compression` crate is renamed `fuel-posttrain` (directory, package name, workspace
  entry). The old name is owned on crates.io by an unrelated project, so it could never publish. CireSnave
  ruled "go with fuel-posttrain for now" (2026-10-04). Code is unchanged; the crate was never published and no
  other workspace crate depended on it. Version allocated by the PM (0.18.0, pre-1.0 breaking = second number).

## v0.17.3 - 2026-10-12

### Documentation

- Docs only, no code change: the remaining stale `U8` mask wording left after GAP-168(c) made the
  comparison output, the Where condition and the MaskedFill mask `Bool` is corrected in
  `cuda/indexing.fkc.md`, `dispatch/elementwise-binary.fkc.md` (comparison family and Where) and
  `cpu/shape-ops.fkc.md` (masked_fill). Prose, blurbs and a binding-key note only; each block's
  machine-readable `dtype_rule`/`dtypes` already said `Bool`, and `blurb` is not an input to
  `kernel_revision_hash`.

## v0.17.2 - 2026-10-11

### Documentation

- Docs only, no code change: `docs/gaps.md` GAP-351 records why dependabot #335 (`rand` 0.9 -> 0.10)
  cannot merge. `rand_distr` is left at 0.5.1 (0.6.0 exists), and `half` 2.7.1 / `float8` 0.7.0 implement
  sampling only against `rand` 0.9 / `rand_distr` 0.5, so `bf16`/`f16`/`F8E4M3` are not samplable under 0.10.

## v0.17.1 - 2026-10-11

### Fixed

- Tests only, no kernel change: the three Vulkan `masked_fill` live tests and the CUDA
  indexing registration test keyed a `U8` mask after GAP-168(c) made the MaskedFill mask
  `Bool`, so they looked up a binding that does not exist and read as a missing kernel
  registration. Stale `U8` mask prose in the Vulkan select and CUDA indexing contracts
  corrected.

## v0.17.0 - 2026-10-11

### Breaking

- `fuel-quantized`: `GgmlType` gains a `bytemuck::Pod` supertrait, so a downstream
  `impl GgmlType` for a non-`Pod` type no longer compiles (all 15 in-tree implementors are
  `Pod`). The 12 `Block*` structs derive `Pod` + `Zeroable` and gain `Copy`.

### Added

- `fuel_quantized::{blocks_as_bytes, blocks_from_bytes_cow}`: safe block/byte views.

### Fixed

- `fuel-vulkan-backend`: `upload_params` / `as_bytes` no longer expose uninitialized padding
  bytes of a param struct (`T: NoUninit`; the 90 param structs derive it, compiler-verified
  padding-free); `download_slice` is `T: Pod`.
- `fuel-model-phi`: the k-quant dequant cast no longer assumes a tensor sub-slice of the mmap
  is block-aligned.

### Changed

- Hand-written `unsafe` byte casts in `fuel-quantized`, `fuel-cpu-backend`, `fuel-cuda-backend`,
  `fuel-nn` and `fuel-transformers` are checked `bytemuck` / `blocks_*` calls.

## v0.16.1 - 2026-10-11

### Fixed

- `fuel-tensor` / `fuel-core`: the `cudnn` cfg compiles again. Removed two re-exports of
  `cuda_backend::cudnn` (retired 2026-05-25) and five `?` in `()`-returning `cuda_executor_*`
  tests. No public API change in any default build; no CI job compiles this cfg (#343).

## v0.16.0 - 2026-10-11

### Breaking

- `fuel-dispatch` (optional `telemetry` feature): the independent `structure_key` deriver
  (`telemetry::structure_key_derive`) now derives KISS **sk5**. `FuelOpCategory` and
  `derive_structure_key_token_with_acc_mp` are removed, and `derive_structure_key_token` takes
  `(&DeclaredFacts, &[CellOperand], target, Option<AccMp>)`. The cell class is derived from
  declared facts (M/N/K roles, index slot, reduced set), not chosen by the caller. New:
  `CellClass`, `DeclaredFacts`, `CellOperand`, `OperandRole`, `DequantForm`, `derive_cell_class`,
  `sk5_dtype_token`.

### Changed

- deps: `kiss-ref-core` / `kiss-ops-vocab` / `kiss-classify-vocab` 0.3 -> 0.4.
- `f8e6m2` is declined by the deriver in every keyed dtype position (reserved at sk5, KISS #517);
  `fuel-ir`'s dtype table is unchanged (GAP-349).
- Vendored KISS corpus: `structure_key_vectors.json` + `dtype_manifest.json` at KISS `5b28bf51`
  (per-file pins in `fuel-dispatch/fixtures/kiss-corpus/PROVENANCE.md`).

## v0.15.7 - 2026-10-11

### Changed

- deps: full `cargo update` lock refresh: baracuda-* alpha.86 (alpha.81 to alpha.86 across the
  family), 126 lock entries updated and 11 added transitively (sha2 0.11 / digest 0.11 stack).
  Lock-only; no manifest dependency or source change. `baracuda-cuda-emit` stays on 0.11.x
  (0.14.3 is outside the workspace `^0.11` requirement).

## v0.15.6 - 2026-10-11

### Changed

- deps: tokio 1.53.2 and baracuda-cudnn-sys / baracuda-cudnn / baracuda-curand-sys alpha.84
  (lock-only; supersedes #336 to #339). No manifest dependency or source change.

## v0.15.5 - 2026-10-09

### Fixed

- docs(gaps): close GAP-048 (KISS-Ops §6.15 fmax_ieee/fmin_ieee/rem_trunc) and
  GAP-300 (`trunc` floor-op conformance) — both rows read OPEN/NOT FIXED but
  the fix had already landed 2026-09-06 in #137 (`80def2467`); the rows were
  never flipped. Re-verified at `36302fe5`: `cargo test -p fuel-tensor --lib --
  fmax_fmin_ieee_suppress_nan_where_prop_propagates
  rem_trunc_diverges_from_floored_rem_on_opposite_signs
  trunc_edges_signed_zero_nan_inf_bitwise` — 3 passed, 0 failed. No code
  change; registry-currency only.
- also: rustls 0.23.45 lock bump #330, fsspec pin #329 (lane-merged before the
  PM-gate rule took effect; reviewed after the fact as harmless, no version
  bump needed at the time — riding this entry per HANDOFF).

## v0.15.4 - 2026-10-09

### Changed

- perf(fuel-dispatch,fuel-tensor): cache `order_for`'s dispatch order across
  decode-session realize calls — the third per-token recompute flagged in
  `docs/design/incremental-consumer-index.md` §5 (`extract_runs_multi` +
  `non_chosen_arm_nodes`, ~24% of decode-step time per the v0.15.3
  measurement). `DecodeSession`/`PagedDecodeSession` now hold a
  `OnceLock<Vec<NodeId>>` populated once per session and reused while the
  graph structure, roots, and `OptimizedGraph` generation are unchanged
  (proven via `dispatch_order_is_stable_across_repeated_calls_with_no_mutation`).
  A branched graph with a real runtime selector never populates the cache —
  it routes through the existing `OrderSource::Streaming` path instead
  (proven via `cached_env_never_caches_a_branched_graph_with_a_real_selector`).
  Live verification (Qwen3-0.6B-Q4_K_M, CUDA): steady-state decode 5.01
  tok/s; order cache hit on 59/61 realize calls (96.7%), with the 2 misses
  a legitimate re-derivation at a topology-change boundary; `compiler_work`
  dropped ~41.5x on cache-hit steps vs cache-miss steps.

## v0.15.3 - 2026-10-09

### Changed

- docs(design): revised `docs/design/incremental-consumer-index.md`'s
  scope — measurement after fuel#326 found a THIRD per-token recompute
  (`order_for`'s `extract_runs_multi`/`non_chosen_arm_nodes`, ~24% of
  decode-step time, now the single largest named sub-cost) that the
  consumer/dependents index does NOT fix (different structure needed:
  a run/branch-arm partition, not a reverse-dependency index). Tracked
  as its own, separately-scoped fix track (§5), not folded into the
  consumer-index migration. Also records fuel#331 (differential harness)
  as landed.

## v0.15.2 - 2026-10-09

### Added

- test(fuel-graph): differential safety-analysis harness — step 1 of the
  staged incremental-consumer-index redesign
  (`docs/design/incremental-consumer-index.md` §4). Runs
  `insert_safety_copies`/`derive_ordering` against a corpus of
  representative graph shapes and asserts the result is structurally
  byte-identical whichever side of the comparison it's called from; the
  "new" side is a step-2 placeholder for now (calls the same old pass on
  an independently-built graph instance), so this PR validates the
  comparison machinery and corpus determinism, ready for step 2 to drop
  in the real incremental logic without touching this harness again.

## v0.15.1 - 2026-10-09

### Modified

- perf(fuel-graph): removed two independent per-decode-token O(n²) costs in
  `insert_safety_copies` and `derive_ordering` (`collect_alias_set`) — both
  re-derived their state from scratch, over the full per-token graph, on
  every `realize_inner` call, including the "plan-once" persistent-decode
  fast path. Measured ~2.7–3x steady-state decode throughput on an RTX
  4070 (Qwen3-0.6B, Q4_K_M), going from 1.81–2.03 tok/s to 5.36 tok/s; the
  two costs' combined share of per-token wall time fell from ~64% to ~36%.
  See fuel#326.
- The `alias_groups` replacement for `collect_alias_set` computes the full
  symmetric alias-equivalence partition rather than the old function's
  one-sided (forward-from-query-root-only) walk; wherever the two could
  disagree, the new version is strictly more conservative (more copies/
  pins, never a missed one). Tracked as fuel#327.

## v0.3.1 - Unreleased

### Added

### Modified

## v0.3.0 - 2023-10-01

### Added

- Added the Mistral 7b v0.1 model
  [983](https://github.com/huggingface/candle/pull/983).
- Quantized version of the Mistral model
  [1009](https://github.com/huggingface/candle/pull/1009).
- Add the gelu-erf op and activation function
  [969](https://github.com/huggingface/candle/pull/969).
- Add the mixformer/phi-v1.5 model
  [930](https://github.com/huggingface/candle/pull/930).
- Add the sclice-scatter op
  [927](https://github.com/huggingface/candle/pull/927).
- Add the Wuerstchen diffusion model
  [911](https://github.com/huggingface/candle/pull/911).

### Modified

- Support for simd128 intrinsics in some quantized vecdots
  [982](https://github.com/huggingface/candle/pull/982).
- Optimize the index-select cuda kernel
  [976](https://github.com/huggingface/candle/pull/976).
- Self-contained safetensor wrappers
  [946](https://github.com/huggingface/candle/pull/946).

## v0.2.2 - 2023-09-18

### Added
- Support for `top_p` sampling
  [819](https://github.com/huggingface/candle/pull/819).
- T5 model including decoding
  [864](https://github.com/huggingface/candle/pull/864).
- 1-d upsampling
  [839](https://github.com/huggingface/candle/pull/839).

### Modified
- Bugfix for conv2d
  [820](https://github.com/huggingface/candle/pull/820).
- Support tensor based indexing using `.i`
  [842](https://github.com/huggingface/candle/pull/842).

## v0.2.1 - 2023-09-11

### Added
- Add some RNNs (GRU and LSTM) in `candle-nn`
  [674](https://github.com/huggingface/candle/pull/674),
  [688](https://github.com/huggingface/candle/pull/688).
- gguf v2 support
  [725](https://github.com/huggingface/candle/pull/725).
- Quantized llama example in Python using the pyo3 api
  [716](https://github.com/huggingface/candle/pull/716).
- `candle-nn` layer for conv2d-transposed
  [760](https://github.com/huggingface/candle/pull/760).
- Add the Segment-Anything Model (SAM) as an example
  [773](https://github.com/huggingface/candle/pull/773).
- TinyViT backbone for the segment anything example
  [787](https://github.com/huggingface/candle/pull/787).
- Shape with holes support
  [770](https://github.com/huggingface/candle/pull/770).

### Modified
- Dilations are now supported in conv-transpose2d.
  [671](https://github.com/huggingface/candle/pull/671).
- Interactive mode for the quantized model
  [690](https://github.com/huggingface/candle/pull/690).
- Faster softmax operation
  [747](https://github.com/huggingface/candle/pull/747).
- Faster convolution operations on CPU and CUDA via im2col
  [802](https://github.com/huggingface/candle/pull/802).
- Moving some models to a more central location
  [796](https://github.com/huggingface/candle/pull/796).

## v0.2.0 - 2023-08-30

### Added
- Add the powf op
  [664](https://github.com/huggingface/candle/pull/664).
- Stable Diffusion XL support
  [647](https://github.com/huggingface/candle/pull/647).
- Add the conv-transpose2d op
  [635](https://github.com/huggingface/candle/pull/635).
- Refactor the VarBuilder api
  [627](https://github.com/huggingface/candle/pull/627).
- Add some quantization command
  [625](https://github.com/huggingface/candle/pull/625).
- Support more quantized types, e.g. Q2K, Q4K, Q5K...
  [586](https://github.com/huggingface/candle/pull/586).
- Add pose estimation to the yolo example
  [589](https://github.com/huggingface/candle/pull/589).
- Api to write GGUF files
  [585](https://github.com/huggingface/candle/pull/585).
- Support more quantization types
  [580](https://github.com/huggingface/candle/pull/580).
- Add EfficientNet as an example Computer Vision model
  [572](https://github.com/huggingface/candle/pull/572).
- Add a group parameter to convolutions
  [566](https://github.com/huggingface/candle/pull/566).
- New dtype: int64
  [563](https://github.com/huggingface/candle/pull/563).
- Handling of the GGUF file format.
  [559](https://github.com/huggingface/candle/pull/559).

## v0.1.2 - 2023-08-21
