# Row 180: run only the selected experts

Status: steps 1 to 3 done on the CPU, checked on tiny models only. Step 4 done:
the three Vulkan kernels agree with a host reference on random weights (one
Vulkan device). Step 5 not started. A tiny synthetic model decodes with its KV
pool on a Vulkan device and matches the CPU full forward. The `IndexedMatMul`
bindings now claim a measured accuracy bound (1e-4), so default placement can
put the stacked experts on Vulkan, as it does in that test; the paged attention
stays on the CPU.

## Problem

`LagunaModel` (and the other lazy MoE models) evaluate every expert and weight
the unselected ones by zero. Laguna XS 2.1 has 256 experts per MoE layer and
routes each token to 8.

## What the file holds

Read from the header of `Laguna-XS-2.1-Q4_K_M.gguf`:

- `blk.N.ffn_{gate,up}_exps.weight`: `[256, 512, 2048]`, Q4_K.
- `blk.N.ffn_down_exps.weight`: `[256, 2048, 512]`, Q4_K in 20 layers and Q6_K in 19.

Each is one contiguous tensor whose experts are equal byte ranges.
`qmatmul_vk` already has arms for both formats.

## Options

1. **Data-dependent shapes** (`Op::NonZeroIndices`, one per expert, then
   `IndexSelect` and `IndexAdd`). No new op. The count read is CPU-only today,
   and the graph keeps 256 branches per layer, most with a count of zero.
2. **Host-side graph building**: realize the router, then build only the chosen
   experts. The graph changes with the data, so no plan is reused between steps.
3. **A matmul that picks its weight per row** from a stacked weight. Fixed
   shapes, one node per projection, no count to read back.

Option 3 is the proposal.

## The op

`IndexedMatMul`: inputs `a [R, K]`, `ids [R]` (`U32`), `w` (a stack of `E`
weights, each `K` in and `N` out); output `[R, N]` with
`out[r] = a[r] @ w[ids[r]]`.

- `w` is `F32` `[E, K, N]`, or the quantized bytes with `E` in the params.
- `ids[r] >= E` is an error on the CPU. A shader cannot return one, so the Vulkan
  kernel writes NaN for that row.
- Recipe (G1): `index_select(w, 0, ids)` gives `[R, K, N]`, then
  `a [R, 1, K] @ that`. This is total for `F32`. The quantized formats follow
  what `QMatMul`'s `decompose` does today and surface the ones it cannot lower.
- Not differentiable in the first version.

## The expert block with it

For `T` tokens and `k` selected experts, `R = T * k`:

1. `ids = selected` reshaped to `[R]`.
2. `x_rep = x` with each row repeated `k` times, `[R, hidden]`.
3. `h = silu(IndexedMatMul(x_rep, ids, gate)) * IndexedMatMul(x_rep, ids, up)`.
4. `y = IndexedMatMul(h, ids, down)`, `[R, hidden]`.
5. Multiply by the router weights reshaped to `[R, 1]`, then sum each group of
   `k` rows.

The router, the shared expert and the scaling factor are unchanged.

## Steps

1. The op, its shape and dtype rules, the `F32` recipe and a CPU kernel for
   `F32`. Checked against the all-experts path on random weights.
2. CPU kernel for Q4_K and Q6_K stacks; the GGUF loader keeps each expert stack
   as one tensor.
3. `LagunaModel` uses the op. The existing reference goldens must still pass.
4. Vulkan kernels (`F32`, Q4_K, Q6_K): the existing gemv with the weight base
   offset by `ids[row] * bytes_per_expert`.
5. XS Q4_K_M on one Vulkan card against the CPU path, with decode speed.

## Not settled

- Which card holds XS with its KV state. The weight file alone is 18.9 GiB.
- `LagunaModel` has no KV decode yet; step 5 needs it for a decode speed that
  means something.
- No real weights have been loaded into `LagunaModel` yet (row 179).
