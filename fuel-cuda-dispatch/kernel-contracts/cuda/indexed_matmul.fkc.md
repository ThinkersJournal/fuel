---
fkc_version: 1
provider:
  name: fuel-cuda-backend
  backend: Cuda
  kernel_source: "baracuda"
  link_registry: fuel_cuda_backend::fkc::ENTRY_POINTS
  revision_base: "git:f41137b4"
---

# fuel-cuda-backend — IndexedMatMul (a weight per row from a stack) kernel contract

`out[r] = a[r] @ w[ids[r]]` over a stack of `E` weights (ROADMAP row 181), registered at the one key
`(IndexedMatMul, [F32, U32, U32, F32], Cuda)`. The stack form is told apart by the params, as on the CPU
and Vulkan bindings:

- `OpParams::QMatMul` (`batch_count` = `E`, `m` = the row count), Q4_K or Q6_K → baracuda batched MMVQ, the
  rows grouped by the weight they use. `k` is a multiple of 256 (the K-quant super-block).
- `OpParams::IndexedBf16MatMul`, a `[E, n, k]` BF16 stack → computed on the host by the CPU kernel, copying
  down only the weights the rows name. There is no device kernel for BF16 weights with F32 activations.

The row indices are copied to the host on every call to group the rows. An index of `E` or more is an error.

## indexed_qmatmul_f32  (matmul picking a quantized or BF16 weight per row)

```fkc
kernel: indexed_qmatmul_f32
op_kind: IndexedMatMul
blurb: "Matmul picking a weight per row from a stack: Q4_K/Q6_K on baracuda batched MMVQ, BF16 on the host; F32; contiguous."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::indexed_qmatmul_f32"
kernel_revision_hash: auto

accept:
  inputs:
    - name: a
      dtypes: [F32]
      layout: { contiguous: required, strided: rejected, broadcast_stride0: rejected, start_offset: rejected, reverse_strides: rejected }
      rank: "2"
      shape_constraint: "dim[-1]=k; dim[-2]=m"
    - name: ids
      dtypes: [U32]
      layout: { contiguous: required, strided: rejected, broadcast_stride0: rejected, start_offset: rejected, reverse_strides: rejected }
      rank: "1"                       # [R]: which weight each row of a uses
      shape_constraint: "dim[-1]=m"
    - name: w_bytes
      dtypes: [U32]                   # logical dispatch dtype of the packed stream, as for qmatmul
      layout: { contiguous: required, strided: rejected, broadcast_stride0: rejected, start_offset: rejected, reverse_strides: rejected }
      rank: "1"
  op_params:
    variant: QMatMul
    fields:
      quant_type:  { kind: QuantType, note: "Q4_K_M or Q6K; a BF16 stack arrives as OpParams::IndexedBf16MatMul instead" }
      batch_count: { kind: usize, note: "the stack size" }
      m:           { kind: usize, note: "the row count" }
      n:           { kind: usize, note: "output columns" }
      k:           { kind: usize, constraint: "== a.dim[1]" }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(a)
      shape_rule: from_params(m, n)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: requires_contiguous
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 8

cost:
  provenance: judge_measured
  class: gemm_like
  flops: "2 * m * n * k"
  bytes_moved: ~
  overhead_ns: ~
  memory: { device_bytes: "m * n * 4", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: false
  max_ulp: ~
  max_relative: ~
  max_absolute: ~
  audited: true
  notes: "No accuracy bound is claimed: the device kernels accumulate in f32 and their order is not pinned."

determinism: nondeterministic
```
