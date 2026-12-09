---
fkc_version: 1
provider:
  name: fuel-cuda-backend
  backend: Cuda
  kernel_source: "baracuda"
  link_registry: fuel_cuda_backend::fkc::ENTRY_POINTS
  revision_base: "git:f41137b4"
---

# fuel-cuda-backend - last-dim normalizations (RmsNorm / LayerNorm) kernel contracts

CUDA (baracuda) Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim.. Each section binds one concrete `OpKind` and fans its operand(s)
over the accepted dtypes (sec 3.4 dtype-fan; base `entry_point` -> `<op>_<dtype>` resolved through
[`crate::fkc::CudaLinkRegistry`]). Caps ride through the import truthfully (sec 6 / caps_map):
each per-operand five-flag layout projects onto
`KernelCaps.strided_input = (strided==accepted) && (broadcast_stride0==accepted)` (AND-ed across
operands) - byte-for-byte the deleted hand-written `register_with_caps(..., strided)` regs. Cost is
`judge_measured` (the fill_unset pass upgrades the imported unknown_cost sentinel to the shared
per-OpKind CUDA cost fn); precision is the author-declared `audited: false` -> UNAUDITED seed.


---

## rms_f32  (RmsNormLastDim - F32, strided+broadcast; carries the numeric accuracy claim)

RMSNorm over the last dim Backs `OpKind::RmsNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: rms_f32
op_kind: RmsNormLastDim
blurb: "RMSNorm over the last dim (CUDA/baracuda) {F32, F16, BF16, F64}; strided+broadcast; per-(op,dtype)."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::rms_f32"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [F32]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: 0.00001                 # MEASURED (row 39): worst 1.6e-7 over the decode/prefill shapes (rows up to 448, cols up to 8192); see the ledger evidence
  max_absolute: 0.00001                 # MEASURED: worst 2.4e-7, uniform inputs, RTX 4070 Laptop (fuel-dev-tools seed-cuda-accuracy). Not evidence about other inputs, GPUs, or the F16/BF16/F64 sections
  audited: true
  notes: "baracuda_norm.cuh launch_rms_norm_fp dispatches between rms_norm_fp_kernel (legacy: one thread per output cell, serial per-thread sum-of-squares over the row in fixed j=0..norm_total_extent order, no cross-thread state) and rms_norm_smem_kernel (SMEM fast path: block_reduce_sum_f32/f64, a fixed warp-shuffle butterfly + cross-warp SMEM tree reduction, no atomics). Eligibility (contig last axis, contig outer stride, SMEM budget) is a pure function of rank/shape/stride/dtype computed host-side before launch, not a runtime occupancy heuristic — a fixed input shape always selects the same path and launch config (kBlock=256 is a compile-time constant in both). Bit-identical for bit-identical inputs on the same hardware. (LayerNormLastDim, this file's other section, is a separate kernel/audit — not covered by this claim.)"

determinism: same_hardware_bitwise
```

---

## rms  (RmsNormLastDim - {F16, BF16, F64}, strided+broadcast)

RMSNorm over the last dim Backs `OpKind::RmsNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: rms
op_kind: RmsNormLastDim
blurb: "RMSNorm over the last dim (CUDA/baracuda) {F32, F16, BF16, F64}; strided+broadcast; per-(op,dtype)."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::rms"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [F16, BF16, F64]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: ~
  max_absolute: ~
  audited: true
  notes: "baracuda_norm.cuh launch_rms_norm_fp dispatches between rms_norm_fp_kernel (legacy: one thread per output cell, serial per-thread sum-of-squares over the row in fixed j=0..norm_total_extent order, no cross-thread state) and rms_norm_smem_kernel (SMEM fast path: block_reduce_sum_f32/f64, a fixed warp-shuffle butterfly + cross-warp SMEM tree reduction, no atomics). Eligibility (contig last axis, contig outer stride, SMEM budget) is a pure function of rank/shape/stride/dtype computed host-side before launch, not a runtime occupancy heuristic — a fixed input shape always selects the same path and launch config (kBlock=256 is a compile-time constant in both). Bit-identical for bit-identical inputs on the same hardware. (LayerNormLastDim, this file's other section, is a separate kernel/audit — not covered by this claim.)"

determinism: same_hardware_bitwise
```

---

## layer_f32  (LayerNormLastDim - F32, strided+broadcast)

LayerNorm over the last dim Backs `OpKind::LayerNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: layer_f32
op_kind: LayerNormLastDim
blurb: "LayerNorm over the last dim (CUDA/baracuda) F32; strided+broadcast."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::layer_f32"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [F32]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: 0.00001                 # MEASURED (GAP-424): see the ledger evidence
  max_absolute: 0.00001                 # uniform [-2, 2) inputs; not evidence about other inputs, GPUs or dtypes
  audited: true
  notes: "baracuda_norm.cuh launch_layer_norm_fp picks layer_norm_fp_kernel (one thread per output cell, serial mean and variance sums in fixed order, no cross-thread state) or layer_norm_smem_kernel (fixed 256-thread block, block_reduce_sum_f32/f64 warp-shuffle and SMEM tree with barriers, no atomics) from rank, shape, stride and dtype on the host. Read at baracuda-kernels-sys 0.1.0-alpha.256. Bit-identical for bit-identical inputs on the same hardware."

determinism: same_hardware_bitwise
```

---

## layer_f16  (LayerNormLastDim - F16, strided+broadcast)

LayerNorm over the last dim Backs `OpKind::LayerNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: layer_f16
op_kind: LayerNormLastDim
blurb: "LayerNorm over the last dim (CUDA/baracuda) F16; strided+broadcast; per-(op,dtype)."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::layer_f16"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [F16]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: 0.001                 # MEASURED (GAP-424): see the ledger evidence
  max_absolute: ~                 # relative only: the f16 output step grows with the output; not evidence about other inputs or GPUs
  audited: true
  notes: "baracuda_norm.cuh launch_layer_norm_fp picks layer_norm_fp_kernel (one thread per output cell, serial mean and variance sums in fixed order, no cross-thread state) or layer_norm_smem_kernel (fixed 256-thread block, block_reduce_sum_f32/f64 warp-shuffle and SMEM tree with barriers, no atomics) from rank, shape, stride and dtype on the host. Read at baracuda-kernels-sys 0.1.0-alpha.256. Bit-identical for bit-identical inputs on the same hardware."

determinism: same_hardware_bitwise
```

---

## layer_bf16  (LayerNormLastDim - BF16, strided+broadcast)

LayerNorm over the last dim Backs `OpKind::LayerNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: layer_bf16
op_kind: LayerNormLastDim
blurb: "LayerNorm over the last dim (CUDA/baracuda) BF16; strided+broadcast; per-(op,dtype)."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::layer_bf16"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [BF16]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: 0.01                 # MEASURED (GAP-424): see the ledger evidence
  max_absolute: ~                 # relative only, and above the default placement bound: bf16 has 8 significand bits; not evidence about other inputs or GPUs
  audited: true
  notes: "baracuda_norm.cuh launch_layer_norm_fp picks layer_norm_fp_kernel (one thread per output cell, serial mean and variance sums in fixed order, no cross-thread state) or layer_norm_smem_kernel (fixed 256-thread block, block_reduce_sum_f32/f64 warp-shuffle and SMEM tree with barriers, no atomics) from rank, shape, stride and dtype on the host. Read at baracuda-kernels-sys 0.1.0-alpha.256. Bit-identical for bit-identical inputs on the same hardware."

determinism: same_hardware_bitwise
```

---

## layer_f64  (LayerNormLastDim - F64, strided+broadcast)

LayerNorm over the last dim Backs `OpKind::LayerNormLastDim`. Stride-driven norm FFI; wrapper passes the input's true rank-N shape + strides. eps rides OpParams::NormLastDim. Output: fresh, contiguous, no aliasing.

```fkc
kernel: layer_f64
op_kind: LayerNormLastDim
blurb: "LayerNorm over the last dim (CUDA/baracuda) F64; strided+broadcast; per-(op,dtype)."
backend: Cuda
kernel_source: "baracuda"
entry_point: "fuel_cuda_backend::fkc::layer_f64"
kernel_revision_hash: auto

accept:
  inputs:
    - name: in
      dtypes: [F64]
      layout: { contiguous: accepted, strided: accepted, broadcast_stride0: accepted, start_offset: rejected, reverse_strides: rejected }
      rank: any
      shape_constraint: "same_as=out"
  op_params: { variant: NormLastDim }

return:
  outputs:
    - name: out
      dtype_rule: passthrough(in)
      shape_rule: same_as(in)
      layout_guarantee: contiguous
      aliasing: none

caps:
  awkward_layout_strategy: handles_strided
  fast_paths: []
  in_place: false
  alignment_bytes: 16
  access_granularity_bits: 32

cost:
  provenance: judge_measured
  class: cheap_elementwise
  bytes_moved: "2 * n * dtype_bytes"
  memory: { device_bytes: "n * dtype_bytes", host_bytes: 0, disk_bytes: 0 }

precision:
  bit_stable_on_same_hardware: true
  max_ulp: ~
  max_relative: 0.00001                 # MEASURED (GAP-424): see the ledger evidence
  max_absolute: 0.00001                 # uniform [-2, 2) inputs; not evidence about other inputs or GPUs
  audited: true
  notes: "baracuda_norm.cuh launch_layer_norm_fp picks layer_norm_fp_kernel (one thread per output cell, serial mean and variance sums in fixed order, no cross-thread state) or layer_norm_smem_kernel (fixed 256-thread block, block_reduce_sum_f32/f64 warp-shuffle and SMEM tree with barriers, no atomics) from rank, shape, stride and dtype on the host. Read at baracuda-kernels-sys 0.1.0-alpha.256. Bit-identical for bit-identical inputs on the same hardware."

determinism: same_hardware_bitwise
```
