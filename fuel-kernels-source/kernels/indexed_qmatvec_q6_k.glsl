#version 450
// SPDX-License-Identifier: MIT OR Apache-2.0
// Q6_K x F32 gemv over a stack of quantized weights (ROADMAP row 180, IndexedMatMul): O[row][col] = sum_k A[row][k] * W[ids[row]][..k..col],
// one workgroup per (output column, row). A row whose id is not below `stack` is written as NaN.
//
// PROVENANCE: the block layout and the dequantisation arithmetic are ggml / llama.cpp's Q6_K
// (`block_q6_K` and `dequantize_row_q6_K`, MIT, https://github.com/ggml-org/llama.cpp), reached through
// candle's port (`candle-core/src/quantized/k_quants.rs`, MIT OR Apache-2.0) as `BlockQ6K::to_float` in
// `fuel-quantized/src/k_quants.rs`. Licence texts: `THIRD-PARTY-NOTICES.md` (sections "llama.cpp / ggml"
// and "candle"). The code below is written from that arithmetic, not copied from any shader.
//
// Block (210 bytes, 256 elements): ql[128], qh[64], i8 scales[16], f16 d. Blocks are only 2-byte
// aligned, so everything is read by byte. For half h in 0..2 and l in 0..32, with ql/qh/sc taken from
// offsets 64h / 32h / 8h and s = l / 16:
//   y[128h + l]      = d * sc[s]     * (((ql[l] & 15)    | ((qh[l] & 3) << 4))        - 32)
//   y[128h + l + 32] = d * sc[s + 2] * (((ql[l+32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32)
//   y[128h + l + 64] = d * sc[s + 4] * (((ql[l] >> 4)    | (((qh[l] >> 4) & 3) << 4)) - 32)
//   y[128h + l + 96] = d * sc[s + 6] * (((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32)

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { float A[]; };
layout(set = 0, binding = 1, std430) readonly buffer IdBuf { uint ids[]; };
layout(set = 0, binding = 2, std430) readonly buffer WBuf { uint W[]; };
layout(set = 0, binding = 3, std430) buffer OBuf { float O[]; };

layout(set = 0, binding = 4, std140) uniform Params {
    uint n;
    uint k;
    uint stack;
    uint row_base; // first row of this dispatch
} p;

shared float partials[128];

uint byte_at(uint off) {
    return (W[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu;
}

float signed_byte(uint off) {
    return float(bitfieldExtract(int(byte_at(off)), 0, 8));
}

void main() {
    uint col = gl_WorkGroupID.x;
    if (col >= p.n) return;
    uint row = p.row_base + gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint id = ids[row];
    if (id >= p.stack) {
        if (tid == 0u) O[row * p.n + col] = uintBitsToFloat(0x7fc00000u);
        return;
    }
    uint a_row = row * p.k;

    float acc = 0.0;
    uint blocks = p.k / 256u;           // per output column
    uint column = (id * p.n + col) * blocks; // first block of this column of W[id]
    for (uint u = tid; u < blocks * 2u; u += 128u) { // (block, half of 128) pairs
        uint blk = u >> 1;
        uint h = u & 1u;
        uint base = (column + blk) * 210u; // byte offset of the block
        float d = unpackHalf2x16(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
        uint ql = base + 64u * h;
        uint qh = base + 128u + 32u * h;
        uint sc = base + 192u + 8u * h;
        uint a0 = a_row + blk * 256u + h * 128u;
        for (uint l = 0u; l < 32u; l++) {
            uint lo = byte_at(ql + l);
            uint up = byte_at(ql + l + 32u);
            uint hi = byte_at(qh + l);
            uint s = sc + l / 16u;
            int q1 = int((lo & 15u) | ((hi & 3u) << 4u)) - 32;
            int q2 = int((up & 15u) | (((hi >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((lo >> 4u) | (((hi >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((up >> 4u) | (((hi >> 6u) & 3u) << 4u)) - 32;
            acc += A[a0 + l] * (d * signed_byte(s) * float(q1))
                 + A[a0 + l + 32u] * (d * signed_byte(s + 2u) * float(q2))
                 + A[a0 + l + 64u] * (d * signed_byte(s + 4u) * float(q3))
                 + A[a0 + l + 96u] * (d * signed_byte(s + 6u) * float(q4));
        }
    }
    partials[tid] = acc;
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        barrier();
    }
    if (tid == 0u) O[row * p.n + col] = partials[0];
}
