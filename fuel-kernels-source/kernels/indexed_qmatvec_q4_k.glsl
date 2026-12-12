#version 450
// SPDX-License-Identifier: MIT OR Apache-2.0
// Q4_K x F32 gemv over a stack of quantized weights (ROADMAP row 180, IndexedMatMul): O[row][col] = sum_k A[row][k] * W[ids[row]][..k..col],
// one workgroup per (output column, row). A row whose id is not below `stack` is written as NaN.
//
// PROVENANCE: the block layout and the dequantisation arithmetic are ggml / llama.cpp's Q4_K
// (`block_q4_K` and `dequantize_row_q4_K`, MIT, https://github.com/ggml-org/llama.cpp), reached through
// candle's port (`candle-core/src/quantized/k_quants.rs`, MIT OR Apache-2.0) as `BlockQ4K::to_float` in
// `fuel-quantized/src/k_quants.rs`. Licence texts: `THIRD-PARTY-NOTICES.md` (sections "llama.cpp / ggml"
// and "candle"). The code below is written from that arithmetic, not copied from any shader.
//
// Block (144 bytes, 256 elements): f16 d, f16 dmin, scales[12] (6-bit scale/min pairs), qs[128].
// For group g in 0..4: q = qs[32g .. 32g+32],
//   y[64g + i]      = d * sc[2g]   * (q[i] & 15) - dmin * m[2g]
//   y[64g + 32 + i] = d * sc[2g+1] * (q[i] >> 4) - dmin * m[2g+1]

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

// ggml get_scale_min_k4: (scale, min) for sub-block j of a block whose scales start at byte `s`.
uvec2 scale_min(uint j, uint s) {
    if (j < 4u) {
        return uvec2(byte_at(s + j) & 63u, byte_at(s + j + 4u) & 63u);
    }
    uint lo = byte_at(s + j + 4u);
    return uvec2((lo & 0xFu) | ((byte_at(s + j - 4u) >> 6u) << 4u),
                 (lo >> 4u) | ((byte_at(s + j) >> 6u) << 4u));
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
    for (uint u = tid; u < blocks * 4u; u += 128u) { // (block, group of 64) pairs
        uint blk = u >> 2;
        uint g = u & 3u;
        uint base = (column + blk) * 144u; // byte offset of the block
        vec2 dd = unpackHalf2x16(W[base >> 2]);
        uvec2 s1 = scale_min(2u * g, base + 4u);
        uvec2 s2 = scale_min(2u * g + 1u, base + 4u);
        float d1 = dd.x * float(s1.x), m1 = dd.y * float(s1.y);
        float d2 = dd.x * float(s2.x), m2 = dd.y * float(s2.y);
        uint a0 = a_row + blk * 256u + g * 64u;
        uint qs = base + 16u + g * 32u;
        for (uint i = 0u; i < 32u; i++) {
            uint q = byte_at(qs + i);
            float lo = d1 * float(q & 15u) - m1;
            float hi = d2 * float(q >> 4u) - m2;
            acc += A[a0 + i] * lo + A[a0 + 32u + i] * hi;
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
