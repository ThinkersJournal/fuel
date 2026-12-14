#version 450
// SPDX-License-Identifier: MIT OR Apache-2.0
// BF16 x F32 gemv over a stack of weights [stack, n, k] (ROADMAP row 181, IndexedMatMul): O[row][col] = sum_k A[row][k] * W[ids[row]][col][k],
// one workgroup per (output column, row). A row whose id is not below `stack` is written as NaN.
// The elements are little-endian BF16, two to a word; a BF16 is the high half of the F32 it names, so no 16-bit storage is needed.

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

float element(uint e) {
    return uintBitsToFloat(((W[e >> 1] >> ((e & 1u) * 16u)) & 0xFFFFu) << 16);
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
    uint base = (id * p.n + col) * p.k; // W[id][col][0]
    for (uint i = tid; i < p.k; i += 128u) {
        acc += A[a_row + i] * element(base + i);
    }
    partials[tid] = acc;
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        barrier();
    }
    if (tid == 0u) O[row * p.n + col] = partials[0];
}
