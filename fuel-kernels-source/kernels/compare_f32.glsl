#version 450
// SPDX-License-Identifier: MIT OR Apache-2.0
// Elementwise comparison of two f32 buffers into a Bool mask (one byte each).
// op_id: 0 Eq, 1 Ne, 2 Lt, 3 Le, 4 Gt, 5 Ge. IEEE 754: with a NaN operand every
// comparison is false except Ne. The operands are compared as integers, so a
// device that flushes subnormals gives the same answer as one that keeps them.
// One invocation writes one 32-bit word, that is four mask bytes.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { uint A[]; };
layout(set = 0, binding = 1, std430) readonly buffer BBuf { uint B[]; };
layout(set = 0, binding = 2, std430) writeonly buffer OBuf { uint O[]; };

layout(set = 0, binding = 3, std140) uniform Params {
    uint n;
    uint op_id;
    uint _pad0;
    uint _pad1;
} p;

bool is_nan(uint u) { return (u & 0x7fffffffu) > 0x7f800000u; }

// Order-preserving key; -0.0 and +0.0 both map to 0.
int key(uint u) {
    int mag = int(u & 0x7fffffffu);
    return (u >> 31) != 0u ? -mag : mag;
}

bool compare(uint a, uint b) {
    if (is_nan(a) || is_nan(b)) return p.op_id == 1u;
    int x = key(a);
    int y = key(b);
    switch (p.op_id) {
        case 0u: return x == y;
        case 1u: return x != y;
        case 2u: return x < y;
        case 3u: return x <= y;
        case 4u: return x > y;
        default: return x >= y;
    }
}

void main() {
    uint word = gl_GlobalInvocationID.x;
    uint first = word * 4u;
    if (first >= p.n) return;
    uint packed_mask = 0u;
    for (uint j = 0u; j < 4u && first + j < p.n; ++j) {
        if (compare(A[first + j], B[first + j])) packed_mask |= 1u << (8u * j);
    }
    O[word] = packed_mask;
}
