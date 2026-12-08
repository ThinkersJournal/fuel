#version 450
// SPDX-License-Identifier: MIT OR Apache-2.0
// Elementwise comparison of two f16, bf16 or f64 buffers into a Bool mask (one
// byte each). op_id: 0 Eq, 1 Ne, 2 Lt, 3 Le, 4 Gt, 5 Ge. kind: 0 f16, 1 bf16,
// 2 f64. IEEE 754: with a NaN operand every comparison is false except Ne. The
// operands are compared as integers, so no 16-bit or 64-bit shader feature is
// needed and subnormals are never flushed.
// One invocation writes one 32-bit word, that is four mask bytes.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { uint A[]; };
layout(set = 0, binding = 1, std430) readonly buffer BBuf { uint B[]; };
layout(set = 0, binding = 2, std430) writeonly buffer OBuf { uint O[]; };

layout(set = 0, binding = 3, std140) uniform Params {
    uint n;
    uint op_id;
    uint kind;
    uint _pad0;
} p;

// A value as a 64-bit sign-magnitude pattern: (low word, high word). A 16-bit
// value sits in the high half of the high word.
uvec2 load_a(uint i) {
    if (p.kind == 2u) return uvec2(A[2u * i], A[2u * i + 1u]);
    return uvec2(0u, ((A[i >> 1] >> (16u * (i & 1u))) & 0xffffu) << 16);
}

uvec2 load_b(uint i) {
    if (p.kind == 2u) return uvec2(B[2u * i], B[2u * i + 1u]);
    return uvec2(0u, ((B[i >> 1] >> (16u * (i & 1u))) & 0xffffu) << 16);
}

bool is_nan(uvec2 v) {
    uint inf = p.kind == 0u ? 0x7c000000u : (p.kind == 1u ? 0x7f800000u : 0x7ff00000u);
    uint mag = v.y & 0x7fffffffu;
    return mag > inf || (mag == inf && v.x != 0u);
}

bool less_than(uvec2 a, uvec2 b) {
    uvec2 am = uvec2(a.x, a.y & 0x7fffffffu);
    uvec2 bm = uvec2(b.x, b.y & 0x7fffffffu);
    // -0.0 and +0.0 are equal.
    if ((am.x | am.y | bm.x | bm.y) == 0u) return false;
    bool a_neg = (a.y >> 31) != 0u;
    bool b_neg = (b.y >> 31) != 0u;
    if (a_neg != b_neg) return a_neg;
    bool mag_less = am.y < bm.y || (am.y == bm.y && am.x < bm.x);
    bool mag_greater = am.y > bm.y || (am.y == bm.y && am.x > bm.x);
    return a_neg ? mag_greater : mag_less;
}

bool compare(uvec2 a, uvec2 b) {
    if (is_nan(a) || is_nan(b)) return p.op_id == 1u;
    bool lt = less_than(a, b);
    bool gt = less_than(b, a);
    switch (p.op_id) {
        case 0u: return !lt && !gt;
        case 1u: return lt || gt;
        case 2u: return lt;
        case 3u: return !gt;
        case 4u: return gt;
        default: return !lt;
    }
}

void main() {
    uint word = gl_GlobalInvocationID.x;
    uint first = word * 4u;
    if (first >= p.n) return;
    uint packed_mask = 0u;
    for (uint j = 0u; j < 4u && first + j < p.n; ++j) {
        if (compare(load_a(first + j), load_b(first + j))) packed_mask |= 1u << (8u * j);
    }
    O[word] = packed_mask;
}
