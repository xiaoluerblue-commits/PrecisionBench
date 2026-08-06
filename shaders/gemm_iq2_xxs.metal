#include <metal_stdlib>
using namespace metal;

struct Iq2XxsDimensions {
    uint m;
    uint n;
    uint k;
};

// Decode one logical value from the exact 66-byte GGML block_iq2_xxs layout.
// The grid and sign tables are uploaded from the pinned CPU format definition.
inline float decode_iq2_xxs(
    device const uchar *encoded,
    device const ulong *grid,
    device const uchar *signs,
    ulong logical) {
    const ulong block_offset = (logical / 256ul) * 66ul;
    const uint within = uint(logical % 256ul);
    const uint group_index = within / 32u;
    const uint lane = (within % 32u) / 8u;
    const uint element = within % 8u;
    device const uchar *group = encoded + block_offset + 2ul + ulong(group_index) * 8ul;

    const ushort scale_bits = ushort(encoded[block_offset]) |
        (ushort(encoded[block_offset + 1ul]) << 8u);
    const float d = float(as_type<half>(scale_bits));
    const uint metadata = uint(group[4]) | (uint(group[5]) << 8u) |
        (uint(group[6]) << 16u) | (uint(group[7]) << 24u);
    const float group_scale = d * (0.5f + float(metadata >> 28u)) * 0.25f;
    const uchar sign_mask = signs[(metadata >> (7u * lane)) & 127u];
    const uchar magnitude = uchar((grid[group[lane]] >> (8u * element)) & 255ul);
    return (sign_mask & (uchar(1u) << element)) ?
        -group_scale * float(magnitude) : group_scale * float(magnitude);
}

// Fused software codebook/sign/scale decode at point of use. No full
// dequantized KxN matrix exists on the GPU. This is not native 2-bit math.
kernel void gemm_iq2_xxs_fused(
    device const half *activations [[buffer(0)]],
    device const uchar *encoded_weights [[buffer(1)]],
    device const ulong *grid [[buffer(2)]],
    device const uchar *signs [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant Iq2XxsDimensions &dims [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) return;

    float accumulator = 0.0f;
    for (uint inner = 0; inner < dims.k; ++inner) {
        const ulong logical = ulong(inner) * ulong(dims.n) + ulong(column);
        const float weight = decode_iq2_xxs(encoded_weights, grid, signs, logical);
        const float activation = float(activations[ulong(row) * ulong(dims.k) + ulong(inner)]);
        accumulator = fma(activation, weight, accumulator);
    }
    output[ulong(row) * ulong(dims.n) + ulong(column)] = accumulator;
}
