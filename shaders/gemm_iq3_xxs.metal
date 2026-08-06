#include <metal_stdlib>
using namespace metal;

struct Iq3XxsDimensions { uint m; uint n; uint k; };

// Exact pinned 98-byte block_iq3_xxs decode at point of use. The tables are
// uploaded from the CPU format contract, not duplicated in shader source.
inline float decode_iq3_xxs(
    device const uchar *encoded,
    device const uint *grid,
    device const uchar *signs,
    ulong logical) {
    const ulong block_offset = (logical / 256ul) * 98ul;
    const uint within = uint(logical % 256ul);
    const uint group_index = within / 32u;
    const uint lane = (within % 32u) / 8u;
    const uint element = within % 8u;
    const ulong qs_offset = block_offset + 2ul;
    const ulong metadata_offset = qs_offset + 64ul + ulong(group_index) * 4ul;

    const ushort scale_bits = ushort(encoded[block_offset]) |
        (ushort(encoded[block_offset + 1ul]) << 8u);
    const float d = float(as_type<half>(scale_bits));
    const uint metadata = uint(encoded[metadata_offset]) |
        (uint(encoded[metadata_offset + 1ul]) << 8u) |
        (uint(encoded[metadata_offset + 2ul]) << 16u) |
        (uint(encoded[metadata_offset + 3ul]) << 24u);
    const float group_scale = d * (0.5f + float(metadata >> 28u)) * 0.5f;
    const uchar sign_mask = signs[(metadata >> (7u * lane)) & 127u];
    const uchar grid_index = encoded[qs_offset + ulong(group_index) * 8ul +
        ulong(lane) * 2ul + ulong(element >= 4u)];
    const uint packed_grid = grid[grid_index];
    const uchar magnitude = uchar((packed_grid >> (8u * (element & 3u))) & 255u);
    return (sign_mask & (uchar(1u) << element)) ?
        -group_scale * float(magnitude) : group_scale * float(magnitude);
}

// No decoded KxN buffer is allocated or written by this kernel. BF16/FP16
// claims do not apply: activation conversion, multiply, and accumulation are FP32.
kernel void gemm_iq3_xxs_fused(
    device const half *activations [[buffer(0)]],
    device const uchar *encoded_weights [[buffer(1)]],
    device const uint *grid [[buffer(2)]],
    device const uchar *signs [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant Iq3XxsDimensions &dims [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) return;
    float accumulator = 0.0f;
    for (uint inner = 0; inner < dims.k; ++inner) {
        const ulong logical = ulong(inner) * ulong(dims.n) + ulong(column);
        const float weight = decode_iq3_xxs(encoded_weights, grid, signs, logical);
        const float activation = float(activations[ulong(row) * ulong(dims.k) + ulong(inner)]);
        accumulator = fma(activation, weight, accumulator);
    }
    output[ulong(row) * ulong(dims.n) + ulong(column)] = accumulator;
}
