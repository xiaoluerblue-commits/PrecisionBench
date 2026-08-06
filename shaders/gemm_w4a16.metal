#include <metal_stdlib>
using namespace metal;

struct W4A16Dimensions {
    uint m;
    uint n;
    uint k;
    uint group_size;
    uint groups;
};

// One thread computes one output. Packed weights are decoded at point of use;
// there is deliberately no intermediate dequantized B matrix.
kernel void gemm_w4a16_fused(
    device const half *activations [[buffer(0)]],
    device const uchar *packed_weights [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant W4A16Dimensions &dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) {
        return;
    }

    float accumulator = 0.0f;
    for (uint inner = 0; inner < dims.k; ++inner) {
        const ulong logical = ulong(inner) * ulong(dims.n) + ulong(column);
        const uchar byte = packed_weights[logical >> 1];
        const uchar nibble = ((logical & 1) == 0) ? (byte & 0x0f) : (byte >> 4);
        const int quantized = (nibble & 0x08) ? int(nibble) - 16 : int(nibble);
        const float scale = scales[column * dims.groups + inner / dims.group_size];
        const float activation = float(activations[row * dims.k + inner]);
        accumulator = fma(activation, float(quantized) * scale, accumulator);
    }
    output[row * dims.n + column] = accumulator;
}
