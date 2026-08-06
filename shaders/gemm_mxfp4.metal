#include <metal_stdlib>
using namespace metal;

struct MxFp4Dimensions {
    uint m;
    uint n;
    uint k;
};

inline float decode_e2m1(uchar code) {
    constexpr float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude = magnitudes[code & 0x07];
    return (code & 0x08) ? -magnitude : magnitude;
}

// OCP MXFP4 weights are decoded at point of use. No full dequantized B
// matrix is allocated. Arithmetic is FP16 activation converted to FP32 and
// FP32 accumulation; this is not a native FP4 instruction path.
kernel void gemm_mxfp4_fused(
    device const half *activations [[buffer(0)]],
    device const uchar *packed_weights [[buffer(1)]],
    device const uchar *e8m0_scales [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant MxFp4Dimensions &dims [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) return;

    float accumulator = 0.0f;
    for (uint inner = 0; inner < dims.k; ++inner) {
        const ulong logical = ulong(inner) * ulong(dims.n) + ulong(column);
        const uchar byte = packed_weights[logical >> 1];
        const uchar code = ((logical & 1) == 0) ? (byte & 0x0f) : (byte >> 4);
        const float scale = exp2(float(int(e8m0_scales[logical / 32])) - 127.0f);
        const float weight = decode_e2m1(code) * scale;
        const float activation = float(activations[row * dims.k + inner]);
        accumulator = fma(activation, weight, accumulator);
    }
    output[row * dims.n + column] = accumulator;
}
