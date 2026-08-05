#include <metal_stdlib>
using namespace metal;

struct GemmDimensions {
    uint m;
    uint n;
    uint k;
};

kernel void gemm_fp32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *c [[buffer(2)]],
    constant GemmDimensions &dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) {
        return;
    }
    float sum = 0.0f;
    for (uint p = 0; p < dims.k; ++p) {
        sum = fma(a[row * dims.k + p], b[p * dims.n + column], sum);
    }
    c[row * dims.n + column] = sum;
}
