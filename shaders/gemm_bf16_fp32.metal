#include <metal_stdlib>
using namespace metal;

struct GemmDimensions {
    uint m;
    uint n;
    uint k;
};

kernel void gemm_bf16_storage_fp32_compute(
    device const bfloat *a [[buffer(0)]],
    device const bfloat *b [[buffer(1)]],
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
        // These conversions are intentional: this benchmark proves BF16 storage
        // acceptance, not a native BF16 arithmetic instruction path.
        const float lhs = float(a[row * dims.k + p]);
        const float rhs = float(b[p * dims.n + column]);
        sum = fma(lhs, rhs, sum);
    }
    c[row * dims.n + column] = sum;
}
