#include <metal_stdlib>
using namespace metal;

struct W8A8Dimensions {
    uint m;
    uint n;
    uint k;
};

// Auditable scalar integer path. This kernel does not claim that Metal emits
// or the GPU executes any particular native packed-dot instruction.
kernel void gemm_w8a8_i32(
    device const char *a [[buffer(0)]],
    device const char *b [[buffer(1)]],
    device int *output [[buffer(2)]],
    constant W8A8Dimensions &dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint column = gid.x;
    const uint row = gid.y;
    if (row >= dims.m || column >= dims.n) {
        return;
    }

    int accumulator = 0;
    for (uint inner = 0; inner < dims.k; ++inner) {
        accumulator += int(a[row * dims.k + inner]) *
                       int(b[inner * dims.n + column]);
    }
    output[row * dims.n + column] = accumulator;
}
