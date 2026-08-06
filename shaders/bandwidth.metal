#include <metal_stdlib>
using namespace metal;

kernel void stream_read_u64(
    device const ulong *source [[buffer(0)]],
    device ulong *unused_destination [[buffer(1)]],
    device ulong *checksums [[buffer(2)]],
    constant ulong &count [[buffer(3)]],
    constant ulong &unused_sequence [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint3 grid_size [[threads_per_grid]]) {
    (void)unused_destination;
    (void)unused_sequence;
    ulong sum = 0;
    for (ulong index = id; index < count; index += grid_size.x) {
        sum += source[index];
    }
    checksums[id] = sum;
}

kernel void stream_write_u64(
    device const ulong *unused_source [[buffer(0)]],
    device ulong *destination [[buffer(1)]],
    constant ulong &count [[buffer(3)]],
    constant ulong &sequence [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint3 grid_size [[threads_per_grid]]) {
    (void)unused_source;
    for (ulong index = id; index < count; index += grid_size.x) {
        destination[index] = sequence ^ (index * 0x9e3779b97f4a7c15ul);
    }
}
