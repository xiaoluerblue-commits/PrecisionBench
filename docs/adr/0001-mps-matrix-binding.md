# ADR 0001: Minimal MPSMatrix binding and FP32-only baseline

## Status

Accepted, pending execution on Apple Silicon.

## Context

`metal-rs` 0.33 links MetalPerformanceShaders and exposes
`MPSSupportsMTLDevice`, but it does not bind `MPSMatrix`,
`MPSMatrixDescriptor`, or `MPSMatrixMultiplication`. These are public, stable
Apple APIs available since macOS 10.13.

## Decision

PrecisionBench maintains a small local Objective-C binding covering only the
constructors and encode method required for FP32 matrix multiplication. It:

- links the public `MetalPerformanceShaders` framework;
- asks `MPSMatrixDescriptor` for the required row stride and pads each row;
- excludes allocation and descriptor/kernel construction from measured runs;
- waits for command-buffer completion and reports synchronized wall time;
- reports command-buffer GPU start/end time separately when the API supplies it;
- labels the path `system-library`, not native, AMX, peak, or a known internal
  instruction path;
- validates odd dimensions against the FP64 CPU oracle.

FP16 is deferred. MPS accepts FP16 matrices, but its public matrix
multiplication interface does not expose a selectable accumulator type. Adding
it under a claimed FP16 or FP32 accumulator label would violate the report
contract until that semantic can be represented honestly (for example as
`implementation-defined`) and validated on supported macOS versions.

## Consequences

The binding surface is auditable and does not require a speculative third-party
fork. Apple Silicon execution remains a platform acceptance requirement; an
Apple-target compile check alone is not runtime validation.
