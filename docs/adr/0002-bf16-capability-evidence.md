# ADR 0002: BF16 capability is reported by evidence layer

- Status: accepted
- Date: 2026-08-06

## Context

“BF16 support” can mean several different things: a shader compiler accepts the
`bfloat` scalar type, a device can create a pipeline containing it, a library
offers a BF16 GEMM contract, or the generated program executes native BF16
matrix instructions. A chip marketing name or GPU family alone does not prove
the latter two claims. Silent conversion to FP16 or FP32 would also make a BF16
label misleading.

Metal Shading Language 3.1 publicly exposes `bfloat`. Runtime source
compilation lets the installed OS, compiler and selected Metal device answer a
narrower and reproducible question than a hard-coded SKU table.

## Decision

`HardwareInfo.metal.bf16` contains separate structured observations:

- `shader_type`: `supported` only when an MSL 3.1 probe declaring `bfloat`
  compiles and a compute pipeline is created for the current device. Compilation
  or pipeline diagnostics become the `unsupported` reason.
- `native_matrix_arithmetic`: `unknown` until a documented library contract,
  generated-code inspection, or equivalent reliable evidence identifies the
  actual matrix instruction path.

The probe is preparation/capability work, not a benchmark. It dispatches no
work and therefore claims neither correctness nor throughput. `info --json`
exposes the observations for automation; every benchmark report already embeds
the same `HardwareInfo` object.

## Consequences

A successful shader probe permits a future auditable scalar/custom BF16
operand kernel, but must not be displayed as “native BF16 GEMM support”. A
failed probe is specific to the device, OS, SDK/compiler runtime combination
and does not assert that every API on that machine lacks BF16. Library BF16
capabilities will need their own observations.

Until a BF16 GEMM is implemented with a CPU oracle using BF16-rounded operands,
fixed tolerances, odd dimensions, synchronized wall timing and device timing,
BF16 remains capability-only and does not enter performance rankings.
