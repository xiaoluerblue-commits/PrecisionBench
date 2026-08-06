# Low-bit format specifications

This document records the exact external format and local conversion policy used by
PrecisionBench. A storage-format name never implies native Apple arithmetic.

## W8A8/INT32

The W8A8 path uses row-major signed two's-complement INT8 matrices
`A[M,K]` and `B[K,N]`, zero point 0, no scale, and an INT32 output. Each output
is the exact mathematical sum `sum(i32(A[m,k]) * i32(B[k,n]))`. Benchmark
shapes are rejected when `K * 128 * 128 > INT32_MAX`, so every possible INT8
input in the accepted domain has a representable accumulator. The CPU oracle
also uses checked addition.

The logical work count is `2*M*N*K` integer multiply/add operations and is
reported as generic giga-operations per second. It is not FLOP/s, does not
claim a native packed-dot instruction, and is not advertised hardware TOPS.

## W8A16 storage-decode reference

W8A16 is a distinct software decode-compute contract, not W8A8 and not evidence
of native INT8 arithmetic. Weights are row-major signed two's-complement INT8,
activations are row-major IEEE FP16, and zero point is 0. Each output column and
each consecutive K-axis group shares one FP32 scale. Scale storage is
`scale[column * ceil(K/group_size) + k/group_size]`; a final partial group follows
the same rule. Quantization uses `scale=max(abs(group))/127`, Rust `f32::round`
(ties away from zero), and clamps to `[-127,127]`. An all-zero group uses scale 1.

The CPU reference converts the scaled INT8 weight and FP16 activation to FP32,
multiplies in FP32, and accumulates in FP32. Its label must be software
decode-compute, never native INT8 TOPS.

## MXFP4

The CPU reference follows **OCP Microscaling Formats (MX) Specification v1.0**
(September 2023), published by the Open Compute Project:

<https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>

The interoperable storage definition is:

- 32 consecutive elements per block;
- one E8M0 shared scale per block, encoded as an exponent-only power of two with
  bias 127; `0xff` is reserved for NaN;
- E2M1 elements with one sign bit, two exponent bits, one mantissa bit and bias 1;
- two E2M1 values per byte, earlier logical element in the low nibble;
- E2M1 positive magnitudes are exactly `0, 0.5, 1, 1.5, 2, 3, 4, 6`.

The OCP storage specification does not by itself make every producer's conversion
policy identical. PrecisionBench therefore fixes these additional rules and emits
them in serialized metadata:

1. input must be finite; NaN and infinity are rejected;
2. the scale is the smallest finite E8M0 power of two such that
   `max(abs(block)) / scale <= 6`;
3. element conversion is round-to-nearest, ties-to-even in the E2M1 mantissa;
4. overflow saturates to magnitude 6;
5. an all-zero block uses scale code 127 (scale 1), and negative zero is encoded as
   positive zero;
6. a final partial block uses the same rules and is not padded into the logical
   tensor length.

This implementation is a CPU correctness/decode reference. It is not a claim of a
native MXFP4 instruction path and its throughput must not be labeled native FP4
TOPS.

## GGUF IQ2/IQ3 decision

Phase 4 does not yet implement an IQ codec. Names such as `IQ2` and `IQ3` are not
complete formats: llama.cpp/GGUF defines concrete variants including `IQ2_XXS`,
`IQ2_XS`, `IQ3_XXS`, and `IQ3_S`, with variant-specific block structures, grids,
signs and scale metadata.

Implementing one from a textual summary or inventing a synthetic codebook would
violate the project's reporting contract. Each variant is therefore returned as
structured `unsupported` until all of the following are committed together:

- a pinned llama.cpp commit and GGML type name;
- the exact C block structure, byte layout, block element count and lookup tables;
- trusted pack/dequant test vectors produced by that pinned implementation;
- license/provenance review for copied lookup tables.

This is a deliberate specification gate, not a hardware capability statement.
