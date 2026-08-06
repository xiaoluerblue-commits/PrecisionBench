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

The measurable `cpu-w8a16` backend performs quantization, scale construction,
activation conversion, and all allocation during backend preparation. A formal
sample contains only allocation-free decode, FP32 multiply/accumulation, and
synchronous output consumption. Its `2*M*N*K` rate is equivalent algorithmic
decode-compute throughput, not an executed INT8 operation count.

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

## GGML IQ2_XXS

The CPU decode reference is pinned to `GGML_TYPE_IQ2_XXS` at official
ggml-org/llama.cpp commit
`c8e03ce8122b7af76f836d53efde6df1ce5ec437`. It does not mean generic `IQ2`,
and it does not claim a native two-bit arithmetic path.

The authoritative definitions at that commit are:

- `ggml/src/ggml-common.h`: `QK_K`, `block_iq2_xxs`, `kmask_iq2xs`,
  `ksigns_iq2xs`, and `iq2xxs_grid`;
- `ggml/src/ggml-quants.c`: generic `dequantize_row_iq2_xxs`;
- `ggml/include/ggml.h`: enum value `GGML_TYPE_IQ2_XXS`.

The serialized block contains 256 values in 66 little-endian bytes:

```text
offset  size  field
0       2     IEEE-754 binary16 super-block scale d
2       64    uint16 little-endian qs[32]
```

Each consecutive four `qs` words describes 32 outputs. Viewed as eight bytes,
bytes 0..3 select four eight-element entries from the 256-entry `iq2xxs_grid`.
Bytes 4..7 form a little-endian metadata word: four seven-bit indices select
sign masks at bit offsets 0, 7, 14 and 21; bits 28..31 encode the group scale.
For group metadata `m`, the multiplier is
`fp16(d) * (0.5 + (m >> 28)) * 0.25`. Grid bytes have unsigned magnitudes 8, 25
or 43, with signs applied by the selected mask.

The checked-in test vector uses scale bits `0x3c00` and constructs each 8-byte
group `g=0..7` as follows (all byte storage is little-endian):

```text
indices = [g*31, 255-g*17, g*19+7, g*29+3] modulo 256
metadata = ((g+1) << 28)
         | ((g*17 & 127) << 0)
         | (((g*23+1) & 127) << 7)
         | (((g*31+2) & 127) << 14)
         | (((g*43+3) & 127) << 21)
```

It was passed to the pinned upstream `dequantize_row_iq2_xxs`. The resulting 256
little-endian `f32::to_bits` words have FNV-1a-64 fingerprint
`505fd4252d6b93d2`; selected exact words are also committed in the Rust test.
This makes tests offline and reproducible while preserving an independent
upstream oracle at the evidence boundary.

The copied sign table and 256-entry grid remain under upstream's MIT license;
provenance and the license notice are in `docs/THIRD_PARTY.md`.
The test suite additionally fingerprints all 2048 little-endian grid bytes as
FNV-1a-64 `bb4ee025b5ac6e8e` and the 128 sign bytes as
`f19ba8f8c3292ba5`, computed independently from the pinned C arrays, so entries
not selected by the decode vector are still evidence-locked.

## GGML IQ3_XXS

The CPU decoder is pinned to `GGML_TYPE_IQ3_XXS` at the same llama.cpp commit
`c8e03ce8122b7af76f836d53efde6df1ce5ec437`. A block contains 256 values in
98 bytes: little-endian FP16 `d`, followed by `qs[96]`. `qs[0..64]` contains
eight byte-sized indices per 32 outputs into the 256-entry `iq3xxs_grid`; each
grid entry supplies four unsigned magnitudes. `qs[64..96]` contains one
little-endian metadata u32 per 32 outputs. Its four seven-bit sign indices use
the shared `ksigns_iq2xs`; bits 28..31 select multiplier
`fp16(d) * (0.5 + high_nibble) * 0.5`.

The offline vector uses `d=1`, deterministic grid indices
`group*29 + lane*37 + 3 (mod 256)`, and the documented IQ sign/group-scale
metadata recipe. It was decoded by the pinned upstream
`dequantize_row_iq3_xxs`; its 256 little-endian FP32 words have FNV-1a-64
fingerprint `c252cdfdc103847a`, with selected exact words checked in tests.
The complete copied grid's 1024 little-endian bytes have FNV-1a-64 fingerprint
`dfa5dc83d6a155d5`. This is software decode-only
and makes no native 3-bit arithmetic or TOPS claim.

`IQ2_XS` and `IQ3_S` remain structured `unsupported`; each requires its own
pinned layout, tables, license review, and upstream vector.
