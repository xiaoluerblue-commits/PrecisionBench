# Design and roadmap completion audit

Audit baseline: repository revision `2d9c429` (2026-08-06). This document audits
repository evidence; it is not a hardware performance result and does not upgrade
an implementation merely because it cross-compiles for an Apple target.

## Status vocabulary and evidence boundary

| Status | Meaning |
|---|---|
| implemented + local verified | Portable code is exercised by local unit/integration/release smoke tests. |
| Apple compile-only | macOS code is present and `aarch64-apple-darwin` compilation succeeds, but no kernel was executed by this audit environment. |
| real-device unverified | The repository contains no successful versioned `full` archive from the required Apple Silicon classes. |
| evidence-gated unsupported | The project deliberately refuses a claim/API path until its semantic, ABI, or instruction-path evidence exists. |
| incomplete | A DESIGN requirement or roadmap completion condition lacks implementation or sufficient evidence. |

`scripts/validate_macos.py` and `docs/MACOS_VALIDATION.md` define a useful
platform gate, but no committed `validation-artifacts` or release-linked M1/M2
and M3/M4 manifests exist at this revision. Consequently Accelerate, MPS, every
custom Metal kernel, Metal timestamps, and Metal bandwidth remain real-device
unverified. A successful Apple target build is only compile evidence.
`scripts/verify_macos_archives.py` independently revalidates a candidate archive
pair instead of trusting manifest status, but the verifier itself is likewise
not hardware evidence and cannot replace producing those two archives.

## Phase-by-phase roadmap audit

### Phase 0 — benchmark infrastructure

Status: **implemented + local verified** for the stated Phase 0 scope.

| Requirement | Implementation evidence | Test/evidence | Remaining qualification |
|---|---|---|---|
| CLI and hardware summary | `src/cli.rs`, `src/hardware.rs`, `src/main.rs` | CLI integration tests exercise structured `info` | Apple-only device facts are compile-only. |
| CPU FP32 reference GEMM and validation | `src/backend/cpu_reference.rs`, `src/backend/data.rs` | unit tests and odd-shape CLI tests | This is a correctness baseline, not peak CPU throughput. |
| warm-up, raw samples and statistics | `src/benchmark/`, `src/report.rs` | percentile/statistics tests and schema-v4 integration tests | Raw samples remain authoritative as required. |
| JSON/CSV | `src/report.rs` | report integration tests | Implemented for benchmark reports in scope. |

The Phase 0 completion condition is met locally. This does not imply any Apple
backend platform gate.

### Phase 1A — Accelerate FP32

Status: **Apple compile-only; real-device unverified**.

- Requirement → implementation: `src/backend/accelerate.rs` links CBLAS SGEMM;
  backend selection and non-macOS structured unsupported are in
  `src/backend/mod.rs`.
- Correctness evidence: shared FP64 sampled oracle and odd-dimension macOS unit
  test exist; the Apple code compiles for `aarch64-apple-darwin`.
- Missing platform evidence: no archived M1/M2 odd + 4096 run and no archived
  M3/M4 odd + 4096 run. The roadmap completion condition is therefore not met.
- DESIGN drift/gap: Accelerate thread settings and QoS are not recorded. The
  implementation correctly avoids calling the result direct AMX performance.

### Phase 1B — Apple GPU standard precision

Status: **Apple compile-only; real-device unverified; partially evidence-gated**.

| Path | Code evidence | Semantic/correctness evidence | Platform/evidence status |
|---|---|---|---|
| MPS FP32 | `src/backend/mps.rs` | row-stride handling, FP32 oracle, synchronized command buffer | real-device unverified |
| custom Metal FP32 | `src/backend/metal.rs`, `shaders/gemm_fp32.metal` | odd non-tile and deterministic special-value test code, FP32 descriptor | special test Apple compile-only; real-device unverified |
| custom FP16 | same files | FP16 product rounding/FP32 accumulation plus special-value test code are explicit | special test Apple compile-only; real-device unverified |
| BF16 storage → FP32 compute | `src/backend/metal.rs`, BF16 shader and capability probe | BF16-rounded conversion oracle and special-value test code; descriptor says conversion/emulated | runtime support and tests real-device unverified |
| MPS FP16 | none | accumulator semantics are not exposed by the selected public API | evidence-gated unsupported/deferred |
| native BF16 matrix arithmetic | none claimed | capability record remains `unknown` | evidence-gated; not implemented |

Wall timing waits for completion and device timestamps are captured when the API
returns valid values. Actual timestamp availability and correctness have not been
confirmed on a real device. The phase is not complete because its platform gate
is absent and the roadmap intentionally defers MPS FP16.

### Phase 2A — experiment control

Status: **implemented + local verified** for control/report logic.

- Double stopping conditions and stop reasons: benchmark, bandwidth, decode and
  end-to-end runners; integration tests cover fixed samples and max-run behavior.
- Cyclic suite rotation, structured unsupported and compatibility-key drift
  groups: `src/suite.rs` and suite tests.
- Temperature is honestly `unknown`; throughput drift is only a signal.

Execution of Apple cases inside a suite remains real-device unverified, but the
portable orchestration completion condition is met.

### Phase 2B — bandwidth and plots

Status: **CPU implemented + local verified; Metal compile-only and real-device unverified**.

- CPU read/write/copy counted-traffic paths and byte rounding are implemented in
  `src/bandwidth.rs` and tested.
- Metal compute read/write and blit copy are in
  `src/backend/metal_bandwidth.rs`; synchronization, sentinel/checksum validation
  and device-time plumbing exist, but have no real-device archive.
- Bandwidth PNG uses per-sample counted GB/s and is tested headlessly.
- Reports call this counted algorithm traffic, not physical DRAM bandwidth.

The semantic separation gate is met. The Metal portion does not pass the platform
gate, so the phase as an Apple bandwidth deliverable is not fully complete.

### Phase 2C — minimum end-to-end scenario

Status: **CPU scenario implemented + local verified; Metal FP32 implemented + compile-only,
real-device unverified**.

`src/end_to_end.rs` includes fresh A/B/C allocation, deterministic input
generation, synchronous CPU GEMM and output consumption per sample; it has a
separate workload/comparison key and raw JSON/CSV samples. Tests confirm strict
separation from kernel GEMM. Host-to-device transfer is correctly marked not
applicable rather than free.

The Metal FP32 scenario explicitly times fresh host/shared A/B/C resources, shared-resource
population, encode/submit/wait, output readback copy and consumption. Pipeline compilation,
deallocation and validation are excluded. Reports distinguish synchronized wall samples from
all-or-none aligned command-buffer device samples and avoid discrete-GPU or bandwidth claims.
Linux verifies structured unsupported and Apple cross-compilation verifies the API surface;
the odd-shape real-device protocol case remains required for the platform gate.

### Phase 3 — INT8 and W4A16

Status: **CPU contracts implemented + local verified; Metal compile-only and
real-device unverified; phase completion gate not met**.

| Requirement/path | Evidence | Status |
|---|---|---|
| exact W8A8/INT32 | `src/format/int8.rs`, `src/backend/metal_w8a8.rs` | CPU oracle locally verified; Metal real-device unverified |
| W8A16 storage decode | `src/backend/cpu_w8a16.rs`, format contract/tests | implemented + local verified |
| W4A16 pack/dequant | `src/format/int4.rs` | implemented + local verified, including boundaries/non-finite rejection |
| fused W4A16 | `src/backend/metal_w4a16.rs` and shader | Apple compile-only; real-device unverified |
| descriptor fields | report quantization descriptor includes group size, scale and zero point | locally schema-tested |

Odd/small reference tests exist. The required sampled large-matrix and real
Apple Silicon evidence does not; 4096 cases are only present in the validation
plan. Therefore the Phase 3 completion condition must not be marked passed.

### Phase 4 — standardized low-bit formats

Status: **format/CPU decode implemented + local verified; fused Metal compile-only;
remaining variants and MLX evidence-gated**.

- OCP MXFP4 v1.0 layout, conversion policy, CPU decode and fused Metal path are
  implemented with exact format tests. Metal execution is real-device unverified.
- GGML IQ2_XXS and IQ3_XXS are pinned to llama.cpp commit
  `c8e03ce8122b7af76f836d53efde6df1ce5ec437`; block layouts, copied-table
  fingerprints, upstream-generated offline vectors, multi-block CPU decode and
  decode-only measurements are locally verified.
- IQ2_XXS/IQ3_XXS fused Metal kernels preserve complete blocks, decode at point
  of use and avoid a GPU dequantized-weight buffer. They are Apple compile-only.
- IQ2_XS, IQ3_S and any other IQ variants remain structured unsupported until
  separately pinned. This is correct evidence gating, not completion.
- MLX v0.32.0 has no stable C ABI used here. `--backend mlx` is deliberately
  structured unsupported even with the feature enabled; ADR 0003 defines the
  missing adapter/materialization/synchronization evidence.
- NVFP4 is not implemented or claimed. The implemented format is specifically
  OCP MXFP4, not a generic FP4/native path.

Phase 4's no-ambiguous-name/no-native-TOPS semantic gate is met. Its broad
roadmap scope is not fully complete because Metal lacks platform evidence and
the explicitly optional MLX path remains unavailable.

## Cross-cutting DESIGN contract audit

### Satisfied with local evidence

- Workload kinds are separated: GEMM, decode, fused decode-GEMM descriptors,
  bandwidth, and CPU end-to-end.
- Algorithmic/equivalent operation rates are not presented as native low-bit
  hardware TOPS.
- GPU code synchronizes command buffers; wall and optional device samples are
  separate.
- Raw samples, raw-sample percentiles, trimmed mean, stop reasons and validation
  metrics are serialized.
- Bandwidth byte accounting is explicitly algorithmic/counted traffic.
- Compatibility-key compare rejects incompatible workload/timing/type/schema or
  invalid validation inputs.
- Hardware discovery prefers unknown over guessed GPU cores/bandwidth, and BF16
  capability is evidence-layered.
- Activation datatype is a first-class backend/report/comparison-key field for
  every GEMM path; schema validation and compatibility checks require it independently
  of compute prose and quantization activation bits.
- Backend lifecycle is explicit: factory/constructors perform capability probing
  and preparation outside timing; every warm-up and wall sample covers
  `execute` plus `synchronize`; validation follows all samples. CPU and GPU
  state machines reject duplicate/missing transitions, and a Metal command
  buffer remains owned until synchronization. GPU lifecycle execution remains
  real-device unverified.

### Incomplete or contradictory against DESIGN

1. **No repository real-device evidence.** The validation protocol exists, but
   neither required hardware-class full manifest is present or linked from a
   release record. No Apple phase passes the platform gate.
2. **Special floating-value Apple execution evidence is incomplete.** DESIGN now
   defines NaN, signed-zero, infinity and finite comparison policy; reusable
   validation, CPU FP32, FP16/BF16 conversion, and custom Metal odd-shape tests
   exist. CPU tests are locally verified; Metal tests are wired into the `full`
   real-device protocol as a strict archived Cargo-test case, but remain only Apple
   compile-checked and have no real-device execution archive. Special values are
   deliberately excluded from performance samples.
3. **Accelerate execution-context evidence is best-effort.** Schema v7 records
   calling-thread pthread QoS and explicitly marks internal worker count unknown
   and control uncontrolled; no stable public Accelerate API exposes worker count/QoS.
4. **Power state is best-effort rather than guaranteed.** Schema v7 ordinary reports
   query current power source and Low Power Mode with public `pmset` output and preserve
   unknown/source/reason. This does not lock power state during a run.
5. **Metal end-to-end lacks real-device evidence.** The FP32 implementation includes
   fresh host/shared resources, explicit resource population, synchronized execution,
   host readback copy and consumption, but remains Apple compile-only.
6. **Default ranking is not a completed product surface.** Compatibility and
   compare protections exist, but the project does not yet publish a default
   cross-format ranking—which is appropriate while Apple platform gates remain
   open.

## Evidence required to close the remaining roadmap

1. Produce and retain successful `full` protocol archives from at least one
   M1/M2 and one M3/M4 machine, including environment, manifest, logs and raw
   reports. Unsupported cases remain incomplete rather than passed.
2. Investigate every real-device failure before updating phase labels; confirm
   Metal runtime shader compilation, numerical validation, complete device-time
   vectors and 4096 smoke allocation/execution.
3. Run the `full` protocol on both required Apple hardware classes and retain the
   strict standard-float zero/extreme/special-value Metal test logs; keep them
   outside performance samples.
4. Verify per-report power/QoS observations in the retained real-device archives;
   unknown observations remain valid evidence but limit controlled comparison.
5. Run and archive the Metal FP32 end-to-end odd-shape protocol case on required Mac classes.
6. Keep MPS FP16, native BF16, MLX and unpinned IQ variants unsupported until
   their API/ABI/arithmetic evidence gates are independently satisfied.

Until these items are closed, PrecisionBench is a substantial locally verified
benchmark implementation with compile-checked Apple backends—not a completed,
hardware-validated realization of every DESIGN and ROADMAP goal.
