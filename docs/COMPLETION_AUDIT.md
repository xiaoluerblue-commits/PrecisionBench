# Design and roadmap completion audit

Audit baseline: the repository state containing this document (2026-08-07). This
document audits repository evidence; it is not a hardware performance result and does not upgrade
an implementation merely because it cross-compiles for an Apple target.

## Status vocabulary and evidence boundary

| Status | Meaning |
|---|---|
| implemented + local verified | Portable code is exercised by local unit/integration/release smoke tests. |
| Apple compile-only | macOS code is present and `aarch64-apple-darwin` compilation succeeds, but no kernel was executed by this audit environment. |
| M3 Pro working-tree verified | The 32-case protocol-v2 full gate executed successfully on the local M3 Pro, but a dirty working tree prevents treating it as a release archive. |
| real-device unverified | The repository contains no successful versioned `full` archive from the required Apple Silicon classes. |
| evidence-gated unsupported | The project deliberately refuses a claim/API path until its semantic, ABI, or instruction-path evidence exists. |
| incomplete | A DESIGN requirement or roadmap completion condition lacks implementation or sufficient evidence. |

`scripts/validate_macos.py` and `docs/MACOS_VALIDATION.md` define a 32-case
`full` platform gate (manifest protocol v2). On 2026-08-07 the current working
tree passed all 32 cases on an Apple M3 Pro under AC power with Low Power Mode
off, including complete Metal device timestamps. This is real-device functional
evidence, but the archive records a dirty tree because the run includes fixes
found during this audit. No retained/release-linked clean M1/M2 plus M3/M4 pair
exists at this revision, so the overall platform gate remains incomplete.

At this baseline the portable suite contains 85 passing Rust tests and the offline
archive verifier contains 10 passing Python tests. Those counts
are evidence for the locally exercised contracts only; they are not Apple execution
evidence and do not close a platform gate.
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
| warm-up, raw samples and statistics | `src/benchmark/`, `src/report.rs` | percentile/statistics tests and schema-v8 integration tests | Raw samples remain authoritative as required. |
| JSON/CSV | `src/report.rs` | report integration tests | Implemented for benchmark reports in scope. |

The Phase 0 completion condition is met locally. This does not imply any Apple
backend platform gate.

### Phase 1A — Accelerate FP32

Status: **M3 Pro working-tree verified; clean dual-class platform gate incomplete**.

- Requirement → implementation: `src/backend/accelerate.rs` links CBLAS SGEMM;
  backend selection and non-macOS structured unsupported are in
  `src/backend/mod.rs`.
- Correctness evidence: shared FP64 sampled oracle and odd-dimension macOS unit
  test exist; the Apple code compiles for `aarch64-apple-darwin`.
- Platform evidence: the M3 Pro odd + 4096 cases passed in the 32-case working-tree
  archive. A clean M3/M4 release archive and the required M1/M2 archive are still
  missing, so the roadmap completion condition is not met.
- Execution context: schema v8 records calling-thread pthread QoS while preserving
  the internal worker count as unknown and thread control as uncontrolled. The
  implementation correctly avoids calling the result direct AMX performance.

### Phase 1B — Apple GPU standard precision

Status: **M3 Pro working-tree verified; dual-class gate incomplete; partially evidence-gated**.

| Path | Code evidence | Semantic/correctness evidence | Platform/evidence status |
|---|---|---|---|
| MPS FP32 | `src/backend/mps.rs` | row-stride handling, FP32 oracle, synchronized command buffer | M3 Pro odd + 4096 passed |
| custom Metal FP32 | `src/backend/metal.rs`, `shaders/gemm_fp32.metal` | odd non-tile and deterministic special-value test code, FP32 descriptor | M3 Pro odd + 4096 + special values passed |
| custom FP16 | same files | explicit FP16 product rounding/FP32 accumulation and special-value tests | M3 Pro odd + 4096 + special values passed |
| BF16 storage → FP32 compute | `src/backend/metal.rs`, BF16 shader and capability probe | BF16-rounded conversion oracle; descriptor says conversion/emulated | M3 Pro runtime probe, odd + 4096 + special values passed |
| MPS FP16 | none | accumulator semantics are not exposed by the selected public API | evidence-gated unsupported/deferred |
| native BF16 matrix arithmetic | none claimed | capability record remains `unknown` | evidence-gated; not implemented |

Wall timing waits for completion and device timestamps are captured when the API
returns valid values. The M3 Pro reports contained complete aligned timestamps.
The phase is not complete because the clean dual-class platform gate is absent.
MPS FP16 remains evidence-gated/deferred but is not a completion
condition for this phase.

### Phase 2A — experiment control

Status: **implemented + local verified** for control/report logic.

- Double stopping conditions and stop reasons: benchmark, bandwidth, decode and
  end-to-end runners; integration tests cover fixed samples and max-run behavior.
- Cyclic suite rotation, structured unsupported and compatibility-key drift
  groups: `src/suite.rs` and suite tests.
- Temperature is honestly `unknown`; throughput drift is only a signal.
- Schema v8 ordinary reports best-effort observe power source and Low Power
  Mode with source/reason evidence. Accelerate reports calling-thread QoS while
  explicitly preserving internal worker count as unknown and thread control as
  uncontrolled.

Execution of Apple cases inside a suite remains real-device unverified, but the
portable orchestration completion condition is met.

### Phase 2B — bandwidth and plots

Status: **CPU local verified; Metal M3 Pro working-tree verified; dual-class gate incomplete**.

- CPU read/write/copy counted-traffic paths and byte rounding are implemented in
  `src/bandwidth.rs` and tested.
- Metal compute read/write and blit copy are in
  `src/backend/metal_bandwidth.rs`; synchronization, sentinel/checksum validation
  and device-time plumbing passed read/write/copy validation on the M3 Pro.
- Bandwidth PNG uses per-sample counted GB/s and is tested headlessly.
- Reports call this counted algorithm traffic, not physical DRAM bandwidth.

The semantic separation gate is met. The Metal portion does not pass the platform
gate, so the phase as an Apple bandwidth deliverable is not fully complete.

### Phase 2C — minimum end-to-end scenario

Status: **CPU local verified; Metal FP32 M3 Pro odd-shape working-tree verified**.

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
the odd-shape protocol case passed on M3 Pro; a clean dual-class archive pair remains required.

### Phase 3 — INT8 and W4A16

Status: **CPU contracts local verified; Metal M3 Pro working-tree verified;
phase completion gate not met**.

| Requirement/path | Evidence | Status |
|---|---|---|
| exact W8A8/INT32 | `src/format/int8.rs`, `src/backend/metal_w8a8.rs` | CPU oracle local; M3 Pro odd + 4096 passed |
| W8A16 storage decode | `src/backend/cpu_w8a16.rs`, format contract/tests | implemented + local verified |
| W4A16 pack/dequant | `src/format/int4.rs` | implemented + local verified, including boundaries/non-finite rejection |
| fused W4A16 | `src/backend/metal_w4a16.rs` and shader | M3 Pro odd + 4096 passed |
| descriptor fields | report quantization descriptor includes group size, scale and zero point | locally schema-tested |

Odd/small reference tests exist. The required sampled large-matrix and real
Apple Silicon evidence does not; 4096 cases are only present in the validation
plan. Therefore the Phase 3 completion condition must not be marked passed.

### Phase 4 — standardized low-bit formats

Status: **format/CPU decode local verified; fused Metal M3 Pro working-tree verified;
remaining variants and MLX evidence-gated**.

- OCP MXFP4 v1.0 layout, conversion policy, CPU decode and fused Metal path are
  implemented with exact format tests. Metal odd + 4096 execution passed on M3 Pro.
- GGML IQ2_XXS and IQ3_XXS are pinned to llama.cpp commit
  `c8e03ce8122b7af76f836d53efde6df1ce5ec437`; block layouts, copied-table
  fingerprints, upstream-generated offline vectors, multi-block CPU decode and
  decode-only measurements are locally verified.
- IQ2_XXS/IQ3_XXS fused Metal kernels preserve complete blocks, decode at point
  of use and avoid a GPU dequantized-weight buffer. Both passed odd + 4096 on M3 Pro.
- IQ2_XS, IQ3_S and any other IQ variants remain structured unsupported until
  separately pinned. This is correct evidence gating, not completion.
- MLX v0.32.0 has no stable C ABI used here. `--backend mlx` is deliberately
  structured unsupported even with the feature enabled; ADR 0003 defines the
  missing adapter/materialization/synchronization evidence.
- NVFP4 is not implemented or claimed. The implemented format is specifically
  OCP MXFP4, not a generic FP4/native path.

Phase 4's no-ambiguous-name/no-native-TOPS semantic gate is met. Its roadmap
scope is not fully complete because the clean dual-class platform evidence is absent. The optional
MLX path remains evidence-gated and is not a phase completion condition.

## Cross-cutting DESIGN contract audit

### Satisfied with local evidence

- Workload kinds are separated: GEMM, decode, fused decode-GEMM descriptors,
  bandwidth, and CPU/Metal end-to-end.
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
  buffer remains owned until synchronization. GPU lifecycle execution passed on
  the M3 Pro; clean dual-class evidence remains incomplete.
- Schema v8 execution context is implemented best-effort: ordinary reports
  preserve observed/unknown power source and Low Power Mode with source and
  reason; Accelerate additionally records calling-thread pthread QoS and does
  not invent internal worker information.

### Remaining qualification and product deferrals

1. **No release-grade archive pair.** The local M3 Pro working-tree archive passes,
   but neither a clean M3/M4 archive nor the required same-revision M1/M2 archive
   is linked from a release record. No Apple phase passes the full platform gate.
2. **Special floating-value Apple execution evidence is single-class.** DESIGN now
   defines NaN, signed-zero, infinity and finite comparison policy; reusable
   validation, CPU FP32, FP16/BF16 conversion, and custom Metal odd-shape tests
   exist. CPU tests are locally verified; Metal tests are wired into the `full`
   real-device protocol as a strict archived Cargo-test case and passed on M3 Pro;
   M1/M2 and clean release evidence remain absent. Special values are
   deliberately excluded from performance samples.
3. **Accelerate execution-context evidence is best-effort.** Schema v8 records
   calling-thread pthread QoS and explicitly marks internal worker count unknown
   and control uncontrolled; no stable public Accelerate API exposes worker count/QoS.
4. **Power state is best-effort rather than guaranteed.** Schema v8 ordinary reports
   query current power source and Low Power Mode with public `pmset` output and preserve
   unknown/source/reason. This does not lock power state during a run.
5. **Metal end-to-end lacks dual-class release evidence.** The FP32 implementation includes
   fresh host/shared resources, explicit resource population, synchronized execution,
   host readback copy and consumption, and its odd case passed on M3 Pro.
6. **Default ranking remains a non-blocking product deferral.** Compatibility and
   compare protections exist, but the project does not yet publish a default
   cross-format ranking—which is appropriate while Apple platform gates remain
   open.

## Exact evidence required to close the remaining roadmap

The following list is exhaustive for closing the current roadmap's remaining
platform evidence gates; implementation is not a substitute for any listed evidence:

1. Retain one successful manifest-protocol-v2 `full` archive from an M1/M2 Mac
   and one from an M3/M4 Mac. Each archive must contain all 32 cases,
   `environment.json`, `info.json`, `manifest.json`, complete logs, and raw
   schema-v8 reports. Any failed or unsupported case leaves that machine-class
   gate incomplete.
2. In both archives, all 11 odd-shape GEMM/decode-GEMM cases and all 11 single-run
   4096 smoke cases must execute and validate. This is the required runtime
   evidence for Accelerate, MPS FP32, Metal FP32/FP16/BF16-storage, W8A8,
   W4A16, MXFP4, IQ2_XXS, IQ3_XXS, and CPU W8A16 in the protocol context.
3. In both archives, Metal read, write, and blit-copy cases must pass sentinel or
   checksum validation with non-empty wall samples. Where command-buffer device
   timestamps are reported, vectors must be complete and aligned with wall
   samples; timestamp absence must remain explicit rather than synthesized.
4. In both archives, the strict out-of-band Metal standard-float special-value
   Cargo test must pass and retain its log. NaN, signed-zero, infinity, and finite
   extremes remain excluded from performance samples.
5. In both archives, the Metal FP32 end-to-end odd-shape case must pass with its
   fresh-resource/population/submit-wait/readback scope, validation, raw wall
   samples, and all-or-none aligned device samples.
6. In both archives, all four CPU decode cases must execute and validate, and
   every ordinary report must pass schema-v8 workload, activation datatype,
   operation semantics/unit, raw-sample, validation, and execution-context
   checks performed by the protocol.
7. Review the retained per-report power-source/Low-Power-Mode observations and
   Accelerate calling-thread QoS evidence. Unknown is honest and accepted by the
   schema, but differing or uncontrolled observations limit comparability and
   must not be rewritten as controlled conditions.

The following capabilities remain deliberately unsupported/deferred but do not
block closure of the current roadmap: MPS FP16, native BF16 matrix arithmetic,
executable MLX, NVFP4, and unpinned IQ variants. Enabling any of them requires
separate API, ABI, arithmetic instruction-path, correctness, and real-device
evidence; the 32-case gate creates no implicit claim for them.

Until these items are closed, PrecisionBench is a substantial locally verified
benchmark implementation with compile-checked Apple backends—not a completed,
hardware-validated realization of every DESIGN and ROADMAP goal.
