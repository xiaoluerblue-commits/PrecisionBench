# PrecisionBench agent guide

PrecisionBench measures numerical kernels with explicit semantics. Never report a storage format as a native arithmetic capability unless the executed instruction path is demonstrated.

## Read first

1. `docs/DESIGN.md` — benchmark taxonomy, timing, statistics, validation, and reporting contract.
2. `docs/ROADMAP.md` — phased implementation and acceptance gates.
3. `README.md` — current user-visible support; keep it honest.

## Repository map

- `src/cli.rs`: public CLI contract.
- `src/benchmark/`: runner and statistics; raw samples are authoritative.
- `src/backend/`: backend traits and implementations.
- `src/hardware.rs`: best-effort facts only; unknown is preferable to guessed SKU data.
- `src/report.rs`: versioned report schema and exporters.
- `tests/`: behavior and report compatibility tests.

## Engineering rules

- Keep Linux builds working for CI; gate Apple APIs with `cfg(target_os = "macos")`.
- Distinguish storage datatype, compute datatype, accumulator datatype, backend, and execution mode.
- GPU timing must synchronize actual work and, when available, report GPU time separately from wall time.
- Never call `(A bytes + B bytes + C bytes) / GEMM time` physical memory bandwidth.
- New kernels require a small deterministic reference test, odd/non-tile-aligned dimensions, and documented error tolerances.
- Unsupported capability must produce a clear error or `unsupported`, never a silent fallback.
- Preserve raw latency samples in JSON. Percentiles use raw samples; trimmed mean is a separate statistic.
- Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` before committing.

## Current scope

`cpu-reference` is a deliberately simple FP32 correctness baseline. macOS also has
an Accelerate CBLAS SGEMM backend; call it a system-library CPU path, never a direct
AMX measurement. MPS FP32 and custom Metal FP32, FP16-product/FP32-accumulate,
BF16-storage/FP32-compute, W8A8/INT32, W4A16, and OCP MXFP4 paths are implemented
but still require real Apple Silicon validation. CPU decode references cover W4A16,
OCP MXFP4, and the pinned GGML IQ2_XXS layout. Treat all custom low-bit Metal paths
as software decode-compute unless independently demonstrated otherwise.
