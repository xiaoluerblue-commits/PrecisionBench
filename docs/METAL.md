# Metal backend implementation note

The `custom-metal-fp32` backend is an auditable correctness and research baseline. It compiles
`shaders/gemm_fp32.metal` with the system Metal runtime through `metal-rs 0.33`. It is neither an
MPS kernel nor evidence of a particular undocumented matrix instruction path.

Each output element is assigned to one grid thread. The shader performs a scalar FP32 fused
multiply-add loop over K and checks M/N bounds, so odd and non-tile-aligned shapes are supported.
Pipeline compilation, buffer allocation, and deterministic input generation happen before warm-up
and formal timing. Inputs and output use shared storage on Apple Silicon.

The reported synchronized wall sample starts before command encoding and ends after
`waitUntilCompleted`. When Metal returns finite `GPUStartTime` and `GPUEndTime` values, their
difference is stored as a separate device sample and summarized independently. Device samples are
either complete and one-to-one with wall samples or omitted; the two timing scopes are never mixed.

Validation reads the synchronized shared output and uses the same deterministic FP64 reference and
FP32 tolerance as other FP32 backends. A macOS-only test covers M=7, N=9, K=5. Cross-compilation
checks API compatibility, but real-device acceptance remains outstanding and must record the Mac
model, macOS version, Xcode/SDK version, and command-buffer timestamp availability.

Known limitations:

- The scalar kernel is intentionally simple and is not expected to approach MPS performance.
- FP16 is unsupported until its compute/accumulator contract and tolerance tests are implemented.
- Runtime shader compilation requires a functioning system Metal compiler API.
- Command-buffer timestamps cover the command buffer's GPU interval, not CPU submission or wait.
