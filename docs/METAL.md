# Metal backend implementation note

The `custom-metal-fp32`, `custom-metal-fp16-fp32-accumulate`, and
`custom-metal-w8a8-i32` backends are auditable correctness and research baselines. They compile
their shader source with the system Metal runtime through `metal-rs 0.33`. They are neither an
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
- The W8A8 kernel reads signed INT8 A/B, performs scalar integer multiplication,
  and accumulates exact INT32 output in a prechecked non-overflow domain. It
  shares the command error, synchronized-wall, and optional device-time path
  with the floating-point kernels; it makes no instruction-selection claim.
- The FP16 path stores operands and rounds each multiplication as FP16, then converts each product
  into an FP32 accumulator. Its validation reference uses FP16-rounded operands and a fixed 3%
  relative tolerance with a conservative K-scaled absolute bound. It has an odd-shape macOS test,
  but remains unverified until run on Apple hardware.
- Metal blit copy counts one source read plus one destination write per allocated byte. The compute
  read kernel traverses every allocated `u64` and writes one wrapping checksum per grid thread;
  validation reproduces every partition on the CPU, so the read cannot be discarded. The compute
  write kernel changes its sequence value every warm-up and measured run, writes a deterministic
  index-dependent pattern, and validates first/middle/last sentinels after synchronization. Read and
  write each count exactly one allocated working set. A non-eight-byte-aligned request is rounded up
  to a complete `u64`, with requested and allocated byte counts both reported. All three paths record
  synchronized wall samples and command-buffer device samples independently and never describe
  counted traffic as counter-observed DRAM traffic. Users control `--bytes` and must choose a working
  set materially larger than the cache relevant to their experiment.
- Runtime shader compilation requires a functioning system Metal compiler API.
- Command-buffer timestamps cover the command buffer's GPU interval, not CPU submission or wait.
- A command buffer whose final status is not `Completed` fails the benchmark; failed work is never
  retained as a latency sample.

## OCP MXFP4 decode-compute

`custom-metal-ocp-mxfp4-fused` consumes the canonical `MxFp4Tensor` layout defined in
`FORMAT_SPECIFICATIONS.md`: E2M1 elements packed low nibble first, one E8M0 scale for each
consecutive row-major block of 32 KxN weight elements. Partial final blocks and odd M/N/K are
supported. The shader decodes each weight at point of use, multiplies it with an FP16 activation
converted to FP32, and accumulates in FP32. It never materializes a full dequantized weight matrix.

Quantization, buffer allocation/upload, shader compilation, and pipeline creation are outside the
timed region. Synchronized wall time and optional command-buffer device time follow the protocol
above. Validation uses the CPU `MxFp4Tensor::decode()` result as its oracle; the macOS-only test uses
M=7, N=9, K=35, covering odd packing and a partial block32.

This is software decode-compute and its `2*M*N*K/time` result is algorithmic/equivalent throughput.
It is not evidence of native Apple FP4, MXFP4, or NVIDIA NVFP4 arithmetic. Real Apple Silicon
acceptance is still outstanding.

## Pinned GGML IQ2_XXS decode-compute

`custom-metal-ggml-iq2-xxs-fused` consumes only complete 66-byte
`block_iq2_xxs` blocks from the llama.cpp commit pinned in
`FORMAT_SPECIFICATIONS.md`. Linear row-major KxN weights may end inside the
final physical block; padded values are never included in logical work. The
exact 256-entry grid and 128-entry sign tables used by the CPU oracle are
uploaded as separate read-only buffers, rather than duplicated or approximated
in shader source. The first generated block is the checked-in upstream oracle
vector, making Metal validation cross the pinned evidence boundary.

The shader decodes grid index, seven-bit sign index, four-bit group scale and
FP16 block scale at point of use. It multiplies the result by an FP16 activation
converted to FP32 and accumulates in FP32; it never allocates a complete
dequantized KxN matrix. Allocation, deterministic encoded-block construction,
table upload and CPU decode oracle construction occur before timing. Wall and
device samples follow the common synchronized protocol.

The macOS test uses M=7, N=9, K=35, exercising odd/non-tile dimensions and a
partial final IQ block. This remains implemented/unverified until exercised on
real Apple Silicon. Its `2*M*N*K/time` is equivalent logical decode-compute
throughput, never native IQ2 or two-bit TOPS.
