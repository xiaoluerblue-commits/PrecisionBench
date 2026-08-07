# Roadmap

## 执行原则与依赖

路线按“测量基础 → 标准精度基线 → 独立带宽 → 标准量化 → 特殊格式”推进。后续阶段可以设计并行，但只有依赖阶段的验收门通过后，结果才能进入默认排名。

每个批次均需通过四个门：

1. `semantic gate`：storage/activation/compute/accumulator、执行模式和计时范围完整；
2. `correctness gate`：reference、非对齐尺寸和格式边界测试通过；
3. `measurement gate`：真实工作同步，原始样本和停止原因入报告；
4. `platform gate`：Linux CI 构建，macOS 对应硬件实测。未经过 Mac 的实现只能标为 implemented/unverified。

Apple Silicon platform gate 使用 [`MACOS_VALIDATION.md`](MACOS_VALIDATION.md) 的
versioned manifest 协议：M1/M2 与 M3/M4 各需至少一份 full 归档；unsupported 是能力
证据但不计作通过，Linux dry-run 和 Apple target 交叉编译均不构成实机验证。
两份候选归档必须再由 `scripts/verify_macos_archives.py` 离线重验固定 case 矩阵和原始
报告证据；manifest 自称 passed 不能单独关闭 platform gate。

## Phase 0 — 基准基础设施（已完成）

- CLI 与硬件摘要；
- CPU reference FP32 GEMM；
- warm-up、原始样本、统计摘要；
- 抽样正确性验证；
- JSON/CSV 报告与测试。
- 显式 backend lifecycle：factory preparation、`execute`、`synchronize`、样本后 validation；
  portable CPU 状态机已本地验证，Metal pending command-buffer 状态机已在 M3 Pro 实机验证。

完成条件：release smoke test 可运行，统计有单元测试，报告明确标识 reference backend。

## Phase 1A — Apple CPU 系统库（M3 Pro 已验证，双硬件类门禁待完成）

- Accelerate CBLAS FP32 SGEMM；
- `auto/reference/accelerate` 显式后端选择；
- 非 macOS 返回结构化 unsupported，不静默冒充；
- 通用矩阵数据与 FP64 抽样 reference 验证。

完成条件：M1/M2 与 M3/M4 两类机器至少各一台通过奇数维度正确性与 4096 方阵 smoke test，并记录 macOS 版本。不得将其直接命名为 AMX benchmark。

## Phase 1B — Apple GPU 标准精度（M3 Pro 已验证，双硬件类门禁待完成）

- MPS FP32 library baseline（M3 Pro 实机通过）；FP16 因公开 API 不暴露累加类型而暂缓；
- Metal FP32 与 FP16/FP32 accumulator 可审计 kernel（M3 Pro 实机通过）；
- synchronized wall time 与 command-buffer device time（M3 Pro 报告已确认完整时间戳）；
- capability probing 和非整 tile 尺寸验证。
- 标准 FP32、FP16 与 BF16 conversion 路径具有计时外零/极值/NaN/Inf policy 和
  确定性 odd-shape correctness tests（CPU 本地验证；Metal 测试已纳入 full 实机
  严格门禁并归档日志；M3 Pro 已通过，M1/M2 待执行）。

BF16 storage/FP32 compute 路径已实现：后端创建时运行时编译 MSL 3.1 `bfloat`
GEMM 并创建 pipeline，失败即 structured unsupported；shader 将 BF16 operand
显式转换为 FP32 后执行 FP32 FMA/accumulation。它具备 BF16 round-to-nearest-even
CPU oracle、奇数尺寸验证和 wall/device 双计时，并已在 M3 Pro 实机通过。
原生 BF16 矩阵算术保持 `unknown`，该结果不得标记为 native BF16 compute。详见
[ADR 0002](adr/0002-bf16-capability-evidence.md)。

完成条件：对 CPU reference 通过误差测试；公开记录 SDK/API；不同计时范围不能混排。

## Phase 2A — 实验控制（已实现）

- `min-runs + min-duration + max-runs` 双停止条件；
- 报告实际样本时长与停止原因；
- `suite` 多后端循环轮转、实际顺序记录与结构化 unsupported；
- 按严格兼容键分组的前后吞吐趋势与 10% 潜在热漂移信号；
- 无公开温度来源时明确记录 `unknown`，不从吞吐反推温度。

## Phase 2B — 独立带宽与图表（CPU/报告及 M3 Pro Metal 已验证）

- 大工作集 Metal read/write compute workload 与 blit copy（M3 Pro 实机通过）；
- CPU streaming read/write/copy reference（已实现，算法字节语义）；
- suite 轮转顺序和热漂移检测；
- bandwidth 逐样本 PNG 派生图表（已实现）。

完成条件：带宽指标与 GEMM effective traffic 在 schema 和 UI 中完全分离。

## Phase 2C — 最小 End-to-end 场景（CPU 与 M3 Pro Metal odd-shape 已验证）

- 独立 `end-to-end-cpu-gemm` workload 与 compatibility key；
- 每轮包含 A/B/C 分配、确定性 FP32 输入生成、同步 reference GEMM 和输出消费；
- 结构化记录 transfer 不适用，以及 deallocation/validation 排除边界；
- 双停止条件、原始 wall samples、FP64 抽样验证和 JSON/CSV 导出。
- 独立 `end-to-end-metal-gemm` FP32 场景，每轮包含 fresh host/shared resources、
  shared-resource population、encode/submit/wait、readback copy 与消费；pipeline 编译排除；
- Metal synchronized wall 与全有或全无、逐轮对齐的 command-buffer device samples，
  并明确统一内存 shared resource 不是 PCIe/DMA 或物理带宽测量。

完成条件：不能与 kernel-only GEMM 混排；effective operation rate 不宣传为 kernel
throughput，allocation/copy bytes 不宣传为带宽。Metal 路径须在真实 Apple Silicon 上通过
odd-shape protocol case 后才满足 platform gate。

## Phase 3 — INT8 与 W4A16

- W8A8/INT32 与 storage-decode 模式；
- group-wise signed W4A16 pack/decode/reference；
- fused Metal decode-gemm；
- group size、scale、zero point 入报告。

完成条件：完整小矩阵和抽样大矩阵验证；融合与非融合时间边界清晰。

依赖：Phase 1B 的 Metal pipeline、双计时和 validation harness，以及 Phase 2B 的独立 bandwidth 语义。

实现状态：W8A8/INT32 exact reference 与 custom Metal integer kernel、group-wise signed W4A16 reference 与 fused custom Metal
decode-GEMM 已实现（packed nibble + per-column K-group FP32 scale + FP16
activation + FP32 accumulation），并已在 M3 Pro odd + 4096 case 验证。该路径明确标记为
software decode-compute，不代表原生 INT4 TOPS。两条 Metal 路径仍待 M1/M2 与干净发布归档；W8A8 不声称特定 native dot 指令或硬件 TOPS。

W8A16 CPU storage-decode-compute GEMM backend 已精确定义并实现：signed INT8
row-major weight、per-column K-group FP32 scale、FP16 activation、FP32
compute/accumulation；量化与分配在正式样本外，保留 raw samples 和完整量化 descriptor。
它是 allocation-free software correctness/reference path，不宣称 native INT8。

## Phase 4 — 标准化低比特格式

- 选择并版本锁定具体 GGUF IQ2/IQ3 layouts；
- 定义 MXFP4-like 的元素和 scale 编码；
- decode-only 与 decode-gemm；
- 可选 MLX reference backend：已审计 v0.32.0 API/许可证并建立 feature-gated、
  结构化 unsupported 边界；因无稳定 C ABI，暂不绑定未经实机验证的 C++ ABI，
  后续验收条件见 ADR 0003。

完成条件：不使用模糊格式名；软件执行路径不标为 native TOPS。

依赖：Phase 3 的 pack/decode/fused kernel 测试框架。IQ 格式在选定并锁定规范版本前不进入代码。

实现状态：OCP MXFP4 v1.0 fused Metal decode-GEMM 已实现，复用 E2M1/E8M0、
block32、low-nibble-first CPU contract，并保留 synchronized wall/device 双计时；已在
M3 Pro odd + 4096 case 验证。CPU decode-only CLI 已覆盖 W4A16 与 OCP MXFP4：
量化和分配在计时外，解码写入预分配 FP32 输出，采用双停止条件并保存原始样本、
encoded/metadata/output 字节语义及逐值 validation。GGML `IQ2_XXS` 与 `IQ3_XXS` CPU decode-only CLI/reference 已锁定到 llama.cpp
commit `c8e03ce8122b7af76f836d53efde6df1ce5ec437`，并通过该上游实现生成的离线向量逐位
交叉验证；支持任意非零完整 block 序列（分别为 66/98 bytes），并在预分配 FP32 输出上计时。Pinned
IQ2_XXS 与 IQ3_XXS fused custom Metal decode-GEMM 已实现：各自完整 grid 与共享 sign table 来自同一 CPU
format contract 并作为 buffer 上传，权重按连续 KxN linear layout 存储，末块仅物理
padding；保持 66/98-byte 完整物理 block，FP16 activation 转 FP32 multiply、FP32 accumulation，不生成完整反量化权重，
保留 synchronized wall/device 双计时，并已在 M3 Pro odd + 4096 case 验证。MLX reference
仍未实现，其他 IQ variants 仍为 structured unsupported。

## 剩余验收批次

1. **真实 Apple Silicon platform gate**：按 `MACOS_VALIDATION.md` 在 M1/M2 与 M3/M4
   各收集一份干净、同 revision 的 manifest protocol v2 32-case successful full 归档；
   当前 M3 Pro working tree 已 32/32 通过，但因包含待提交修复，不是最终发布归档；M1/M2 尚缺；
2. **执行上下文归档复核**：schema v8 已 best-effort 记录每份普通报告的供电来源与 Low
   Power Mode，并为 Accelerate 记录调用线程 QoS、unknown 内部线程数与 uncontrolled
   控制状态；须在两类实机归档中复核 observation/source/reason，不得把 unknown 改写为受控；
3. **正确性实机门禁**：在 M1/M2 与 M3/M4 上执行 full gate 中的标准浮点零值、极值及
   NaN/Inf odd-shape tests，复核并保留其严格 Cargo test 日志；
4. **end-to-end 实机门禁**：归档 Metal FP32 fresh-resource/upload/execution/readback odd-shape case；
5. **证据门控后端**：MPS FP16、native BF16、MLX 和未锁定 IQ variants 在证据满足前继续 structured unsupported/deferred。

报告交付状态：GEMM wall/device latency 或逐样本 operation-rate PNG、严格 schema-v8
GEMM/decode-GEMM `compare`（扩展兼容键、完整量化 identity、validation、原始样本检查，
终端/JSON 差值）已实现。suite trend 使用通用 giga-operations 字段并显式记录 semantics
与 unit，不再以 `gflops` 命名整数路径。
Backend/report/comparison key 已将 activation datatype 独立结构化；它不再埋于 compute
文本，也不由 quantization activation bits 代替。
逐阶段实现与证据状态见 [`COMPLETION_AUDIT.md`](COMPLETION_AUDIT.md)；“已实现”不等于通过 Apple 实机 platform gate。
当前集成门禁为 85 项 Rust tests 与 10 项离线 verifier tests；这些数字只证明本地覆盖，
不替代上述 32-case 双硬件类实机归档。

## 产品化交付

- `precision-bench assess` 自动尝试能力并运行 quick/standard/full profile；
- 默认生成中文 Markdown，可通过 `--language english` 生成英文版；
- 聚合 assessment schema-v1 JSON 引用每项 schema-v8 raw report；
- tag Release workflow 在质量门通过后构建 Linux/macOS 的 amd64/arm64 压缩包、校验和与 provenance；
- `gemm`、`bandwidth`、`decode`、`suite` 等继续作为高级研究接口。

GitHub 构建和 smoke test 证明可分发二进制的构建/启动能力，但不替代 Apple Silicon
双硬件类 full 性能验收。macOS 代码签名和 Apple notarization 需要发布者凭据，后续可在
配置相应 GitHub secrets 后加入发布门禁。
