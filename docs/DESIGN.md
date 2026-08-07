# PrecisionBench 科学与系统设计

## 1. 目标与非目标

PrecisionBench 测量 Apple Silicon 上不同数值存储格式与实际执行路径的性能、稳定性和数值误差。每个结果都必须能回答：

1. 输入和权重怎样编码；
2. 乘法与累加实际使用什么类型；
3. 使用哪个设备、系统 API 和 kernel；
4. 计时边界包含哪些操作；
5. 结果相对 reference 是否正确。

项目不通过 benchmark 反推未公开的硬件规格，不把软件模拟吞吐称为原生 TOPS，也不把 GEMM 的逻辑流量称为物理 DRAM 带宽。

## 2. 测量分类

测试必须属于一个明确的 workload：

- `gemm`：矩阵乘法本体；
- `decode`：packed/码本/微缩放格式的解码；
- `decode-gemm`：融合解码与矩阵乘法，代表量化推理内核；
- `bandwidth`：独立的 streaming read/write/copy；
- `end-to-end`：显式声明分配、量化、传输、调度和同步各自为 included、
  excluded 或 not applicable 的场景；具体场景不必包含所有组成项。

GEMM backend 必须在 descriptor 中显式声明 workload kind、operation semantics 与
operation-rate unit，报告层不得根据 backend 名称、datatype 字符串或是否存在
quantization descriptor 猜测。已经以执行类型存储的 FP32/FP16/BF16 与 exact
W8A8/INT32 是 `dense-gemm`；W4A16、MXFP4、IQ2_XXS、IQ3_XXS 以及 CPU W8A16 在算子
内执行 decode，属于 `decode-gemm`。W8A8 的 quantization metadata 不会把它变成
decode workload，其逻辑单位必须是 `G integer op/s`，不能称 FLOP/s。

同一结果同时记录：

| 维度 | 示例 |
|---|---|
| storage datatype | packed signed INT4 |
| activation datatype | FP16 |
| compute datatype | FP16 |
| accumulator datatype | FP32 |
| backend | custom Metal |
| execution mode | fused decode + compute |
| timing scope | GPU kernel / synchronized wall |

`Native` 仅在公开 API、生成代码或可靠性能计数证据足以确认时使用；其余使用 `library`、`decode-compute` 或 `emulated`。

## 3. 工作量与指标

对稠密 GEMM `C[M,N] = A[M,K] × B[K,N]`，逻辑工作量定义为：

```text
operations = 2 × M × N × K
achieved throughput = operations / measured seconds
```

这是 algorithmic throughput。对 W4A16、IQ 或 FP4 存储格式，它可以标为 equivalent operations/s，但不能自动解释成原生整数或 FP4 指令吞吐。

GEMM 中矩阵会在 cache、threadgroup memory 和寄存器中复用。`(sizeof(A)+sizeof(B)+sizeof(C))/time` 只表示 logical/effective traffic。物理内存带宽由独立、工作集显著大于 cache 的 streaming workload 测量；若没有硬件 counter，不宣称获得了精确 DRAM 流量。

CPU streaming reference 对每轮显式算法流量计数：read/write 为一个实际分配工作集，copy 为一次源读取加一次目标写入。报告同时记录请求和按元素取整后的分配字节。该值除以同步 wall time 得到 `counted GB/s`，用于可复现的软件路径比较；cache、write allocation、预取和其他系统流量不在算法计数中，因此不能解释为 memory-controller 观测到的精确 DRAM 字节。Metal streaming workload 接入后也必须保留同样的 traffic scope 字段。

## 4. 计时协议

### 4.1 准备阶段

- 使用固定、记录在报告中的 seed 生成输入；
- 分配、pipeline 编译和 reference 结果在计时区域之外完成；
- 每个输出在计时后必须被消费或验证，防止无效工作消除；
- 首次运行前执行 warm-up，但 warm-up 不计入正式样本。

### 4.2 CPU

使用单调时钟测量同步函数调用。Accelerate 报告记录公开可观察的调用线程 QoS；
内部线程数保持 unknown，控制状态记录为 uncontrolled。不得声称系统库内部必然使用 AMX。

普通报告的 `hardware.execution_context` 在报告组装时 best-effort 记录当前 system power
source 与 Low Power Mode。每项 observation 均包含 `status/value/source/reason`；查询
失败时 value 缺省且 status 为 `unknown`，禁止按芯片或设备属性推断。Metal device 的
`is_low_power` 是静态设备属性，不等价于当前系统 Low Power Mode。

Accelerate GEMM 的 `backend.accelerate_execution_context` 记录调用 benchmark thread
的公开 pthread QoS class/relative priority。Accelerate 没有稳定公开 API 报告 SGEMM
内部 worker 数量，因此 `internal_thread_count` 必须为 unknown；本项目未设置私有线程
控制，`thread_control` 明确为 `uncontrolled`。调用线程 QoS 不能解释为 worker QoS。

### 4.3 GPU 与异步框架

至少提供两种时间：

- synchronized wall time：提交前到 command buffer 完成；
- device/kernel time：由 command buffer 时间戳或 counter 获得（能力允许时）。

MLX 等惰性或异步框架必须 materialize 输出并同步。只测 command submission 属于无效结果。

### 4.4 运行数量

采用双重停止条件：至少 `min_runs` 次且至少累计测量 `min_duration`，并设置 `max_runs` 安全上限。若先触及上限，报告明确标记 duration 未满足。不同格式/后端应轮转或随机顺序，避免固定顺序与温升耦合。

### 4.5 End-to-end CPU reference 场景

最小 end-to-end workload 使用独立 kind `end-to-end-cpu-gemm`，不能与
`dense-gemm` 混排。每个 wall-time 样本依次包含：

1. 新分配 FP32 A、B、零填充 C；
2. 以报告中的固定 seed 确定性生成并物化 A/B；
3. 同步 portable CPU reference GEMM；
4. 在读取 elapsed time 前消费输出。

CPU 与 host memory 是同一执行路径，因此 host-to-device transfer 明确为
`not applicable`，而不是零成本 GPU transfer。Vec deallocation 在样本区间之后，
FP64 抽样 validation 在全部正式样本之后，二者均明确排除。报告以结构化
`timing_components` 逐项记录 included/detail，并保留全部 wall samples。

`2*M*N*K / full scoped wall time` 只能称为 end-to-end effective operation rate；
它包含分配与输入生成，不是 kernel-only throughput。输入/输出 allocation bytes 仅说明
对象大小，不用于声称内存带宽。其 `ComparisonKey` 必须携带独立 workload、完整 timing
scope、backend 和 datatype，现有 kernel-GEMM `compare` 必须拒绝该报告。

### 4.6 End-to-end Metal FP32 场景

Metal 最小场景使用独立 kind `end-to-end-metal-gemm`。Pipeline、library、device 与
command queue 在 warm-up 前创建并排除在计时外；每个正式 wall 样本包含 fresh host
FP32 A/B/零 C 的分配与物化、fresh `StorageModeShared` A/B/C resource 分配和 CPU
拷入、kernel encode/commit/wait、completion 状态检查、shared C 拷回 host C 及消费。
Metal resource 与 host Vec 的释放、FP64 validation 均在读取 wall elapsed 后执行。

Apple Silicon 的 shared resource 是统一内存映射。本场景把 host slice 到 shared resource
以及 shared output 到 host Vec 的显式 CPU copy 称为 resource population/readback，不能
称 PCIe/DMA transfer，也不能由对象字节数推导物理 DRAM 带宽。报告分别保留同步 wall
samples 与 command-buffer `GPUStartTime/GPUEndTime` device samples；device 时间戳只有在
每个 wall sample 都有效时才输出等长数组，否则输出空数组并记录 unavailable/incomplete，
禁止部分 device 数组与 wall 样本错位。

## 5. 统计约定

保留全部原始样本。正式摘要包含：

- min/max、mean、median；
- sample standard deviation 与 coefficient of variation；
- P90/P95/P99；
- 两侧各 5% 的 trimmed mean。

百分位使用线性插值并基于原始样本。截尾只影响 trimmed mean。少于 100 个样本时仍可显示 P99，但报告消费者应理解其估计能力有限。错误、warm-up 和验证时间不混入性能样本。

## 6. 正确性协议

性能结果只有在验证通过后才可展示为有效：

- FP32/FP16/BF16：报告 max absolute error、max relative error 和 RMSE；
- 精确整数累加：在不溢出的测试域内逐值一致；
- 量化格式：分别验证 pack/unpack、dequant 和 fused GEMM；
- 包含零值、极值、特殊浮点值以及非 tile 整数倍尺寸；
- 容差由格式和累加类型定义，不能由某次测试结果临时放宽。

大型矩阵可以采用确定性的抽样验证，但每个 kernel 必须有完整的小矩阵测试。

### 6.1 标准浮点特殊值策略

性能 benchmark 的随机输入只生成有限普通值；零、极值、NaN 与正负无穷只进入独立、
确定性、计时区域外的 correctness case，不得污染 latency 样本或用于调整常规容差。
FP32、FP16 storage/product 和 BF16-storage/FP32-compute 分别使用其已声明的转换与运算
顺序产生 reference：

- 预期 NaN 时只要求实际值为 NaN，不锁定 payload、quiet/signaling bit 或符号；
- 预期正负无穷时要求实际值也是相同符号的无穷；有限溢出到无穷按同一规则验证；
- 预期有限非零值仍使用该路径既有的固定绝对/相对容差，不因特殊值 case 放宽；
- signed zero 在独立转换 case 中按 bit 精确验证。GEMM 从 `+0` accumulator 开始并按
  指定循环顺序 reference，因此只在构造结果符号不含歧义时按 bit 断言；一般混合
  GEMM case 对零只要求数值为零；
- NaN/Inf propagation 以声明的数据转换、乘法/`fma` 和累加顺序的 reference 结果为准，
  不假设不同重排或库实现具有相同 NaN payload。

特殊值 correctness 失败必须使对应测试/平台验收失败，但不生成性能结果。

## 7. 格式定义

- `FP16` 必须注明 FP16 或 FP32 accumulator。
- `BF16` 分别探测 shader 类型、库 GEMM 与执行路径；不按芯片名称猜测。
- `INT8` 区分 W8A8/INT32、W8A16 和 INT8 storage + FP decode。CPU W8A16
  reference 的准备阶段完成 signed INT8 weight 量化、per-column K-group FP32 scale、
  FP16 activation 物化和输出分配；正式 kernel-only 样本仅包含软件 decode 至 FP32、
  FP32 multiply/accumulate 与同步输出消费。其吞吐是 equivalent operations/s，不能称为
  native INT8 TOPS。
- `INT4` 首选 group-wise fused W4A16；报告 group size、scale 与 zero point。
- `IQ2/IQ3` 只接受完整名称和版本，例如某个具体 GGUF block layout；合成码本不得冒用 IQ 名称。
- `MXFP4/NVFP4` 必须记录元素编码、block size 和 scale 编码。在 Apple GPU 上软件解码时明确标记为 emulated/decode-compute。

已采用格式的规范版本、字节布局与本地转换策略记录在
[`FORMAT_SPECIFICATIONS.md`](FORMAT_SPECIFICATIONS.md)，实现与测试必须以该文件为准。

## 8. 能力探测

硬件层只输出公开 API 或系统查询可验证的事实：芯片/设备名、OS、内存、Metal family 与限制。GPU core 数、当前频率和标称带宽不存在稳定 API 时返回 unknown。若将来加入 SKU 数据库，其值必须标为 database/advertised，而不是 measured。

不支持的格式应返回结构化 `unsupported` 和原因。禁止静默转换后仍使用原格式标签。

## 9. 后端边界

后端实现统一契约：能力查询、准备、执行、同步和验证。系统库与自定义 kernel 分开命名：

- `create_backend` 与具体构造器是 capability/prepare 边界：成功返回表示输入、量化、
  allocation、upload、library/pipeline 已准备好；不支持必须在这里返回 structured
  `unsupported`，这些工作不进入 warm-up 或正式样本；
- `execute` 只执行同步 CPU 工作，或编码、提交并持有一个 GPU command buffer；已有 pending
  工作时再次调用必须报错；
- `synchronize` 对 CPU 确认一次完整同步调用，对 GPU 等待并检查持有的 command buffer，
  然后才允许读取 device timestamp；没有 pending 工作时必须报错；
- runner 的每次 warm-up 和正式 wall 样本均按 `execute → synchronize` 调用，正式 wall
  计时完整覆盖两者；全部正式样本结束后才调用 `validate`；
- GPU `device_time_ms` 在提交新工作时清空，仅在成功同步后可用。JSON 中 wall/device raw
  samples 仍是权威数据，统计摘要不替代原始样本。

- Accelerate：优化 CPU library path，不直接等同 AMX；
- MPS：系统 GPU library reference；
- Metal：可审计的自定义 kernel；
- MLX：可选的框架 reference，构建时 feature-gated；
- CPU reference：正确性与基础设施校验，不作为硬件峰值。

## 10. 热状态与可复现性

报告记录时间、OS、程序版本、矩阵形状、seed、供电信息（若可得）和 backend。正式跨格式 suite 应轮转执行顺序。建议接电、关闭 Low Power Mode、减少后台负载，并检查运行前后吞吐趋势。工具不能保证锁定 Apple Silicon 的频率或温度。

`suite` 使用循环偏移（cyclic rotation）：第 `r` 轮从后端列表的第
`r mod count` 项开始，完整记录实际执行序号、轮次、状态与后端。这样每个后端在
不同顺序位置出现，减少固定顺序与温升的耦合，同时保证给定列表可复现。每个兼容
比较键按首次和末次吞吐给出相对变化；超过 10% 只标记为潜在漂移信号，不能解释为
温度测量。没有稳定公开 API 时温度必须记录为 `unknown`。

比较兼容键严格由 workload、timing scope、backend、storage、activation、compute、accumulator、
operation semantics/unit 和完整 quantization identity（含格式版本、group size、scale
layout、zero point 等）组成。任一字段不同都禁止直接排名；unsupported 是结构化 suite
结果且不终止后续项。

## 11. 报告模式

JSON schema 在发布后版本化，并始终包含原始样本。终端表格只提供摘要。CSV 每行代表一个正式样本，方便外部统计。PNG 是报告的派生视图，不是数据源。

带宽 PNG 展示每个原始 latency 样本派生出的 counted GB/s 趋势，用于观察抖动和潜在热漂移；JSON 中的原始样本仍是权威数据。当前 PNG 为保证无字体的 headless 环境也能稳定生成，只绘制按运行顺序排列的趋势线；数值、单位和轴语义保存在同次导出的 JSON/CSV 中。

GEMM PNG 可选择 synchronized wall/device latency（`ms`），或由每个原始样本与
`algorithmic_operations` 派生的 operation rate。图内必须携带单位、wall/device
图例及运行序号语义，且绘图不得依赖宿主机字体安装。量化路径标为
`equivalent GFLOP/s`，INT32 路径标为 `G integer op/s`。

schema v8 包含 structural activation datatype、execution-context evidence、end-to-end device timing 语义与 bandwidth validation。执行上下文不进入数值格式兼容键，性能比较者
仍应审查 power/QoS 是否相容，不应把观测不到的上下文当成相同。`compare` 只读取当前
明确支持的 schema-v8 `dense-gemm`/`decode-gemm` JSON。两侧均须有非空有限的 wall
samples 和有效 validation；device samples 如参与比较，必须两侧存在并与 wall
一一对应。只有扩展后的 `ComparisonKey` 完全一致时才输出由原始
样本重新派生的延迟和 operation-rate 差值。bandwidth、decode、未知 schema 或语义
不兼容报告必须拒绝。

任何排名必须只比较兼容的 workload、timing scope、backend 类别、compute/accumulator 类型与正确性状态。

多机器 assessment 聚合只接受相同 assessment schema、工具版本、profile、完整 completed
case 集合和结构化 case identity。聚合前必须重新读取每个 case 引用的 schema-v8 raw
report，检查非空、有限、正 wall samples 及其数量，不得只信任 assessment 摘要。供电与
Low Power Mode execution context 必须相容；机器标签只能由公开探测的芯片名称和内存容量
派生。公开导出必须拒绝用户名、主机名、序列号、UUID、绝对本地路径和目录穿越路径，且
不能把包含命令日志与本机路径的 validation archive 当作普通 assessment 自动发布。
