# PrecisionBench

[GitHub Pages](https://kingfs.github.io/PrecisionBench/) 提供默认中文、可切换英文的项目使用
说明和已提交设备 benchmark 浏览页。页面数据只来自仓库 `results/` 下经过
`prepare-public-results` 检查且明确带有 publication consent 的 assessment bundle。
每次推送与 `Cargo.toml` 版本一致的 `v*` tag 时，release workflow 会重新构建并部署站点，
不会把手工维护的摘要当作数据源。

PrecisionBench 是一个面向 Apple Silicon 的数值精度与量化算子基准工具。项目的目标不是生成一张缺少上下文的 “TOPS 排行榜”，而是回答更严格的问题：数据以什么格式存储、硬件实际执行了什么运算、解码和同步是否计入时间，以及结果是否正确。

项目当前提供可移植 CPU reference、CPU W8A16、Accelerate SGEMM、MPS FP32，以及
可审计的标准精度和 W8A8/W4A16/MXFP4/pinned IQ2_XXS/IQ3_XXS 自定义 Metal
路径。当前 working tree 已在 Apple M3 Pro 上通过 manifest protocol v2 的 32-case
`full` 实机测试；发布级 platform gate 仍需在干净且相同的 revision 上保留 M3/M4 与
M1/M2 两类归档。Metal kernel 是研究基线，不代表 MPS、原生低比特指令或 Apple GPU 峰值。逐项
完成度和证据边界见 [完成审计](docs/COMPLETION_AUDIT.md)。

## 快速开始

从 [GitHub Releases](../../releases) 下载与平台匹配的压缩包，解压后直接运行：

```bash
precision-bench info
precision-bench assess --profile quick
precision-bench assess --profile standard --output precisionbench-results
```

`assess` 会自动尝试当前平台支持的 CPU、系统库和 GPU 路径，并生成
`summary.md`、聚合 `report.json`、`environment.json` 及 `raw/` 原始报告。Markdown
默认中文；使用 `--language english` 生成英文报告：

```bash
precision-bench assess --profile standard --language english --output results-en
```

详细说明见[自动算力评估](docs/ASSESSMENT.md)。现有 `gemm`、`bandwidth`、`decode`、
`end-to-end` 和 `suite` 命令保留为高级研究接口。

## 从源码开发

需要 Rust 1.85 或更高版本：

```bash
cargo build --release
cargo run --release -- info
# 机器可读输出（包含分层 BF16 capability 及证据/原因）
cargo run --release -- info --json
cargo run --release -- gemm --backend auto --m 256 --n 256 --k 256 \
  --min-runs 20 --min-duration 1 --max-runs 1000 --warmup 3
```

在真实 Apple Silicon 上执行完整验收并归档环境、执行清单、日志与原始 JSON：

```bash
python3 scripts/validate_macos.py --profile full
```

两类机器的归档都收集完成后，用离线验证器复核原始证据，而非只查看 manifest 汇总：

```bash
python3 scripts/verify_macos_archives.py /path/to/m1-m2 /path/to/m3-m4
```

详见 [macOS 实机验收协议](docs/MACOS_VALIDATION.md)。

该协议要求分别在 M1/M2 与 M3/M4 至少各运行一份 full 归档。任何 unsupported 都会
得到非零退出码和 `incomplete-unsupported` 状态，不会伪装成通过；Linux dry-run 只
检查 case matrix，明确记录 `platform_verified=false`。详见
[实机验收协议](docs/MACOS_VALIDATION.md)。
full profile 还会运行并归档标准浮点 Metal 的计时外 odd-shape NaN/Inf/零值/极值测试；
这组严格正确性门禁失败时直接使整份归档失败。
当前 manifest protocol v2 的 full profile 固定为 32 个 case，并强制普通报告使用
schema v8、保存非空原始 wall samples、结构化 validation 与 best-effort execution context。仓库尚无两类
机器的可配对、发布级 successful full 归档，因此双硬件类 platform gate 仍未关闭。
2026-08-07 的本地 M3 Pro working-tree 运行已 32/32 通过，但因包含待提交修复，不能替代
干净 revision 上的最终归档。

最小的跨平台 end-to-end 场景与 kernel-only GEMM 分开运行：

```bash
cargo run --release -- end-to-end --backend cpu-reference \
  --m 256 --n 256 --k 256 --min-runs 20 --min-duration 1 \
  --export-json end-to-end.json --export-csv end-to-end.csv
```

每个样本从全新 FP32 A/B/C 分配开始，包含确定性输入生成、同步 CPU reference
GEMM 和输出消费；deallocation 与计时后的 FP64 抽样 validation 不包含在内。CPU
路径不存在 host-to-device transfer，报告会显式标记为 not applicable。该命令输出的
是完整范围的 effective operation rate，不是 kernel throughput，也不会与 `gemm`
结果混排或被 `compare` 当成 kernel GEMM。

macOS 还提供独立的 Metal FP32 end-to-end 场景：

```bash
cargo run --release -- end-to-end --backend metal-fp32 \
  --m 257 --n 259 --k 255 --min-runs 20 --min-duration 1 \
  --export-json metal-end-to-end.json
```

每轮从 fresh host/shared A/B/C resource 开始，包含 shared-resource population、
encode/submit/wait、readback copy 与输出消费；pipeline compilation、deallocation 和
validation 在计时外。wall samples 与可获得的 command-buffer device samples 分开保存，
后者必须全有或全无且逐轮对齐。该实现已在上述 M3 Pro full gate 中通过 odd-shape
实机验证；仍需干净 revision 的双硬件类归档关闭发布门禁。
它也不把 unified-memory shared resource 描述为 PCIe/DMA 或物理内存带宽。

导出机器可读报告：

```bash
cargo run --release -- gemm \
  --m 512 --n 512 --k 512 \
  --min-runs 30 --min-duration 2 --max-runs 1000 --warmup 5 \
  --export-json report.json \
  --export-csv samples.csv
```

On macOS, `--backend mps` runs the FP32 `MPSMatrixMultiplication` system-library
baseline. It reports synchronized command-buffer wall time and, when available,
device time separately. This label does not claim a native instruction path or
hardware peak throughput.

独立测量 CPU 解包/反量化（不会与 GEMM 吞吐混排）：

```bash
cargo run --release -- decode --format w4a16 --elements 16777216 \
  --group-size 32 --min-runs 20 --min-duration 1 --export-json decode.json
cargo run --release -- decode --format mxfp4 --elements 16777216
cargo run --release -- decode --format iq2-xxs --elements 16777216
cargo run --release -- decode --format iq3-xxs --elements 16777216
```

`decode` 只计时从已编码存储写入预分配 FP32 输出；量化、分配和验证不在样本内。
`iq2-xxs` 精确指向 pinned GGML 66-byte/256-value block，元素数必须是 256 的倍数；
它不是模糊的 IQ2，也不是原生两位算术声明。
Pinned GGML IQ2_XXS 的自定义 Metal 融合路径不会创建完整反量化权重矩阵：

```bash
cargo run --release -- gemm --backend metal-iq2-xxs \
  --m 256 --n 257 --k 259 --min-runs 20 --min-duration 1
```

权重以完整 66-byte block 存储，末块仅作物理 padding；grid/sign table 来自同一 pinned
llama.cpp commit，并作为只读 Metal buffer 上传。报告中的吞吐是 logical/equivalent
decode-compute throughput，不是 native IQ2/2-bit TOPS。

`iq3-xxs` 同样精确指向该 pinned llama.cpp commit 的 98-byte/256-value block；
它是软件 codebook/sign/scale decode，不是模糊 IQ3 或原生三位算术声明。
其自定义 Metal 融合路径同样不物化完整反量化权重：

```bash
cargo run --release -- gemm --backend metal-iq3-xxs \
  --m 256 --n 257 --k 259 --min-runs 20 --min-duration 1
```

该路径以完整 98-byte block 存储 linear KxN 权重并只对末块物理 padding，使用 pinned
IQ3 grid 与共享 sign table；FP16 activation 显式转 FP32 后乘法和累加。报告为
logical/equivalent fused decode-compute throughput，不是 native IQ3/3-bit TOPS。
报告分别保存逻辑元素数、packed element bytes、scale metadata bytes 和 FP32 输出
bytes，并以 Gelement/s 表示解码速率，不称为 GEMM FLOP/s、TOPS 或物理 DRAM 带宽。

macOS 上可运行融合 W4A16 研究 kernel（需要真实 Metal 设备）：

```bash
cargo run --release -- gemm \
  --backend metal-w4a16 --m 256 --n 256 --k 257 --group-size 32
```

它直接从 packed signed INT4 权重和 per-column K-group FP32 scales 解码，
与 FP16 activation 相乘并以 FP32 累加；报告的是 algorithmic/equivalent
decode-compute throughput，不是原生 INT4 TOPS。量化与 buffer 上传均在计时区外。

macOS 上的 exact W8A8/INT32 研究路径：

```bash
cargo run --release -- gemm --backend metal-w8a8 \
  --m 257 --n 259 --k 255 --min-runs 20 --min-duration 1
```

输入 A/B 是 signed INT8，输出与 CPU checked INT32 oracle 逐值一致。报告
`2*M*N*K` logical integer operations 和 GOP/s，不把它称为 FLOP/s、特定
native dot 指令或标称硬件 TOPS。

OCP MXFP4 的融合软件解码路径使用同样的计时边界：

```bash
cargo run --release -- gemm \
  --backend metal-mxfp4 --m 256 --n 256 --k 257
```

该路径严格使用 E2M1 元素、E8M0 scale、连续 block32 和 low-nibble-first
packing。权重在使用点解码，与 FP16 activation 相乘并以 FP32 累加，不分配完整
反量化权重矩阵。结果是 algorithmic/equivalent decode-compute throughput，绝不表示
Apple GPU 具有原生 FP4 或 NVFP4 算术能力。

可移植的 CPU W8A16 storage-decode-compute reference 可直接测量：

```bash
cargo run --release -- gemm --backend cpu-w8a16 \
  --m 257 --n 259 --k 255 --group-size 32 \
  --min-runs 20 --min-duration 1 --export-json w8a16.json
```

准备阶段将权重量化为 row-major signed INT8，并生成 per-column K-group FP32
scales；activation 先物化为 FP16，输出预分配为 FP32。正式样本只包含逐元素软件解码
到 FP32、FP16 activation 转 FP32、FP32 multiply/accumulate 与同步输出消费。量化和
所有分配均在计时外。结果是 equivalent decode-compute GFLOP/s，绝不表示 native
INT8 指令、INT8 TOPS 或物理内存带宽。

运行可移植的 CPU streaming reference，并导出逐轮吞吐图：

```bash
cargo run --release -- bandwidth \
  --backend cpu-reference \
  --operation copy --bytes 268435456 \
  --min-runs 20 --min-duration 2 --max-runs 1000 --warmup 3 \
  --export-json bandwidth.json --export-csv bandwidth.csv \
  --export-png bandwidth.png
```

多后端实验使用可复现轮转顺序；单个平台不支持某后端时会记录
`unsupported` 并继续：

```bash
cargo run --release -- suite \
  --backends cpu-reference,accelerate,metal \
  --workloads gemm,bandwidth-read,bandwidth-write,bandwidth-copy \
  --rounds 3 --m 4096 --n 4096 --k 4096 \
  --bandwidth-bytes 1073741824 \
  --export-json suite.json
```

suite 的趋势仅用于提示潜在热漂移。工具无法通过稳定公开 API 获得温度时会输出
`unknown`，并且只允许相同 workload、计时范围、后端和数值语义的结果参与排名。

`read` 和 `write` 每轮计数一个工作集，`copy` 每轮计数一次源读取和一次目标写入。工作集会向上取整为完整的 `u64` 元素，报告同时保存请求值、实际分配值及每轮计数字节。这里的 GB/s 是显式 streaming 循环的算法字节数除以同步 wall time；它会受到 cache、write allocation 和系统流量影响，没有 memory-controller counter 时不称为精确 DRAM 带宽。默认 256 MiB 工作集旨在减少 cache 主导的风险，用户仍应按目标芯片调整。

macOS 上 `auto` 当前选择 Accelerate SGEMM；其他系统选择 `cpu-reference`。也可以用 `--backend accelerate` 或 `--backend cpu-reference` 显式指定。Accelerate 是 Apple 系统优化库路径，但结果不会被描述成直接 AMX 测量。请使用 release 构建；debug 构建的数字没有比较价值。

macOS 可显式运行自定义 Metal FP32，或 FP16 storage/multiply + FP32 accumulator kernel：

```bash
cargo run --release -- gemm --backend metal --m 257 --n 259 --k 255 \
  --min-runs 20 --min-duration 1 --max-runs 1000
cargo run --release -- gemm --backend metal-fp16 --m 257 --n 259 --k 255 \
  --min-runs 20 --min-duration 1 --max-runs 1000
cargo run --release -- gemm --backend metal-bf16-fp32 --m 257 --n 259 --k 255 \
  --min-runs 20 --min-duration 1 --max-runs 1000
```

wall latency 覆盖 command encoding、提交和 `waitUntilCompleted`；Metal 提供有效 command-buffer 时间戳时，报告另存 device/kernel latency。shader 使用运行时编译，pipeline 创建位于正式计时之外。FP16 backend 明确把每个乘积舍入到 FP16、再以 FP32 累加，不能与其他 accumulator 路径混排。

`metal-bf16-fp32` 仅在当前设备能编译 MSL 3.1 `bfloat` shader 并创建实际 GEMM
pipeline 时可用。输入以 BF16 存储，shader 显式转换为 FP32 后执行 FP32 FMA 和
FP32 累加；它不是原生 BF16 算术的证明。验证 oracle 使用 BF16 round-to-nearest-even
输入，报告保留 synchronized wall 与可用的 command-buffer device time。

macOS 上 Metal streaming 提供可审计的 compute read/write kernel，并为 copy 保留 blit 路径：

```bash
cargo run --release -- bandwidth --backend metal --operation copy \
  --bytes 268435456 --min-runs 20 --min-duration 2
```

将 `--operation` 改为 `read` 或 `write` 可测对应 streaming kernel。read 将每个
`u64` 纳入可验证的分片 checksum，write 每轮使用变化的 pattern 并在结束后验证
首/中/尾 sentinel。非 8 字节对齐的请求向上取整为完整 `u64`；报告同时保留请求值、
实际分配值和严格按实际元素访问计数的字节数。工作集大小完全由 `--bytes` 控制，使用者
应选择显著大于目标设备 cache 的值。所有 GB/s 都是 explicit counted traffic，不是
memory-controller counter 所见的精确 DRAM 带宽。

## 输出语义

GEMM 可用 `--export-png run.png --png-metric operation-rate` 导出无系统字体依赖的
逐样本派生图；也可选择 `latency`。图内保留 wall/device 图例和准确单位，原始 JSON
样本仍是权威数据源。两个 schema-v8 GEMM/decode-GEMM 报告可严格比较：

```bash
precision-bench compare baseline.json candidate.json
precision-bench compare baseline.json candidate.json --json
```

只有 workload、timing scope、backend、storage、activation、compute、accumulator、operation
semantics/unit 和完整 quantization identity 完全相同，且两侧 validation 和原始样本
有效时才输出差值。不同 group size 也不兼容；bandwidth、decode、未知 schema 和不完整
device timing 会被拒绝。

多个同 assessment schema、同 profile 的 assessment 目录可以直接生成机器矩阵。输入顺序中的第一个
目录默认作为 speedup baseline，也可以通过 `--baseline` 选择其他下标：

```bash
precision-bench compare \
  results/m1-pro results/m3-pro results/m4-pro \
  --output precisionbench-comparison
```

`compare` 会根据输入自动识别 raw JSON 或 assessment 目录；公开结果版本目录若只包含
一个 profile 子目录（例如 `standard/`），也可以直接作为输入。输出目录包含
`comparison.json`、长表形式的 `comparison.csv` 和便于人读的
`summary.md`。聚合器要求所有输入使用相同 assessment schema 和 profile；工具版本可以
不同并会逐机器保留，但仍必须通过下面的完整语义兼容检查。聚合器要求相同的
case 集合和结构化 case identity，并复核 raw schema-v8 wall samples；供电或 Low Power
Mode execution context 不一致时会明确警告但继续比较。每台机器的公开标签只由实际探测的芯片名称和
内存容量生成，不包含用户名或主机名。

无需 clone 仓库即可与已经合并的公开结果比较。先列出 catalog，再按 assessment ID 或
设备标签选择；设备标签存在多次运行时，自动选择相同 profile/schema 中最新的一份：

```bash
precision-bench compare --list-published
precision-bench compare precisionbench-results \
  --published apple-m1-pro-16gb \
  --published apple-m4-pro-24gb
```

公开 catalog 只包含已合并并由 Pages 发布的数据。CLI 会下载完整 assessment 文件到缓存，
逐项校验大小和 SHA-256 后再复用本地 compare 语义；开放中的 PR 不会进入官方比较源。

准备提交 GitHub 前，先生成经过检查的新目录，不要直接提交本地
`precisionbench-results`：

```bash
precision-bench prepare-public-results \
  precisionbench-results \
  public-safe-results
```

该命令只接受 assessment bundle，复核 raw reports，拒绝隐私字段、绝对路径和不安全的
raw 路径，然后复制 `report.json`、`environment.json`、可选 `summary.md`、被引用的 raw
reports，并生成 `metadata.json`。包含 `uname -a`、日志和本机 binary 路径的 full macOS
validation archive 不属于这个公开流程，仍应先单独脱敏或作为受控 release evidence。

普通用户可以直接生成并投稿，无需 clone、fork 或执行 Git 命令。投稿依赖已登录的 GitHub
CLI，第一次使用先执行 `gh auth login`：

```bash
precision-bench assess --profile standard --submit
# 非交互环境显式确认公开授权
precision-bench assess --profile standard --submit --yes

# 自动化推荐：gh 会优先读取 GH_TOKEN，再回退到 gh auth login 的安全存储
GH_TOKEN="$YOUR_GITHUB_TOKEN" precision-bench assess --profile standard --submit --yes

# 也支持显式 token，但可能进入 shell history / 进程列表
precision-bench assess --profile standard --submit --yes --github-token "$YOUR_GITHUB_TOKEN"

# 对已有 assessment 投稿；先 dry-run 可确认目标路径且不会联系 GitHub
precision-bench submit precisionbench-results --dry-run
precision-bench submit precisionbench-results --yes
```

投稿子进程自动继承 `HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`/`NO_PROXY`（含小写形式）。
认证与 API 连通性请用 `gh api user --jq .login` 检查；`gh auth status` 还会检查 keyring，
可能在 API 实际可用时单独失败。完整说明见[自动算力评估](docs/ASSESSMENT.md)。
仓库 owner 直接向自己的仓库创建投稿分支，不会 fork 自己；其他用户才创建或复用 fork。

CLI 先生成匿名内容摘要 `assessment_id`，并使用
`results/<device>/<memory>/<release>/<profile>/<assessment-id>/`，避免多人结果互相覆盖。
源码 revision、二进制 SHA-256、工具版本及公开授权保存在 `metadata.json`，不会拼入 release
目录名。正式投稿通过 GitHub API 直接使用 owner 仓库或创建/复用用户 fork，再创建分支、
commit 和上游 PR；token 由
`gh` 管理，不写入命令参数、报告或日志。CI 只能验证结构、隐私、原始样本与统计一致性，
不能替代投稿机器上的真实硬件复测；只有审查合并后的数据进入官方 catalog。

- 浮点 dense GEMM 的 `GFLOP/s` 按逻辑工作量 `2 × M × N × K` 计算。
- `dense-gemm` 仅表示输入已经是执行算子直接消费的矩阵格式；W8A8/INT32 exact
  integer GEMM 属于此类，单位为 `G integer op/s`，不称 FLOP/s。
- W4A16、MXFP4、IQ2_XXS、IQ3_XXS 及 CPU W8A16 在算子内进行存储解码，明确归类为
  `decode-gemm`，单位为 `equivalent GFLOP/s`。
- 延迟百分位来自未经截尾的原始样本；trimmed mean 只用于稳健均值。
- 报告保存每轮样本、构建版本、后端、storage datatype、activation datatype、compute
  datatype、accumulator datatype 和执行模式；activation 不依赖 compute prose 或
  quantization activation bits 推断。
- schema v8 的每份普通报告还保存 best-effort power source/Low Power Mode 证据；
  Accelerate 另存调用线程 QoS，并将不可公开查询的内部线程数明确记为 unknown、线程
  控制记为 uncontrolled。
- 未来低比特格式会区分 storage datatype 与 executed datatype。软件解码 FP4 不会被标记成原生 FP4 TOPS。
- GEMM 的逻辑字节数不会冒充物理 DRAM 带宽；带宽将由独立 workload 测量。

详细测量约定见 [科学设计](docs/DESIGN.md)，Metal 的计时边界和限制见
[Metal 实现说明](docs/METAL.md)，开发约束见 [贡献指南](docs/CONTRIBUTING.md)。

## 支持范围

### Optional MLX reference status

`mlx` 是 opt-in 框架参考后端边界，默认构建不依赖 MLX。截至审计的 MLX
v0.32.0，官方发布 C++ 源码 API 而非稳定 C ABI。因此 `--backend mlx`（包括以
`--features mlx` 构建）会诚实返回 `unsupported`，不会加载未经验证的 C++ ABI。
版本锁定、量化语义、materialize/synchronize 和计时验收条件见
[`ADR 0003`](docs/adr/0003-mlx-reference-backend.md)。

| 能力 | 状态 |
|---|---|
| CLI、硬件摘要、Metal device/family limits | 已实现 |
| 自动 quick/standard/full 评估及中英文 Markdown/聚合 JSON | 已实现 |
| FP32 CPU reference GEMM | 已实现 |
| 预热、原始样本、稳健统计 | 已实现 |
| 抽样结果正确性校验 | 已实现 |
| JSON/CSV 导出、bandwidth/GEMM PNG 派生图与严格 GEMM compare | 已实现 |
| Accelerate FP32 SGEMM | 已在 M3 Pro full gate 验证；M1/M2 与发布归档待补 |
| 自定义 Metal FP32（运行时 shader） | 已在 M3 Pro full gate 验证；双硬件类门禁待完成 |
| 自定义 Metal FP16/FP32 accumulator | 已在 M3 Pro full gate 验证；双硬件类门禁待完成 |
| 融合 Metal W4A16 decode-GEMM | 已在 M3 Pro full gate 验证；软件 decode-compute |
| Metal W8A8/INT32 exact GEMM | 已在 M3 Pro full gate 验证；不声明具体 native dot 指令 |
| 融合 Metal OCP MXFP4 decode-GEMM | 已在 M3 Pro full gate 验证；软件 decode-compute |
| 融合 Metal pinned GGML IQ2_XXS decode-GEMM | 已在 M3 Pro full gate 验证；软件 decode-compute |
| 融合 Metal pinned GGML IQ3_XXS decode-GEMM | 已在 M3 Pro full gate 验证；软件 decode-compute |
| MPS FP32 system-library baseline | 已在 M3 Pro full gate 验证；双硬件类门禁待完成 |
| BF16 storage / FP32 compute | M3 Pro 上 MSL 3.1 probe 与 full gate 通过；native matrix arithmetic 仍为 unknown |
| 其他 GGUF IQ GPU kernel | 规范锁定前不实现 |
| CPU streaming read/write/copy reference | 已实现 |
| Metal streaming read/write/copy | 已在 M3 Pro full gate 验证；报告 counted traffic，不是物理 DRAM 带宽 |
| CPU W4A16 / OCP MXFP4 / GGML IQ2_XXS / IQ3_XXS decode-only | 已实现 |
| CPU W8A16 storage-decode-compute GEMM backend | 已实现 |
| 跨平台 CPU allocation-to-result end-to-end GEMM | 已实现 |
| Metal FP32 fresh-resource-to-result end-to-end GEMM | 已在 M3 Pro odd-shape 实机验证；双硬件类门禁待完成 |
| schema v8 execution context（供电/LPM、Accelerate 调用线程 QoS） | 已实现（best-effort；unknown 不推断） |
| manifest protocol v2 full gate | M3 Pro working tree 32/32 通过；仍需干净同 revision 的 M3/M4 与 M1/M2 发布归档 |
| Linux/macOS amd64/arm64 GitHub Release | tag 自动构建、smoke、checksums 与 provenance；签名/notarization 待发布凭据 |

## 可复现性

比较报告时应使用相同的芯片 SKU、macOS/SDK、供电模式、矩阵形状、后端、累加类型和工具版本。运行期间关闭明显的后台负载，并保留原始样本。跨格式测试还需要轮转执行顺序，以降低温度和 DVFS 偏差。

## License

Apache License 2.0。详见 [LICENSE](LICENSE)。
