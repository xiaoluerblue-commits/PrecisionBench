# Implementation and integration plan

本文把 `DESIGN.md` 的科学约束转换为可交付任务。`ROADMAP.md` 描述产品阶段；本文描述依赖、并行边界、合并顺序和验收证据。

## 1. 依赖图

```text
measurement/report core
├── Accelerate FP32 ───────────────┐
├── Metal runtime + dual timing ───┼── GPU FP32/FP16 ───┐
├── streaming bandwidth ───────────┤                     ├── suite/thermal drift
└── format/reference library ──────┴── INT8/W4A16 Metal ┤
                                      └── IQ/MXFP4 ──────┘
```

融合量化 kernel 依赖两条已经验证的基础：Metal command/timing harness 与格式的 CPU reference。IQ/MXFP4 又依赖通用 block pack/decode 测试框架。PNG、CSV 和终端表格只是 JSON 原始结果的派生视图。

## 2. 工作流所有权

| 工作流 | 主要所有权 | 可并行 | 首要验收证据 |
|---|---|---|---|
| Metal standard precision | Metal device、pipeline、buffer、GPU timing | bandwidth、format reference | Apple target 编译；真实 Mac 非对齐 GEMM validation |
| Bandwidth/reporting | 独立 workload、字节计数、PNG | Metal、format reference | 明确 read/write bytes；大于 cache 的测试说明；原始样本 |
| Quantization reference | block layout、pack/decode、CPU oracle | Metal、bandwidth | 边界/property tests；固定格式元数据 |
| Quantized Metal | fused decode-compute shaders | suite/report UI | 对 CPU oracle；decode-only 与 fused timing |
| IQ/MXFP4 | 锁定规范、码本/scale、kernel | suite | 格式全名/版本；不得使用模糊 IQ2/FP4 标签 |
| Suite/thermal control | 轮转、漂移信号、比较规则 | 后期格式实现 | 同类结果才可比较；执行顺序和趋势入报告 |

## 3. 公共数据契约

所有 workload 共享以下概念，但不强制共享一个庞大的 Rust struct：

- `workload.kind`：`gemm`、`bandwidth`、`decode` 或 `decode-gemm`；
- `backend.requested/resolved`：用户请求与实际实现分开；
- `execution`: device、library/kernel，以及互相独立的 structural
  storage/activation/compute/accumulator 字段；activation bits 不能替代 activation datatype；
- `timing`: scope、raw samples、warmup、停止条件与停止原因；
- `validation`: 状态、oracle、容差及误差；
- `metrics`: 使用通用数值字段并同时携带单位和语义，例如
  `giga_operations_per_second + operation_rate_unit + operation_semantics`、
  `streaming_gbytes_per_second + traffic_scope`；不得将整数路径字段命名为 FLOPS；
- `environment`: OS、芯片、Metal capability、工具版本和 seed。

禁止使用无语义的通用 `throughput` 或 `bandwidth` 字段。GPU device time 与 synchronized wall time必须是两组样本，缺少 device time 时返回 `null/unsupported reason`，不得复制 wall time。

## 4. 合并顺序

1. 先合并 format/reference：它应基本不触碰现有 runner；
2. 合并 Metal runtime/backend，解决 `BackendDescriptor` 与双计时契约；
3. 合并 bandwidth/reporting，统一 CLI 和报告 schema，而不是保留两套采样器；
4. 在主线运行 Linux 与 Apple target 质量门；
5. 删除 worktree 和已合并临时分支；
6. 从合并后的主线创建第二轮 worktree，开发量化 Metal、IQ/MXFP4 和 suite。

若某分支缺乏真实硬件，只能通过 compile/test gate；对应 roadmap 项保持 `implemented, hardware-unverified`。

## 5. Definition of done

一个 roadmap 条目只有满足以下要求才可标记完成：

- 实现不是占位符，unsupported path 有结构化原因；
- 正确性测试覆盖小矩阵、极值和非 tile/block 对齐尺寸；
- release 模式运行真实工作，异步后端完成同步；
- JSON 保存原始样本及所有解释结果所需的元数据；
- Linux CI 不因 Apple-only dependency 失败；Apple target `clippy -D warnings` 通过；
- 用户文档只列出经过对应验收门的能力；
- 真实设备尚未验证时明确标注，不能仅凭交叉编译宣称性能可用。

## 6. 平台验收矩阵

| 平台 | 必须执行 |
|---|---|
| GitHub Actions Linux stable | locked fmt、all-target/all-feature clippy、all-feature tests、macOS protocol dry-run |
| GitHub Actions macOS API gate | locked compile/clippy/link Apple-only modules 与 test targets；不运行硬件 workload，不代表实机通过 |
| M1/M2 real device | `MACOS_VALIDATION.md` full 归档：Accelerate/MPS/各 Metal、bandwidth、odd 与 4096 smoke |
| M3/M4 real device | 同一 versioned full 归档；BF16 仍以实际 probe/pipeline 结果为准，不按芯片名预判 native |

真实设备报告应归档原始 JSON，并记录 macOS、SDK、供电状态和执行顺序。
