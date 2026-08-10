# 自动算力评估

`precision-bench assess` 是普通用户的推荐入口。它根据当前平台实际尝试后端的
prepare/execute/validate 路径，将不支持的能力记录为 `unsupported`，并继续评估其他能力。
探测不会按芯片名称猜测 GPU 核心数、带宽或原生低精度指令。

```bash
precision-bench assess --profile quick
precision-bench assess --profile standard --output results
precision-bench assess --profile standard --language english --output results-en
```

## Profile

| Profile | 目的 | GEMM | 带宽工作集 | 采样 |
|---|---|---:|---:|---|
| `quick` | 安装与功能检查 | 256³ | 32 MiB | 3 次 |
| `standard` | 默认稳定评估 | 1024³ | 256 MiB | 至少 10 次且至少 1 秒 |
| `full` | 长时间深度评估 | 4096³ | 1 GiB | 至少 20 次且至少 2 秒 |

`full` 可能运行很久，尤其是刻意保留的标量 CPU reference。它是面向性能评估的 profile，
不替代 `scripts/validate_macos.py --profile full` 所定义的发布级双硬件类归档协议。

## 输出

```text
results/
├── summary.md
├── report.json
├── environment.json
└── raw/
    └── <case>.json
```

- `summary.md` 默认中文；`--language english` 生成英文版；
- `report.json` 使用稳定英文键名和独立的 assessment schema version；
- `environment.json` 保存 best-effort 硬件和执行上下文；
- `raw/` 保存每个成功 workload 的 schema-v8 原始样本报告。

Markdown 按标准浮点 GEMM、整数/低比特 GEMM、显式流量带宽、decode-only 和
end-to-end 分区。FP32 的 CPU reference、Accelerate、MPS 与 custom Metal 相邻显示；
带宽按 read/write/copy 将 CPU 与 GPU 相邻显示。表格同时列出设备、规模、后端、Wall
中位延迟、吞吐、CV 和样本数，并在文末解释所有指标与单位。

Markdown 是派生阅读视图，raw JSON 样本仍是权威数据。报告不会把 counted traffic 称为
物理 DRAM 带宽，也不会把软件低比特 decode-compute 吞吐称为原生 TOPS。

`compare` 以 assessment schema、profile、逐 case 的完整语义 identity 和 raw report
schema 判断评估算法是否兼容，不要求 `tool_version` 完全一致。不同工具版本会写入比较产物；
供电来源或 Low Power Mode 不同/未知时也会保留各机器的原始证据并输出醒目警告，但不会阻止
算法兼容的报告进行比较。公开结果目录建议只使用报告中的 release 版本（例如 `0.1.3`）；
源码 revision 属于 provenance，应记录在 `metadata.json` 等报告文件中，而不是拼入版本目录名。

## English report

Use `--language english` to generate an English `summary.md`. JSON field names and raw report
schemas do not change with the presentation language, so automation can consume either bundle.
