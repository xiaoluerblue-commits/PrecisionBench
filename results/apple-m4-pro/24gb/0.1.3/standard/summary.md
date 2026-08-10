# PrecisionBench 算力评估报告

工具版本： `0.1.3`  
评估配置： `standard`  
总体状态： `completed`

## 摘要

- 总测试项: 24
- 完成: 24
- 不支持: 0
- 失败: 0

## 测试结果

### 标准浮点 GEMM

稠密矩阵乘法 `C=A×B` 是神经网络线性层与科学计算的核心算子。本节按 `2×M×N×K` 计算逻辑浮点工作量；相同 profile 使用相同矩阵规模。FP32 的 CPU reference、Accelerate、MPS 与 custom Metal 相邻展示，用于理解不同执行路径的 achieved throughput，而不是宣称硬件理论峰值。

| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |
|---|---|---:|---|---|---:|---:|---:|---:|
| FP32 | CPU | 1024×1024×1024 | cpu-reference | 完成 | 66.021 ms | 32.527 GFLOP/s | 0.71% | 16 |
| FP32 | CPU | 1024×1024×1024 | accelerate-sgemm | 完成 | 0.721 ms | 2979.513 GFLOP/s | 3.68% | 1409 |
| FP32 | GPU | 1024×1024×1024 | mps-matrix-multiplication-fp32 | 完成 | 0.567 ms | 3790.237 GFLOP/s | 10.89% | 1731 |
| FP32 | GPU | 1024×1024×1024 | custom-metal-fp32 | 完成 | 4.104 ms | 523.285 GFLOP/s | 4.09% | 242 |
| FP16 product / FP32 accumulate | GPU | 1024×1024×1024 | custom-metal-fp16-fp32-accumulate | 完成 | 6.562 ms | 327.273 GFLOP/s | 1.12% | 152 |
| BF16 storage / FP32 compute | GPU | 1024×1024×1024 | custom-metal-bf16-storage-fp32-compute | 完成 | 4.193 ms | 512.136 GFLOP/s | 7.55% | 232 |

### 整数与低比特 GEMM

本节观察量化权重/激活在 GEMM 中的执行成本，可反映低比特模型推理路径的解码与计算开销。W8A16、W4A16、MXFP4 与 IQ 是软件 decode-compute；W8A8 使用整数运算单位。格式、激活类型和算术语义不同，不能仅按显示数值直接排名。

| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |
|---|---|---:|---|---|---:|---:|---:|---:|
| W8A16 / FP32 accumulate | CPU | 1024×1024×1024 | cpu-reference-w8a16-decode-compute | 完成 | 729.153 ms | 2.945 equivalent GFLOP/s | 0.47% | 10 |
| W8A8 / INT32 accumulate | GPU | 1024×1024×1024 | custom-metal-w8a8-i32 | 完成 | 6.476 ms | 331.592 G integer op/s | 2.79% | 153 |
| W4A16 / FP32 accumulate | GPU | 1024×1024×1024 | custom-metal-w4a16-fused | 完成 | 18.558 ms | 115.717 equivalent GFLOP/s | 2.45% | 54 |
| OCP MXFP4 / FP32 accumulate | GPU | 1024×1024×1024 | custom-metal-ocp-mxfp4-fused | 完成 | 14.221 ms | 151.012 equivalent GFLOP/s | 2.39% | 70 |
| GGML IQ2_XXS / FP32 accumulate | GPU | 1024×1024×1024 | custom-metal-ggml-iq2-xxs-fused | 完成 | 26.316 ms | 81.604 equivalent GFLOP/s | 2.77% | 38 |
| GGML IQ3_XXS / FP32 accumulate | GPU | 1024×1024×1024 | custom-metal-ggml-iq3-xxs-fused | 完成 | 26.138 ms | 82.160 equivalent GFLOP/s | 2.29% | 38 |

### 显式流量带宽

本节分别执行大工作集 read、write 与 copy，用于观察显式内存访问路径的吞吐和抖动。CPU 与 GPU 按相同操作相邻排列；字节数来自算法访问计数，是 counted traffic，不是 memory-controller 观测的物理 DRAM 流量。

| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |
|---|---|---:|---|---|---:|---:|---:|---:|
| read | CPU | 256 MiB | cpu-streaming-reference | 完成 | 3.054 ms | 87.884 GB/s | 10.18% | 322 |
| read | GPU | 256 MiB | custom-metal-stream-read | 完成 | 39.678 ms | 6.765 GB/s | 0.50% | 26 |
| write | CPU | 256 MiB | cpu-streaming-reference | 完成 | 2.139 ms | 125.479 GB/s | 10.29% | 457 |
| write | GPU | 256 MiB | custom-metal-stream-write | 完成 | 3.858 ms | 69.571 GB/s | 2.95% | 258 |
| copy | CPU | 256 MiB | cpu-streaming-reference | 完成 | 4.068 ms | 131.966 GB/s | 24.64% | 235 |
| copy | GPU | 256 MiB | metal-blit-copy | 完成 | 2.588 ms | 207.416 GB/s | 5.04% | 381 |

### CPU Decode-only

本节把已编码低比特权重解码到预分配 FP32 输出，用于隔离观察 unpack、码本查找、scale 应用和反量化成本。量化、内存分配与 GEMM 均不在计时范围内。

| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |
|---|---|---:|---|---|---:|---:|---:|---:|
| W4A16 decode | CPU | 4194304 elements | cpu-w4a16-decode-reference | 完成 | 3.149 ms | 1.332 Gelement/s | 3.71% | 314 |
| OCP MXFP4 decode | CPU | 4194304 elements | cpu-ocp-mxfp4-decode-reference | 完成 | 5.223 ms | 0.803 Gelement/s | 7.37% | 190 |
| GGML IQ2_XXS decode | CPU | 4194304 elements | cpu-ggml-iq2-xxs-decode-reference | 完成 | 1.246 ms | 3.365 Gelement/s | 4.42% | 795 |
| GGML IQ3_XXS decode | CPU | 4194304 elements | cpu-ggml-iq3-xxs-decode-reference | 完成 | 1.197 ms | 3.504 Gelement/s | 9.00% | 823 |

### End-to-end

本节更接近一次完整调用：包含报告声明的资源分配、确定性输入准备、执行、同步与输出消费；Metal 路径还包含 shared-resource population/readback。它回答 allocation-to-result 的有效速率，不能与 kernel-only GEMM 吞吐混排。

| 精度/工作项 | 设备 | 规模 | 后端 | 状态 | Wall 中位延迟 | 指标 | CV | 样本 |
|---|---|---:|---|---|---:|---:|---:|---:|
| FP32 allocation-to-result | CPU | 256×256×256 | cpu-reference-end-to-end | 完成 | 1.159 ms | 28.953 effective GFLOP/s | 3.43% | 859 |
| FP32 allocation-to-result | GPU | 256×256×256 | custom-metal-fp32-end-to-end | 完成 | 0.297 ms | 113.105 effective GFLOP/s | 22.63% | 3215 |


## 测试项说明

| 测试项 | 测量目标 | 如何理解结果 |
|---|---|---|
| 标准浮点 GEMM | 测量 FP32、FP16-product/FP32-accumulate、BF16-storage/FP32-compute 的矩阵乘法路径。 | 反映指定库或 kernel 在当前矩阵规模下的 achieved compute throughput；只应在明确理解 storage、compute、accumulator 和 timing scope 后比较。 |
| 整数与低比特 GEMM | 测量 W8A8 整数 GEMM，以及 W8A16、W4A16、MXFP4、IQ 的融合 decode-compute。 | 反映量化推理算子路径；`equivalent GFLOP/s` 不是原生低比特硬件 TOPS，W8A8 则使用独立的整数单位。 |
| 显式流量带宽 | 测量大工作集 read、write、copy 的同步 wall time 和 counted bytes。 | 用于观察软件可见内存访问路径；cache、write allocation 和系统流量会影响结果，不能称为精确物理 DRAM 带宽。 |
| CPU decode-only | 单独测量 packed/码本/scale 格式解码到 FP32 输出。 | 帮助区分“格式解码成本”和“GEMM 计算成本”；不包含 GEMM，也不应使用 FLOP/s。 |
| End-to-end | 测量从新资源、输入准备到同步结果消费的显式完整范围。 | 更接近调用级延迟和有效速率；包含的工作多于 kernel-only，因此不能与 GEMM kernel 吞吐直接排名。 |

## 本次报告中的后端说明

后端表示实际执行工作的软件/API/kernel 路径，不等同于独立硬件单元名称。

| 后端标识 | 类型 | 含义 |
|---|---|---|
| `accelerate-sgemm` | Apple CPU system library | Apple Accelerate CBLAS SGEMM 系统库路径。内部实现和 worker 数量不透明，结果不能直接称为 AMX 测量。 |
| `cpu-ggml-iq2-xxs-decode-reference` | CPU decode reference | 版本锁定 GGML IQ2_XXS block 的 CPU 码本/sign/scale 解码。 |
| `cpu-ggml-iq3-xxs-decode-reference` | CPU decode reference | 版本锁定 GGML IQ3_XXS block 的 CPU 码本/sign/scale 解码。 |
| `cpu-ocp-mxfp4-decode-reference` | CPU decode reference | 将 OCP MXFP4 E2M1 元素和 E8M0 scale 解码到 FP32。 |
| `cpu-reference` | CPU correctness baseline | 可移植的标量 FP32 GEMM reference，主要用于验证和基础设施基线；没有针对硬件峰值优化。 |
| `cpu-reference-end-to-end` | CPU allocation-to-result | 每个样本包含新 A/B/C 分配、确定性输入生成、同步 scalar GEMM 和输出消费；用于完整 CPU 调用范围。 |
| `cpu-reference-w8a16-decode-compute` | CPU software reference | CPU 上逐元素 INT8 权重解码、FP16 activation 转 FP32 并累加的 reference；不是原生 INT8 算力。 |
| `cpu-streaming-reference` | CPU memory path | 同步 CPU read/write/copy 循环，以显式算法字节计数，作为 host-memory software baseline。 |
| `cpu-w4a16-decode-reference` | CPU decode reference | 将 packed signed INT4 与 group scale 解码到预分配 FP32 输出。 |
| `custom-metal-bf16-storage-fp32-compute` | GPU conversion path | BF16 存储在 shader 中显式转换为 FP32 后乘法和累加；证明 bfloat pipeline 可执行，不证明原生 BF16 矩阵指令。 |
| `custom-metal-fp16-fp32-accumulate` | Auditable GPU kernel | FP16 输入和乘积、FP32 累加的自定义 Metal kernel；FP16 舍入点是算术契约的一部分。 |
| `custom-metal-fp32` | Auditable GPU kernel | 项目内可审计的自定义 Metal FP32 kernel，作为研究基线；不是高度调优的 GPU 峰值实现。 |
| `custom-metal-fp32-end-to-end` | GPU allocation-to-result | 每个样本包含 fresh host/shared resources、population、custom Metal FP32 执行、同步、readback 和消费。 |
| `custom-metal-ggml-iq2-xxs-fused` | GPU decode-compute kernel | 版本锁定 GGML IQ2_XXS 的码本/sign/scale 融合解码计算路径；不是原生 2-bit 算术。 |
| `custom-metal-ggml-iq3-xxs-fused` | GPU decode-compute kernel | 版本锁定 GGML IQ3_XXS 的码本/sign/scale 融合解码计算路径；不是原生 3-bit 算术。 |
| `custom-metal-ocp-mxfp4-fused` | GPU decode-compute kernel | 按 OCP MXFP4 E2M1/E8M0 格式软件解码并计算；不是 Apple GPU 原生 FP4/NVFP4 声明。 |
| `custom-metal-stream-read` | GPU memory kernel | 读取每个 u64 并生成可验证 checksum 的 Metal compute kernel。 |
| `custom-metal-stream-write` | GPU memory kernel | 写入变化 pattern 并在计时后验证 sentinel 的 Metal compute kernel。 |
| `custom-metal-w4a16-fused` | GPU decode-compute kernel | 在使用点解码 packed INT4 权重，与 FP16 activation 相乘并以 FP32 累加；不是原生 INT4 TOPS。 |
| `custom-metal-w8a8-i32` | Auditable integer GPU kernel | signed INT8 A/B、INT32 精确累加的自定义 Metal kernel；报告整数 operation rate，不声明特定 native dot 指令。 |
| `metal-blit-copy` | GPU blit path | 通过 Metal blit encoder 执行 shared-buffer copy；计数一次源读取和一次目标写入。 |
| `mps-matrix-multiplication-fp32` | Apple GPU system library | 通过 MPSMatrixMultiplication 执行 FP32 GPU GEMM。它是系统库 achieved throughput，不公开底层指令选择。 |

## 指标与单位说明

| 术语 | 含义 |
|---|---|
| Wall 中位延迟 | 每个正式样本的同步主机墙钟时间中位数。GPU 路径覆盖提交与等待完成；它不同于仅由设备时间戳得到的 kernel/device 时间。越低通常越好。 |
| CV | 变异系数，即样本标准差除以均值，用于观察相对抖动。越低越稳定；样本少或系统负载变化时应结合 raw samples 判断。 |
| storage / compute / accumulator | 分别表示数据存储格式、实际乘法/计算类型和累加类型；三者不能互相替代。 |
| GFLOP | 十亿次逻辑浮点操作的工作量；本报告的速率单位为 GFLOP/s。 |
| GFLOP/s | 每秒十亿次逻辑浮点操作。GEMM 按 `2×M×N×K` 计数，是 recorded path 的 achieved throughput，不是理论峰值。 |
| equivalent GFLOP/s | 将 decode-compute 算法也按 `2×M×N×K` 换算的等效速率，用于同一路径复现；不表示硬件执行了原生 INT4/FP4/IQ 浮点指令。 |
| G integer op/s | 每秒十亿次逻辑整数乘/加操作；用于 W8A8/INT32，不能称为 FLOP/s。 |
| Gelement/s | 每秒解码的十亿个逻辑元素；decode-only 不包含 GEMM。 |
| GB/s | 每秒十亿字节的显式算法流量。本项目未使用 memory-controller counter，因此不能解释成精确物理 DRAM 带宽。 |
| unsupported | 当前平台/API/probe 不支持该路径；这是能力证据，不是静默回退或测试失败。 |

## 解释边界

- 表中是所记录 API 或 kernel 路径的实测吞吐，不是硬件理论峰值。
- 低比特路径的 equivalent operation rate 是软件 decode-compute 指标，不是原生低比特 TOPS。
- 带宽是显式 counted traffic，不是 memory-controller 观测到的物理 DRAM 字节。
- `raw/` 中的原始样本是权威数据；聚合表只用于阅读。
