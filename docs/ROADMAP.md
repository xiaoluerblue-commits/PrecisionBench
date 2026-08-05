# Roadmap

## Phase 0 — 基准基础设施（当前）

- CLI 与硬件摘要；
- CPU reference FP32 GEMM；
- warm-up、原始样本、统计摘要；
- 抽样正确性验证；
- JSON/CSV 报告与测试。

完成条件：release smoke test 可运行，统计有单元测试，报告明确标识 reference backend。

## Phase 1 — Apple 标准精度

- Accelerate FP32 reference；
- MPS/Metal FP32 和 FP16；
- GPU time 与 synchronized wall time；
- capability probing 和非整 tile 尺寸验证。

完成条件：对 CPU reference 通过误差测试；公开记录 SDK/API；不同计时范围不能混排。

## Phase 2 — 带宽与实验控制

- 大工作集 Metal read/write/copy workload；
- minimum duration 停止条件；
- suite 轮转顺序和热漂移检测；
- PNG 派生图表。

完成条件：带宽指标与 GEMM effective traffic 在 schema 和 UI 中完全分离。

## Phase 3 — INT8 与 W4A16

- W8A8/INT32 与 storage-decode 模式；
- group-wise signed W4A16 pack/decode/reference；
- fused Metal decode-gemm；
- group size、scale、zero point 入报告。

完成条件：完整小矩阵和抽样大矩阵验证；融合与非融合时间边界清晰。

## Phase 4 — 标准化低比特格式

- 选择并版本锁定具体 GGUF IQ2/IQ3 layouts；
- 定义 MXFP4-like 的元素和 scale 编码；
- decode-only 与 decode-gemm；
- 可选 MLX reference backend。

完成条件：不使用模糊格式名；软件执行路径不标为 native TOPS。

