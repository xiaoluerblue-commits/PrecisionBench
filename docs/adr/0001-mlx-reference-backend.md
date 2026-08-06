# ADR 0001：暂不直接绑定 MLX C++ ABI

- 状态：Accepted
- 日期：2026-08-06
- 审计基线：MLX v0.32.0（2026-07-07 发布）

## 背景与证据

PrecisionBench 希望将 MLX 作为可选框架参考后端，而不是核心依赖。官方原生接口
位于 C++ headers，公开符号使用 `mlx::core::array`、`std::optional`、
`std::vector` 和 `std::string`；未发现承诺 ABI 稳定性的 C API。Rust 直接声明这些
符号会依赖 C++ 标准库 ABI、编译器、构建选项和具体 MLX 版本。

MLX 的量化矩阵乘法也不是任意 INT4/IQ/MXFP4 格式的同义词。
`quantized_matmul` 接收 packed weights、scales、可选 biases、transpose、group size、
bits 和 mode；`qqmm` 另有 `nvfp4` mode 和 global scales。只有逐项记录并验证 layout
后，结果才可与本项目某一格式比较。

MLX 使用惰性求值，官方提供 `eval()`，stream 接口提供 `synchronize()`。因此只计时
构图或提交是无效 benchmark。

官方来源（访问日期 2026-08-06）：

- [v0.32.0 release](https://github.com/ml-explore/mlx/releases/tag/v0.32.0)
- [MIT license](https://github.com/ml-explore/mlx/blob/v0.32.0/LICENSE)
- [C++ umbrella header](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/mlx.h)
- [quantized_matmul / qqmm](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/ops.h)
- [lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)
- [eval / synchronize declarations](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/transforms.h)

## 决策

1. 默认 Linux/macOS 构建不下载、不编译、不链接 MLX。
2. Cargo 提供空的 opt-in `mlx` feature，CLI 始终识别 `--backend mlx`。
3. 当前返回结构化 `UnsupportedBackend`：未启用时说明构建能力缺失；启用时说明
   稳定 ABI/已验证 adapter 缺失。不得静默回退后仍标为 MLX。
4. 不把 MLX affine qmm、NVFP4 qqmm 自动映射到 W4A16、OCP MXFP4 或 GGUF IQ。

## 接入验收门

- 锁定 MLX release/tag 与构建配置，并把版本写入报告；
- 使用所有权清晰且捕获 C++ 异常的小型 C ABI adapter，不直接绑定 `std::*`；
- 记录 device/stream、storage/activation/compute/accumulator（未知则为 unknown）、
  bits、group size、mode、transpose 和 scale/bias/global-scale layout；
- 分配、输入构造、首次编译和量化在计时外；每个样本 materialize 输出并同步被测
  stream；wall time 覆盖完成，且不冒充 device time；
- 完整小矩阵、奇数维度、partial group 和大型确定性抽样验证通过；
- 在真实 Apple Silicon 验证版本探测、同步和数值正确性；
- Linux 默认构建及 `--features mlx` capability/unsupported 测试继续通过。

## 后果

现在不能提供 MLX 性能数字，但用户能发现后端并得到可机器处理的失败，不会误测
submission latency 或把框架量化格式冒充项目格式。未来 adapter 被限制在独立模块，
不会污染默认依赖和现有 Metal/Accelerate 后端。
