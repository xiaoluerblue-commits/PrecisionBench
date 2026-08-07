# Apple Silicon 实机验收协议

本协议用于把“代码可交叉编译”推进到“已在真实 Apple Silicon 验证”。仓库中的实现状态
不会因为 Linux dry-run 或 Apple target 交叉编译而自动变成实机已验证。
当前 manifest protocol version 为 2；v2 在 v1 矩阵上增加 Metal FP32 end-to-end case。

## 验收矩阵

至少收集两类机器的独立归档：一台 M1/M2 和一台 M3/M4。每台机器运行同一条命令：

```bash
python3 scripts/validate_macos.py --profile full
```

默认 full profile 执行：

- `info --json`，其中包含 Metal device/family 与分层 BF16 probe；
- CPU W8A16、Accelerate、MPS、Metal FP32、FP16、BF16-storage、W4A16、W8A8、
  MXFP4 以及 pinned IQ2_XXS/IQ3_XXS 的 `7×9×35` odd-shape GEMM；
- 上述全部 GEMM backend 的单轮 `4096×4096×4096` allocation/execution smoke；
- Metal read、write、blit copy，默认 256 MiB 工作集；
- W4A16、MXFP4、IQ2_XXS、IQ3_XXS CPU decode reference。
- 计时外的 Metal FP32、FP16-product/FP32-accumulate 与 BF16-storage/FP32-compute
  odd-shape IEEE 特殊值单元测试（零值、极值、NaN 与正负 Inf）。
- Metal FP32 end-to-end `7×9×35`：fresh host/shared resources、同步执行、readback 与 validation。

4096 custom scalar kernel 可能很慢，且统一内存压力较大。这是故意保留的 smoke gate；
不能跑完时应保留 `failed` 归档，不能删除 case 后宣称 full 验收。开发期间可使用
`--profile quick` 跳过 4096 cases，或用 `--bandwidth-bytes` 调整带宽工作集，但 quick
结果不能替代 full 验收。

## 归档内容与退出状态

默认结果写入 `validation-artifacts/<UTC timestamp>/`（该目录应作为 CI artifact 或附在
release 记录中，不建议提交大型样本到 Git）：

```text
environment.json       # OS、芯片、内存、归档开始时供电快照、Xcode/SDK、Rust、Git、binary SHA-256
info.json              # PrecisionBench structured capability evidence
manifest.json          # 完整执行清单、命令、case 状态和原因
logs/*.stdout|stderr   # 每个 case 的原始控制台输出
reports/*.json         # 原始 versioned report 与 wall/device samples
```

特殊值门禁以归档 manifest 中的 `cargo test --locked --release --all-features
special_values_follow_ieee_policy_on_odd_shape -- --nocapture` 命令执行，stdout/stderr
写入对应 logs。它不是 benchmark report，不附加 `--export-json`，任何非零退出均为
`failed`；测试输出中出现 “unsupported” 也不能把正确性失败降级为能力缺失。

每个成功 report 必须能解析、使用 schema v8 并包含非空 wall samples；GEMM/decode-GEMM
还必须显式携带受支持 workload kind、structural activation datatype、operation semantics
与 unit。具有 validation
对象的 workload 还必须包含数值误差字段。CLI validation 失败会使 case 失败。

`environment.json.archive_start_power_snapshot` 只是整批运行开始时的补充快照。每个普通
report 的 `hardware.execution_context` 是该 case 完成、报告组装时的结构化 observation，
并保留 source/reason；两者时间边界不同，不应用前者覆盖后者。若运行中供电状态变化，
应保留这种差异并判定实验不可直接比较，而不是选择其中一个值隐藏矛盾。

脚本退出码严格区分：

- `0`：全部执行并通过；
- `1`：至少一个 build、执行、report 或 validation 失败；
- `2`：没有普通失败，但至少一个 case 为 `unsupported`，整体状态为
  `incomplete-unsupported`；
- `64`：不在 Darwin arm64 上运行，拒绝创建实机验收声明。

`unsupported` 是有效的能力观察，但不是通过。例如 M1/M2 上 BF16 shader 不受支持时，
case 和整体归档必须保持 unsupported/incomplete；M3/M4 也必须以实际 probe 和 pipeline
结果为准，不能按芯片名字推断。

## Dry-run 与人工复核

维护者可在非 macOS CI 静态验证 case matrix：

```bash
python3 scripts/validate_macos.py --profile full --dry-run \
  --allow-non-macos-dry-run --output /tmp/precisionbench-plan
```

dry-run manifest 固定记录 `platform_verified=false`、`status=not-run`，所有 case 均为
`not-run`，没有任何硬件结论。正式归档复核时还应确认：Git 工作区状态、供电状态、
SDK 版本、raw wall/device sample 数量、validation 指标，以及所有 unsupported/failed
原因。M1/M2 与 M3/M4 两份 full 归档都完整后，才可单独提交文档变更更新对应阶段状态。

GitHub Actions 的 macOS compile job 只为 `aarch64-apple-darwin` 运行 Clippy 与
`cargo test --no-run`。即使该 job
位于 Apple 托管 runner，也没有执行本协议的 full case matrix、采集环境归档或审核
unsupported，因此不能作为实机验收记录。

## 两份归档的离线复核

收集到两份候选 full 归档后，应使用仓库内与 protocol v2 配套的离线验证器：

```bash
python3 scripts/verify_macos_archives.py \
  /path/to/m1-or-m2-archive /path/to/m3-or-m4-archive
```

机器可读输出与留档结果分别使用 `--json` 和 `--export-json verification.json`。
验证器不执行硬件 workload，因而可在 Linux CI 或发布机上离线运行。它也不会仅信任
`manifest.status=passed`，而会重新检查固定的 32-case full 矩阵、每份原始 schema-v8
report、非空且有限的 wall samples、validation、execution context、device samples
全有或全无语义、odd/4096 shape、backend/format/operation identity，以及严格特殊值测试
的命令和日志。

离线复核还要求特殊值日志明确显示目标过滤测试实际运行且至少一项通过，不能用 Cargo
的“零项测试、退出码 0”代替。`info.json` 必须保留实际观察到的 arm64、Metal device、
family 与分层 BF16 probe；validation 必须具有非零覆盖数，exact 与 fused low-bit 路径
分别服从其版本锁定的 exact/tolerance contract。GPU 报告不能通过同时删除 device timing
字段来绕过全有或全无检查，end-to-end timing status 必须与数组状态一致。

芯片代际只接受归档时 `sysctl -n machdep.cpu.brand_string` 成功观察到的 Apple M1–M4
字符串，并与 `info.json` 和每份 report 的 chip 字段交叉核对；文件名或人工标签不算
硬件证据。两份归档必须恰好覆盖 M1/M2 与 M3/M4，并来自相同的完整 Git revision，
所有报告也必须使用同一个 tool version。未知芯片、dirty worktree、不同 revision、quick、
dry-run、unsupported、failed 或 not-run 都会使复核失败。二进制哈希仍保留在各归档内；
由于不同 macOS/Xcode toolchain 的构建产物不承诺逐字节可复现，验证器不会错误地要求
两台机器的 binary SHA-256 相同。
同一归档内已观察到的供电来源或 Low Power Mode 若发生变化，或两份归档各自稳定观察到
但值不相容，验证器会拒绝直接比较。`unknown` 仍保持 unknown，不会被猜测成某个稳定值；
它不会制造错误的硬件结论，但也限制后续性能比较的控制强度。
