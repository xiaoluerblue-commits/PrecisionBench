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

## 无 clone 投稿与公开结果比较

安装 GitHub CLI 后，可以在 assessment 完成时直接创建数据 PR。认证按以下优先级选择：
命令行 `--github-token`、环境变量 `GH_TOKEN`/`GITHUB_TOKEN`、最后是 `gh auth login`
保存的系统安全存储凭据。推荐交互环境使用 `gh auth login`，自动化环境使用 `GH_TOKEN`。

```bash
gh auth login
precision-bench assess --profile standard --submit

# CI / automation（避免 token 出现在 shell history 或进程参数中）
GH_TOKEN="$YOUR_GITHUB_TOKEN" precision-bench assess --profile standard --submit --yes

# 必要时也可显式指定；这种方式可能被 shell history 或进程列表记录
precision-bench assess --profile standard --submit --yes --github-token "$YOUR_GITHUB_TOKEN"
```

`--submit` 会复用 public-safe 校验并请求明确的公开授权；自动化环境使用 `--yes`。也可以对
已有目录运行 `precision-bench submit <assessment> [--dry-run|--yes]`。投稿通过 GitHub API
按账号关系直接使用目标仓库或创建 fork，并创建 Git objects、分支和 PR，不需要本地 clone。
新运行使用匿名内容摘要作为末级目录，
所以同设备、同 release、同 profile 的多人结果不会覆盖。token 需要能够读取用户信息、创建
fork/分支并向目标仓库创建 PR；fine-grained token 应授予相应仓库的 Contents 与 Pull
requests 读写权限。PrecisionBench 只通过子进程环境把显式 token 交给 `gh`，不会把它写入
报告、投稿 bundle、日志或 GitHub API 参数。若系统安全存储不可用，可改用 `GH_TOKEN`，
无需重新执行 `gh auth login`。

`gh` 子进程会继承 PrecisionBench 进程的 `HTTPS_PROXY`、`HTTP_PROXY`、`ALL_PROXY`
及对应小写变量和 `NO_PROXY`；无需为 PrecisionBench 单独配置代理。例如：

```bash
HTTPS_PROXY=http://127.0.0.1:7890 \
  precision-bench assess --profile standard --submit --yes
```

如果浏览器或 `curl` 经代理可用，但 `gh api user --jq .login` 反复出现 TLS handshake
timeout、unexpected EOF，可让 GitHub API 直连，同时保留其他流量的代理：

```bash
NO_PROXY=api.github.com,github.com no_proxy=api.github.com,github.com \
  precision-bench assess --profile standard --submit --yes
```

若错误中仍显示 `GitHub CLI command failed (auth status)`，正在运行的是包含旧认证探针的
二进制；从源码使用时请先执行 `cargo build --release`，再运行
`./target/release/precision-bench`。新流程直接用 `gh api user` 验证凭据，不再调用可能阻塞
macOS keyring 的 `gh auth status`。

当登录账号就是 `--repository` 的 owner 时，投稿会直接在该仓库创建临时分支并发起 PR，
不会尝试 fork 自己。只有投稿到其他 owner 的仓库时才会创建或复用用户 fork。只读 GitHub
API 请求遇到 TLS handshake timeout、unexpected EOF 等瞬时网络错误时会带短退避最多尝试五次；
资源探测只有明确收到 HTTP 404 才视为不存在，其他错误不会再误触发 fork。
投稿默认把 GitHub CLI HTTP timeout 提高到 60 秒，以适应代理握手；用户已设置
`GH_HTTP_TIMEOUT` 时保留用户值。
Git blob、tree 和 commit 使用内容寻址，相同请求可安全重复；这些写入遇到同类瞬时网络
错误时也会带短退避最多尝试五次。

```bash
precision-bench compare --list-published
precision-bench compare precisionbench-results --published apple-m3-pro-18gb
```

官方 Pages 同时发布 schema-v1 catalog 和 catalog 完整列出的公开 assessment 文件。CLI 只
接受 HTTPS（测试可使用 `file://`），缓存前后均核对文件大小和 SHA-256，并只选择与本地
assessment profile/schema 相同的条目。Catalog 只来自默认分支已经合并的数据；PR 中未经
审查的结果不会参与选择。CI 的结构验证也不构成独立硬件复测证据。

## English report

Use `--language english` to generate an English `summary.md`. JSON field names and raw report
schemas do not change with the presentation language, so automation can consume either bundle.
