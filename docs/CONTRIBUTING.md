# Contributing

提交新 backend 或格式前，请先阅读 `DESIGN.md`。每项能力需要：明确的数据布局、实际计算与累加类型、计时边界、reference 实现、误差容限和至少一个非对齐尺寸测试。

本地检查：

```bash
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features
cargo run --release -- gemm --backend cpu-reference --m 64 --n 65 --k 63 \
  --min-runs 5 --min-duration 0 --max-runs 5 --warmup 1
```

性能变更需附原始 JSON，并说明硬件 SKU、macOS/SDK、供电状态和测试前后的运行趋势。不要只提交终端截图。

Apple backend 的实机验收使用 `python3 scripts/validate_macos.py --profile full`，并按
[`MACOS_VALIDATION.md`](MACOS_VALIDATION.md) 保存完整归档。交叉编译或 dry-run 不能
用于把 ROADMAP 状态改成“实机已验证”。

GitHub Actions 的 Linux job 执行上述门禁并静态生成 macOS validation dry-run manifest。
macOS job 只为 `aarch64-apple-darwin` 编译、链接 Apple-only API 和测试目标，不执行性能工作量，因此也不构成
`MACOS_VALIDATION.md` 定义的 M1/M2 或 M3/M4 实机验收。依赖解析必须使用已提交的
`Cargo.lock`；CI 和正式验收构建均使用 `--locked`，锁文件变化应作为普通代码变更审查。
