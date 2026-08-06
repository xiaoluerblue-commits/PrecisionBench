//! Reserved MLX integration boundary; rationale and acceptance gates are in ADR 0003.

pub(crate) const UNAVAILABLE_REASON: &str = "the mlx feature is enabled, but MLX v0.32.0 exposes no stable C ABI; a version-pinned C++ adapter with explicit eval/synchronize and Apple Silicon validation has not been accepted yet (see docs/adr/0003-mlx-reference-backend.md)";
