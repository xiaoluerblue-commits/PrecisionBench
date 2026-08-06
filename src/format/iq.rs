use serde::Serialize;

/// GGUF importance-quantization names considered by Phase 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IqFormat {
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq3S,
}

/// Structured capability result used until a layout is version-locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UnsupportedFormat {
    pub format: IqFormat,
    pub supported: bool,
    pub reason: &'static str,
    pub required_evidence: &'static str,
}

pub fn iq_reference_support(format: IqFormat) -> UnsupportedFormat {
    UnsupportedFormat {
        format,
        supported: false,
        reason: "GGUF IQ layouts are implementation-versioned and no layout is pinned yet",
        required_evidence: "pinned llama.cpp commit, exact block struct and trusted test vectors",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_named_iq_variant_is_explicitly_unsupported() {
        for format in [
            IqFormat::Iq2Xxs,
            IqFormat::Iq2Xs,
            IqFormat::Iq3Xxs,
            IqFormat::Iq3S,
        ] {
            let support = iq_reference_support(format);
            assert!(!support.supported);
            assert!(!support.reason.is_empty());
            assert!(support.required_evidence.contains("test vectors"));
        }
    }
}
