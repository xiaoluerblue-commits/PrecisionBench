//! Pinned GGML importance-quantization formats.
//!
//! `IQ2_XXS` is derived from ggml-org/llama.cpp commit
//! c8e03ce8122b7af76f836d53efde6df1ce5ec437. The copied codebook is MIT
//! licensed; see `docs/THIRD_PARTY.md`.

use half::f16;
use serde::Serialize;
use std::fmt;

pub const IQ2_XXS_QK: usize = 256;
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const IQ2_XXS_UPSTREAM_COMMIT: &str = "c8e03ce8122b7af76f836d53efde6df1ce5ec437";
#[cfg(any(test, target_os = "macos"))]
pub(crate) const IQ2_XXS_ORACLE_BLOCK: [u8; IQ2_XXS_BLOCK_BYTES] = [
    0x00, 0x3c, 0x00, 0xff, 0x07, 0x03, 0x80, 0x80, 0x60, 0x10, 0x1f, 0xee, 0x1a, 0x20, 0x11, 0x4c,
    0xc8, 0x25, 0x3e, 0xdd, 0x2d, 0x3d, 0xa2, 0x17, 0x30, 0x3b, 0x5d, 0xcc, 0x40, 0x5a, 0x33, 0xe3,
    0x97, 0x40, 0x7c, 0xbb, 0x53, 0x77, 0xc4, 0xae, 0xff, 0x55, 0x9b, 0xaa, 0x66, 0x94, 0x55, 0x7a,
    0x47, 0x6b, 0xba, 0x99, 0x79, 0xb1, 0xe6, 0x05, 0xaf, 0x70, 0xd9, 0x88, 0x8c, 0xce, 0x77, 0xd1,
    0x16, 0x86,
];
pub const IQ3_XXS_QK: usize = 256;
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;
pub const IQ3_XXS_UPSTREAM_COMMIT: &str = IQ2_XXS_UPSTREAM_COMMIT;
#[cfg(any(test, target_os = "macos"))]
pub(crate) const IQ3_XXS_ORACLE_BLOCK: [u8; IQ3_XXS_BLOCK_BYTES] = [
    0x00, 0x3c, 0x03, 0x28, 0x4d, 0x72, 0x97, 0xbc, 0xe1, 0x06, 0x20, 0x45, 0x6a, 0x8f, 0xb4, 0xd9,
    0xfe, 0x23, 0x3d, 0x62, 0x87, 0xac, 0xd1, 0xf6, 0x1b, 0x40, 0x5a, 0x7f, 0xa4, 0xc9, 0xee, 0x13,
    0x38, 0x5d, 0x77, 0x9c, 0xc1, 0xe6, 0x0b, 0x30, 0x55, 0x7a, 0x94, 0xb9, 0xde, 0x03, 0x28, 0x4d,
    0x72, 0x97, 0xb1, 0xd6, 0xfb, 0x20, 0x45, 0x6a, 0x8f, 0xb4, 0xce, 0xf3, 0x18, 0x3d, 0x62, 0x87,
    0xac, 0xd1, 0x80, 0x80, 0x60, 0x10, 0x11, 0x4c, 0xc8, 0x25, 0xa2, 0x17, 0x30, 0x3b, 0x33, 0xe3,
    0x97, 0x40, 0xc4, 0xae, 0xff, 0x55, 0x55, 0x7a, 0x47, 0x6b, 0xe6, 0x05, 0xaf, 0x70, 0x77, 0xd1,
    0x16, 0x86,
];

/// GGUF importance-quantization names considered by Phase 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IqFormat {
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq3S,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct IqFormatSupport {
    pub format: IqFormat,
    pub supported: bool,
    pub reason: &'static str,
    pub required_evidence: &'static str,
    pub upstream_commit: Option<&'static str>,
}

/// Backwards-compatible name for the capability record.
pub type UnsupportedFormat = IqFormatSupport;

pub fn iq_reference_support(format: IqFormat) -> IqFormatSupport {
    if matches!(format, IqFormat::Iq2Xxs | IqFormat::Iq3Xxs) {
        IqFormatSupport {
            format,
            supported: true,
            reason: "CPU decode reference pinned to a specific llama.cpp implementation",
            required_evidence: "satisfied: layout, tables, license, and upstream-generated vector",
            upstream_commit: Some(match format {
                IqFormat::Iq3Xxs => IQ3_XXS_UPSTREAM_COMMIT,
                _ => IQ2_XXS_UPSTREAM_COMMIT,
            }),
        }
    } else {
        IqFormatSupport {
            format,
            supported: false,
            reason: "this GGUF IQ variant has no version-locked local codec",
            required_evidence: "pinned llama.cpp commit, exact block struct and trusted test vectors",
            upstream_commit: None,
        }
    }
}

/// One serialized little-endian GGML `block_iq3_xxs` (256 values, 98 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iq3XxsBlock {
    scale_bits: u16,
    qs: [u8; 96],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iq3XxsTensor {
    encoded: Vec<u8>,
}

impl Iq3XxsTensor {
    pub fn from_bytes(encoded: Vec<u8>) -> Result<Self, Iq3XxsError> {
        if encoded.is_empty() || !encoded.len().is_multiple_of(IQ3_XXS_BLOCK_BYTES) {
            return Err(Iq3XxsError::InvalidTensorLength {
                actual: encoded.len(),
            });
        }
        Ok(Self { encoded })
    }
    pub fn encoded(&self) -> &[u8] {
        &self.encoded
    }
    pub fn logical_elements(&self) -> usize {
        self.encoded.len() / IQ3_XXS_BLOCK_BYTES * IQ3_XXS_QK
    }
    pub fn decode_into(&self, output: &mut [f32]) -> Result<(), Iq3XxsError> {
        let expected = self.logical_elements();
        if output.len() != expected {
            return Err(Iq3XxsError::InvalidOutputLength {
                actual: output.len(),
                expected,
            });
        }
        for (bytes, decoded) in self
            .encoded
            .chunks_exact(IQ3_XXS_BLOCK_BYTES)
            .zip(output.chunks_exact_mut(IQ3_XXS_QK))
        {
            decoded.copy_from_slice(&Iq3XxsBlock::from_bytes(bytes)?.dequantize());
        }
        Ok(())
    }
}

impl Iq3XxsBlock {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Iq3XxsError> {
        if bytes.len() != IQ3_XXS_BLOCK_BYTES {
            return Err(Iq3XxsError::InvalidBlockLength {
                actual: bytes.len(),
            });
        }
        let mut qs = [0; 96];
        qs.copy_from_slice(&bytes[2..]);
        Ok(Self {
            scale_bits: u16::from_le_bytes([bytes[0], bytes[1]]),
            qs,
        })
    }
    pub fn to_bytes(&self) -> [u8; IQ3_XXS_BLOCK_BYTES] {
        let mut bytes = [0; IQ3_XXS_BLOCK_BYTES];
        bytes[..2].copy_from_slice(&self.scale_bits.to_le_bytes());
        bytes[2..].copy_from_slice(&self.qs);
        bytes
    }
    /// Decode exactly as pinned llama.cpp's generic `dequantize_row_iq3_xxs`.
    pub fn dequantize(&self) -> [f32; IQ3_XXS_QK] {
        let d = f16::from_bits(self.scale_bits).to_f32();
        let mut output = [0.0; IQ3_XXS_QK];
        for group in 0..8 {
            let metadata_offset = 64 + group * 4;
            let metadata = u32::from_le_bytes(
                self.qs[metadata_offset..metadata_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            let scale = d * (0.5 + (metadata >> 28) as f32) * 0.5;
            for lane in 0..4 {
                let signs = IQ2_XS_SIGNS[((metadata >> (7 * lane)) & 127) as usize];
                let grid1 = IQ3_XXS_GRID[self.qs[group * 8 + lane * 2] as usize].to_le_bytes();
                let grid2 = IQ3_XXS_GRID[self.qs[group * 8 + lane * 2 + 1] as usize].to_le_bytes();
                let base = group * 32 + lane * 8;
                for element in 0..4 {
                    output[base + element] = scale
                        * f32::from(grid1[element])
                        * if signs & (1 << element) != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                    output[base + element + 4] = scale
                        * f32::from(grid2[element])
                        * if signs & (1 << (element + 4)) != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                }
            }
        }
        output
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Iq3XxsError {
    #[error("IQ3_XXS block must contain {IQ3_XXS_BLOCK_BYTES} bytes, got {actual}")]
    InvalidBlockLength { actual: usize },
    #[error(
        "IQ3_XXS tensor must contain a non-zero whole number of {IQ3_XXS_BLOCK_BYTES}-byte blocks, got {actual} bytes"
    )]
    InvalidTensorLength { actual: usize },
    #[error("IQ3_XXS output contains {actual} elements, expected {expected}")]
    InvalidOutputLength { actual: usize, expected: usize },
}

/// One serialized little-endian GGML `block_iq2_xxs` (256 values, 66 bytes).
#[derive(Clone, PartialEq, Eq)]
pub struct Iq2XxsBlock {
    scale_bits: u16,
    quants: [u16; 32],
}

/// A contiguous sequence of complete serialized GGML `block_iq2_xxs` blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iq2XxsTensor {
    encoded: Vec<u8>,
}

impl Iq2XxsTensor {
    pub fn from_bytes(encoded: Vec<u8>) -> Result<Self, Iq2XxsError> {
        if encoded.is_empty() || !encoded.len().is_multiple_of(IQ2_XXS_BLOCK_BYTES) {
            return Err(Iq2XxsError::InvalidTensorLength {
                actual: encoded.len(),
            });
        }
        Ok(Self { encoded })
    }

    pub fn encoded(&self) -> &[u8] {
        &self.encoded
    }

    pub fn logical_elements(&self) -> usize {
        self.encoded.len() / IQ2_XXS_BLOCK_BYTES * IQ2_XXS_QK
    }

    pub fn decode_into(&self, output: &mut [f32]) -> Result<(), Iq2XxsError> {
        let expected = self.logical_elements();
        if output.len() != expected {
            return Err(Iq2XxsError::InvalidOutputLength {
                actual: output.len(),
                expected,
            });
        }
        for (bytes, decoded) in self
            .encoded
            .chunks_exact(IQ2_XXS_BLOCK_BYTES)
            .zip(output.chunks_exact_mut(IQ2_XXS_QK))
        {
            decoded.copy_from_slice(&Iq2XxsBlock::from_bytes(bytes)?.dequantize());
        }
        Ok(())
    }
}

impl fmt::Debug for Iq2XxsBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Iq2XxsBlock")
            .field("scale_bits", &format_args!("{:#06x}", self.scale_bits))
            .field("quants", &&self.quants[..])
            .finish()
    }
}

impl Iq2XxsBlock {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Iq2XxsError> {
        if bytes.len() != IQ2_XXS_BLOCK_BYTES {
            return Err(Iq2XxsError::InvalidBlockLength {
                actual: bytes.len(),
            });
        }
        let scale_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut quants = [0_u16; 32];
        for (word, pair) in quants.iter_mut().zip(bytes[2..].chunks_exact(2)) {
            *word = u16::from_le_bytes([pair[0], pair[1]]);
        }
        Ok(Self { scale_bits, quants })
    }

    pub fn to_bytes(&self) -> [u8; IQ2_XXS_BLOCK_BYTES] {
        let mut bytes = [0_u8; IQ2_XXS_BLOCK_BYTES];
        bytes[..2].copy_from_slice(&self.scale_bits.to_le_bytes());
        for (pair, word) in bytes[2..].chunks_exact_mut(2).zip(self.quants) {
            pair.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Decode exactly as pinned llama.cpp's generic `dequantize_row_iq2_xxs`.
    pub fn dequantize(&self) -> [f32; IQ2_XXS_QK] {
        let d = f16::from_bits(self.scale_bits).to_f32();
        let mut output = [0.0_f32; IQ2_XXS_QK];
        for group in 0..8 {
            let mut packed = [0_u8; 8];
            for (dst, word) in packed
                .chunks_exact_mut(2)
                .zip(&self.quants[group * 4..group * 4 + 4])
            {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            let metadata = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]);
            let group_scale = d * (0.5 + (metadata >> 28) as f32) * 0.25;
            for lane in 0..4 {
                let grid = IQ2_XXS_GRID[packed[lane] as usize].to_le_bytes();
                let signs = IQ2_XS_SIGNS[((metadata >> (7 * lane)) & 127) as usize];
                let base = group * 32 + lane * 8;
                for element in 0..8 {
                    let sign = if signs & (1 << element) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    output[base + element] = group_scale * f32::from(grid[element]) * sign;
                }
            }
        }
        output
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Iq2XxsError {
    InvalidBlockLength { actual: usize },
    InvalidTensorLength { actual: usize },
    InvalidOutputLength { actual: usize, expected: usize },
}

impl fmt::Display for Iq2XxsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockLength { actual } => write!(
                f,
                "IQ2_XXS block must contain {IQ2_XXS_BLOCK_BYTES} bytes, got {actual}"
            ),
            Self::InvalidTensorLength { actual } => write!(
                f,
                "IQ2_XXS tensor must contain a non-zero whole number of {IQ2_XXS_BLOCK_BYTES}-byte blocks, got {actual} bytes"
            ),
            Self::InvalidOutputLength { actual, expected } => write!(
                f,
                "IQ2_XXS output contains {actual} elements, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for Iq2XxsError {}

const IQ2_XS_SIGNS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149,
    150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170,
    43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212,
    85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232,
    105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123,
    252, 125, 126, 255,
];

// Each 16 hex digits encode one upstream uint64_t constant. The generic
// decoder views it as little-endian bytes, which is made explicit above.
const IQ2_XXS_GRID_HEX: &str = concat!(
    "0808080808080808080808080808082b08080808080819190808080808082b080808080808082b2b0808080808190819080808080819190808080808082b0808",
    "08080808082b082b08080808082b2b0808080808082b2b2b0808080819080819080808081908190808080808191908080808080819192b0808080808192b0819",
    "08080808192b1908080808082b080808080808082b08082b080808082b082b2b080808082b2b082b080808190808081908080819080819080808081908190808",
    "08080819081919190808081919080808080808192b081908080808192b192b080808082b080808080808082b0808082b0808082b082b082b0808082b2b08082b",
    "08081908080808190808190808081908080819080819080808081908082b081908081908082b19080808190819080808080819081908082b0808190819082b08",
    "08081908192b0808080819082b080819080819082b081908080819082b190808080819082b2b19080808191908080808080819190808082b0808191908082b08",
    "08081919082b0808080819191908192b08081919192b2b19080819192b080808080819192b1908190808192b08082b190808192b081908080808192b19080808",
    "0808192b2b0819080808192b2b2b190808082b080808080808082b080808191908082b0808082b0808082b080819190808082b08082b2b0808082b0819080819",
    "08082b081908190808082b081919080808082b081919082b08082b082b082b0808082b190808190808082b191908080808082b2b0808082b08082b2b08191908",
    "08190808080808190819080808081908081908080819080808190808082b0819081908081908080808190808192b0808081908082b081908081908082b190808",
    "081908082b19191908190819080808080819081908082b0808190819082b080808190819191908080819081919192b2b081908192b0808080819082b082b1908",
    "0819082b1908191908191908080808080819190808082b0808191908082b080808191908082b19190819190819082b19081919082b0808080819191908192b08",
    "08191919192b082b0819192b080808080819192b0819192b08192b080808081908192b080808190808192b080819080808192b081908080808192b082b080819",
    "08192b190808080808192b190808191908192b192b2b080808192b2b19190819082b080808080808082b08080808082b082b080808082b2b082b080819081908",
    "082b0808192b0819082b08082b080808082b08082b08082b082b0819082b2b19082b081919082b08082b082b08080808082b082b0808082b082b190808080819",
    "082b190808081908082b190808190808082b190819080808082b19081919192b082b191908080808082b191919080819082b1919192b1908082b192b2b190808",
    "082b2b0808082b08082b2b08082b0808082b2b082b191908082b2b2b190819081908080808080819190808080808190819080808081908081908080808192b08",
    "19080808082b081919080808082b190819080808190808081908080819082b08190808081919192b19080808192b0808190808082b080819190808082b081908",
    "190808082b190808190808190808080819080819082b080819080819192b0819190808192b080808190808192b0819191908082b080808191908082b08190808",
    "1908082b19082b081908082b1919192b1908082b192b2b0819081908080808081908190808082b0819081908082b0808190819082b080808190819082b192b19",
    "190819190819082b19081919082b19081908192b0808080819082b080808081919082b080808190819082b080819080819082b081908080819082b0819081919",
    "19082b190808080819082b1919192b0819082b19192b081919082b192b08082b19082b2b1908191919082b2b2b19080819190808080808081919080808082b08",
    "19190808081908191919080808192b1919190808082b0808191908082b080808191908082b082b081919081908081908191908191908082b191908192b2b1908",
    "1919082b2b190819191919082b190808191919082b19082b1919191908082b2b1919192b080808191919192b1919190819192b080808080819192b0808190819",
    "19192b0808192b1919192b08192b190819192b191908080819192b2b08082b08192b080808081908192b080808190808192b080819080808192b0808192b2b08",
    "192b081908080808192b081919191919192b082b08192b08192b082b192b0808192b190808080808192b190808081919192b191908190808192b19190819082b",
    "192b19192b081908192b2b081908082b2b080808080808082b0808080808082b2b08080808082b2b2b080808190808192b0808082b08082b2b08081908081908",
    "2b08081908192b082b080819190808082b08082b081908192b081908080808192b081908080819082b081908081908082b081908081919192b08190819080808",
    "2b081908192b08082b081919080808082b0819191908192b2b0819192b1919082b08192b08082b192b08192b190808082b08192b192b08082b082b080808082b",
    "2b082b19080819082b082b2b081908192b190808080819082b190808081908082b190808082b19082b190808190808082b1908082b2b08192b1908190819192b",
    "2b1908192b0808082b19082b190819192b191908080808082b191908082b082b2b191908190819082b191919191908192b192b082b0808192b192b19082b0808",
    "2b2b08080808082b2b2b0808191908082b2b08082b0819192b2b081908082b192b2b082b080808082b2b190808192b082b2b2b08191908082b2b2b1908081908",
);

const fn hex_nibble(byte: u8) -> u64 {
    match byte {
        b'0'..=b'9' => (byte - b'0') as u64,
        b'a'..=b'f' => (byte - b'a' + 10) as u64,
        _ => panic!("invalid IQ2_XXS grid hex"),
    }
}

const fn decode_grid() -> [u64; 256] {
    let bytes = IQ2_XXS_GRID_HEX.as_bytes();
    let mut grid = [0_u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut value = 0_u64;
        let mut digit = 0;
        while digit < 16 {
            value = (value << 4) | hex_nibble(bytes[i * 16 + digit]);
            digit += 1;
        }
        grid[i] = value;
        i += 1;
    }
    grid
}

const IQ2_XXS_GRID: [u64; 256] = decode_grid();

/// Exact lookup tables from the pinned GGML implementation, exposed only to
/// the audited custom Metal backend. Keeping these as buffers avoids silently
/// substituting a different IQ2 codebook in shader source.
#[cfg(target_os = "macos")]
pub(crate) fn iq2_xxs_grid() -> &'static [u64; 256] {
    &IQ2_XXS_GRID
}

#[cfg(target_os = "macos")]
pub(crate) fn iq2_xxs_signs() -> &'static [u8; 128] {
    &IQ2_XS_SIGNS
}

// Each eight hex digits encode one pinned upstream uint32_t constant.
const IQ3_XXS_GRID_HEX: &str = concat!(
    "04040404040404140404042404040c0c04040c1c04040c3e040414040404141404041c0c0404241404043e1c04043e2c040c040c040c041c040c0c04040c0c14",
    "040c140c040c142c040c1c04040c1c14040c240c040c2c24040c3e0404140404041404140414042404140c0c041414040414141404141c0c04141c1c04141c3e",
    "04142c0c04142c3e04143e2c041c040c041c043e041c0c04041c0c14041c142c041c3e0404240c1c04241c3e0424242404242c3e04243e1c04243e2c042c040c",
    "042c043e042c1c14042c2c1404341c2c04343424043e0c04043e0c24043e0c34043e241c043e340c0c04040c0c04041c0c040c040c040c140c04140c0c04141c",
    "0c041c040c041c140c041c240c04243e0c042c040c0c04040c0c04140c0c0c0c0c0c14040c0c14140c14040c0c14041c0c140c040c140c140c14140c0c141c04",
    "0c143e140c1c04040c1c04140c1c14040c1c1c0c0c1c24340c1c34340c24040c0c24042c0c242c040c2c14040c2c14240c2c24340c2c3e0c0c34042c0c3e1414",
    "0c3e2404140404041404041414040c0c14040c1c14041404140414141404143414041c0c14042414140c040c140c041c140c042c140c0c04140c0c14140c140c14",
    "0c1c04140c341c140c343e140c3e04141404041414041414140c0c14140c3e141414041414141414141c3e1414240414142c2c141c040c141c0c04141c0c24141c",
    "3e04141c3e2414241c2c14242c1c142c041c142c143e142c240c142c3e24143e040c143e041c143e0c34143e242c1c04040c1c040c041c040c141c04140c1c0414",
    "1c1c042c041c04342c1c043e141c0c04041c0c04141c0c14041c0c1c0c1c0c24241c0c24341c14040c1c14041c1c140c041c14142c1c142c141c143e141c1c0c",
    "0c1c1c1c1c1c241c041c24243e1c243e141c2c04041c2c04341c2c14141c2c2c2c1c340c241c341c341c34341c1c3e1c1c1c3e34042404042424040c3e24041c",
    "2c24041c3e24042c1c24042c3e240c3e242414140424141c3e241424042414340424143434241c043e241c242c2424042424242c0c24243424242c142c242c241c",
    "242c3e04243e042c243e0c04243e0c14243e1c042c040c142c04240c2c043e042c0c04042c0c04342c0c14342c0c2c2c2c140c242c141c142c143e142c1c0414",
    "2c1c2c1c2c240c042c24141c2c24143e2c243e142c2c04142c2c1c0c2c342c042c3e14242c3e241434041424340424243404243434043424340c140c340c340c34",
    "140c3e34143424341c1c04341c1c3434242424342c042c342c2c1434341c1c343e041c343e140c3e04041c3e04042c3e04043e3e040c043e041c143e042c143e",
    "0c14343e0c24043e140c143e14242c3e142c143e1c04043e1c0c2c3e1c1c1c3e1c34043e24140c3e24240c3e2c04043e2c04143e2c14243e341c04"
);

const fn decode_iq3_grid() -> [u32; 256] {
    let bytes = IQ3_XXS_GRID_HEX.as_bytes();
    let mut grid = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut value = 0;
        let mut digit = 0;
        while digit < 8 {
            value = (value << 4) | hex_nibble(bytes[i * 8 + digit]) as u32;
            digit += 1;
        }
        grid[i] = value;
        i += 1;
    }
    grid
}

const IQ3_XXS_GRID: [u32; 256] = decode_iq3_grid();

#[cfg(target_os = "macos")]
pub(crate) fn iq3_xxs_grid() -> &'static [u32; 256] {
    &IQ3_XXS_GRID
}

#[cfg(target_os = "macos")]
pub(crate) fn iq3_xxs_signs() -> &'static [u8; 128] {
    &IQ2_XS_SIGNS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_is_variant_specific_and_pinned() {
        let pinned = iq_reference_support(IqFormat::Iq2Xxs);
        assert!(pinned.supported);
        assert_eq!(pinned.upstream_commit, Some(IQ2_XXS_UPSTREAM_COMMIT));
        let iq3 = iq_reference_support(IqFormat::Iq3Xxs);
        assert!(iq3.supported);
        assert_eq!(iq3.upstream_commit, Some(IQ3_XXS_UPSTREAM_COMMIT));
        for format in [IqFormat::Iq2Xs, IqFormat::Iq3S] {
            let support = iq_reference_support(format);
            assert!(!support.supported);
            assert!(support.required_evidence.contains("test vectors"));
        }
    }

    #[test]
    fn serialized_block_round_trips_and_rejects_other_lengths() {
        let mut bytes = [0_u8; IQ2_XXS_BLOCK_BYTES];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = i as u8;
        }
        let block = Iq2XxsBlock::from_bytes(&bytes).unwrap();
        assert_eq!(block.to_bytes(), bytes);
        assert_eq!(
            Iq2XxsBlock::from_bytes(&bytes[..65]),
            Err(Iq2XxsError::InvalidBlockLength { actual: 65 })
        );
    }

    #[test]
    fn tensor_decodes_an_odd_number_of_complete_blocks_into_preallocated_output() {
        let mut encoded = Vec::new();
        for block in 0..3_u8 {
            let mut bytes = [0_u8; IQ2_XXS_BLOCK_BYTES];
            bytes[..2]
                .copy_from_slice(&f16::from_f32(f32::from(block + 1)).to_bits().to_le_bytes());
            for (index, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = block.wrapping_mul(67).wrapping_add(index as u8);
            }
            encoded.extend_from_slice(&bytes);
        }
        let tensor = Iq2XxsTensor::from_bytes(encoded.clone()).unwrap();
        assert_eq!(tensor.encoded(), encoded);
        assert_eq!(tensor.logical_elements(), 3 * IQ2_XXS_QK);
        let mut output = vec![0.0; tensor.logical_elements()];
        tensor.decode_into(&mut output).unwrap();
        for (block, decoded) in output.chunks_exact(IQ2_XXS_QK).enumerate() {
            let offset = block * IQ2_XXS_BLOCK_BYTES;
            let expected =
                Iq2XxsBlock::from_bytes(&tensor.encoded()[offset..offset + IQ2_XXS_BLOCK_BYTES])
                    .unwrap()
                    .dequantize();
            assert_eq!(decoded, expected);
        }
        let short_len = output.len() - 1;
        assert_eq!(
            tensor.decode_into(&mut output[..short_len]),
            Err(Iq2XxsError::InvalidOutputLength {
                actual: 3 * IQ2_XXS_QK - 1,
                expected: 3 * IQ2_XXS_QK,
            })
        );
        assert!(Iq2XxsTensor::from_bytes(vec![0; IQ2_XXS_BLOCK_BYTES * 3 - 1]).is_err());
    }

    #[test]
    fn dequant_matches_pinned_upstream_vector_bit_for_bit() {
        // Generated by linking `dequantize_row_iq2_xxs` from the pinned commit.
        // The construction recipe and toolchain-independent fingerprint are
        // documented in docs/FORMAT_SPECIFICATIONS.md.
        let output = Iq2XxsBlock::from_bytes(&IQ2_XXS_ORACLE_BLOCK)
            .unwrap()
            .dequantize();
        let mut fingerprint = 0xcbf29ce484222325_u64;
        for value in output {
            for byte in value.to_bits().to_le_bytes() {
                fingerprint ^= u64::from(byte);
                fingerprint = fingerprint.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(fingerprint, 0x505fd4252d6b93d2);
        for (index, bits) in [
            (0, 0x40400000),
            (1, 0x40400000),
            (7, 0x40400000),
            (8, 0xc0400000),
            (31, 0x40400000),
            (32, 0xc1d70000),
            (63, 0x40a00000),
            (64, 0x40e00000),
            (95, 0x40e00000),
            (127, 0xc1100000),
            (128, 0x41300000),
            (159, 0xc1300000),
            (191, 0x42228000),
            (223, 0x423b8000),
            (255, 0x42548000),
        ] {
            assert_eq!(output[index].to_bits(), bits, "output index {index}");
        }
    }

    #[test]
    fn copied_grid_matches_full_upstream_table_fingerprint() {
        let mut fingerprint = 0xcbf29ce484222325_u64;
        for entry in IQ2_XXS_GRID {
            for byte in entry.to_le_bytes() {
                fingerprint ^= u64::from(byte);
                fingerprint = fingerprint.wrapping_mul(0x100000001b3);
            }
        }
        // Computed over all 2048 bytes of iq2xxs_grid in the pinned C source.
        assert_eq!(fingerprint, 0xbb4ee025b5ac6e8e);

        let mut signs_fingerprint = 0xcbf29ce484222325_u64;
        for byte in IQ2_XS_SIGNS {
            signs_fingerprint ^= u64::from(byte);
            signs_fingerprint = signs_fingerprint.wrapping_mul(0x100000001b3);
        }
        assert_eq!(signs_fingerprint, 0xf19ba8f8c3292ba5);
    }

    #[test]
    fn iq3_matches_pinned_upstream_vector_bit_for_bit() {
        // Generated by linking the pinned commit's real dequantize_row_iq3_xxs.
        let block = Iq3XxsBlock::from_bytes(&IQ3_XXS_ORACLE_BLOCK).unwrap();
        assert_eq!(block.to_bytes(), IQ3_XXS_ORACLE_BLOCK);
        let output = block.dequantize();
        let mut fingerprint = 0xcbf29ce484222325_u64;
        for value in output {
            for byte in value.to_bits().to_le_bytes() {
                fingerprint ^= u64::from(byte);
                fingerprint = fingerprint.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(fingerprint, 0xc252cdfdc103847a);
        for (index, bits) in [
            (0, 0x41100000),
            (7, 0x40400000),
            (32, 0xc1700000),
            (64, 0x420c0000),
            (127, 0xc1d80000),
            (255, 0x433b0000),
        ] {
            assert_eq!(output[index].to_bits(), bits, "output index {index}");
        }
    }

    #[test]
    fn iq3_tensor_decodes_odd_complete_block_count_into_preallocated_output() {
        let mut encoded = vec![0; IQ3_XXS_BLOCK_BYTES * 3];
        for (block, bytes) in encoded.chunks_exact_mut(IQ3_XXS_BLOCK_BYTES).enumerate() {
            bytes[..2].copy_from_slice(&f16::from_f32((block + 1) as f32).to_bits().to_le_bytes());
            for (index, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = (block * 61 + index) as u8;
            }
        }
        let tensor = Iq3XxsTensor::from_bytes(encoded).unwrap();
        let mut output = vec![0.0; 3 * IQ3_XXS_QK];
        tensor.decode_into(&mut output).unwrap();
        assert_eq!(tensor.logical_elements(), output.len());
        assert!(Iq3XxsTensor::from_bytes(vec![0; IQ3_XXS_BLOCK_BYTES * 3 - 1]).is_err());
        assert!(
            tensor
                .decode_into(&mut output[..3 * IQ3_XXS_QK - 1])
                .is_err()
        );
    }

    #[test]
    fn iq3_copied_grid_matches_full_upstream_table_fingerprint() {
        let mut fingerprint = 0xcbf29ce484222325_u64;
        for entry in IQ3_XXS_GRID {
            for byte in entry.to_le_bytes() {
                fingerprint ^= u64::from(byte);
                fingerprint = fingerprint.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(fingerprint, 0xdfa5dc83d6a155d5);
    }
}
