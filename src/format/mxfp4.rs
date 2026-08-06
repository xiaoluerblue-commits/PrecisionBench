//! CPU correctness reference for OCP MXFP4 (E2M1 elements, E8M0 scales).

use serde::Serialize;

use super::QuantizationError;

pub const BLOCK_SIZE: usize = 32;
const E8M0_BIAS: i32 = 127;
const E8M0_MAX_FINITE: u8 = 254;
const E2M1_MAX: f32 = 6.0;
const POSITIVE_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum E2M1Rounding {
    NearestTiesToEven,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScaleSelection {
    /// Smallest finite E8M0 power of two for which max(abs(x))/scale <= 6.
    CoverBlockMaximum,
}

/// Fully reportable storage and conversion contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MxFp4Config {
    pub format_name: &'static str,
    pub specification: &'static str,
    pub element_encoding: &'static str,
    pub scale_encoding: &'static str,
    pub block_size: usize,
    pub element_rounding: E2M1Rounding,
    pub scale_selection: ScaleSelection,
    pub overflow_policy: &'static str,
    pub non_finite_policy: &'static str,
    pub zero_block_scale: u8,
}

impl Default for MxFp4Config {
    fn default() -> Self {
        Self {
            format_name: "MXFP4",
            specification: "OCP Microscaling Formats (MX) v1.0",
            element_encoding: "E2M1, sign:1 exponent:2 mantissa:1 bias:1",
            scale_encoding: "E8M0, exponent-only power-of-two bias:127; 0xff is NaN",
            block_size: BLOCK_SIZE,
            element_rounding: E2M1Rounding::NearestTiesToEven,
            scale_selection: ScaleSelection::CoverBlockMaximum,
            overflow_policy: "saturate to maximum finite magnitude",
            non_finite_policy: "reject input",
            zero_block_scale: 127,
        }
    }
}

/// Packed MXFP4 storage. Two E2M1 elements share a byte, low nibble first.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MxFp4Tensor {
    config: MxFp4Config,
    logical_len: usize,
    packed_elements: Vec<u8>,
    e8m0_scales: Vec<u8>,
}

impl MxFp4Tensor {
    pub fn quantize(input: &[f32]) -> Result<Self, QuantizationError> {
        if let Some((index, _)) = input
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(QuantizationError::NonFiniteInput {
                name: "MXFP4 input",
                index,
            });
        }

        let config = MxFp4Config::default();
        let mut codes = Vec::with_capacity(input.len());
        let mut e8m0_scales = Vec::with_capacity(input.len().div_ceil(BLOCK_SIZE));
        for block in input.chunks(BLOCK_SIZE) {
            let maximum = block.iter().copied().map(f32::abs).fold(0.0, f32::max);
            let scale_code = select_scale(maximum);
            let scale = decode_e8m0(scale_code);
            e8m0_scales.push(scale_code);
            codes.extend(block.iter().map(|&value| encode_e2m1(value / scale)));
        }

        Ok(Self {
            config,
            logical_len: input.len(),
            packed_elements: pack_nibbles(&codes),
            e8m0_scales,
        })
    }

    pub fn config(&self) -> MxFp4Config {
        self.config
    }

    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    pub fn packed_elements(&self) -> &[u8] {
        &self.packed_elements
    }

    pub fn e8m0_scales(&self) -> &[u8] {
        &self.e8m0_scales
    }

    pub fn element_codes(&self) -> Vec<u8> {
        unpack_nibbles(&self.packed_elements, self.logical_len)
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut output = vec![0.0; self.logical_len];
        self.decode_into(&mut output)
            .expect("allocated exact output");
        output
    }

    /// Decode into caller-owned storage so benchmark timing excludes allocation.
    pub fn decode_into(&self, output: &mut [f32]) -> Result<(), QuantizationError> {
        if output.len() != self.logical_len {
            return Err(QuantizationError::Length {
                name: "decoded output",
                actual: output.len(),
                expected: self.logical_len,
            });
        }
        for (index, value) in output.iter_mut().enumerate() {
            let byte = self.packed_elements[index / 2];
            let code = if index.is_multiple_of(2) {
                byte & 0x0f
            } else {
                byte >> 4
            };
            *value = decode_e2m1(code) * decode_e8m0(self.e8m0_scales[index / BLOCK_SIZE]);
        }
        Ok(())
    }
}

fn select_scale(maximum: f32) -> u8 {
    if maximum == 0.0 {
        return E8M0_BIAS as u8;
    }
    let exponent = (maximum / E2M1_MAX).log2().ceil() as i32;
    (exponent + E8M0_BIAS).clamp(0, i32::from(E8M0_MAX_FINITE)) as u8
}

fn decode_e8m0(code: u8) -> f32 {
    debug_assert_ne!(code, 0xff);
    2.0_f32.powi(i32::from(code) - E8M0_BIAS)
}

fn encode_e2m1(value: f32) -> u8 {
    let magnitude = value.abs().min(E2M1_MAX);
    let mut best = 0_u8;
    let mut best_distance = f32::INFINITY;
    for (code, &candidate) in POSITIVE_VALUES.iter().enumerate() {
        let distance = (magnitude - candidate).abs();
        let code = code as u8;
        if distance < best_distance || (distance == best_distance && code & 1 == 0) {
            best = code;
            best_distance = distance;
        }
    }
    // Canonicalize negative zero to positive zero.
    if value.is_sign_negative() && best != 0 {
        best | 0x08
    } else {
        best
    }
}

fn decode_e2m1(code: u8) -> f32 {
    let magnitude = POSITIVE_VALUES[usize::from(code & 0x07)];
    if code & 0x08 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn pack_nibbles(codes: &[u8]) -> Vec<u8> {
    codes
        .chunks(2)
        .map(|pair| pair[0] | (pair.get(1).copied().unwrap_or(0) << 4))
        .collect()
}

fn unpack_nibbles(packed: &[u8], logical_len: usize) -> Vec<u8> {
    (0..logical_len)
        .map(|index| {
            let byte = packed[index / 2];
            if index % 2 == 0 {
                byte & 0x0f
            } else {
                byte >> 4
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_known_encoding_vector() {
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let tensor = MxFp4Tensor::quantize(&values).unwrap();
        assert_eq!(tensor.e8m0_scales(), &[127]);
        assert_eq!(tensor.element_codes(), (0..8).collect::<Vec<_>>());
        assert_eq!(tensor.packed_elements(), &[0x10, 0x32, 0x54, 0x76]);
        assert_eq!(tensor.decode(), values);
    }

    #[test]
    fn every_e2m1_code_round_trips_except_negative_zero() {
        for code in 0_u8..16 {
            let decoded = decode_e2m1(code);
            let encoded = encode_e2m1(decoded);
            let expected = if code == 8 { 0 } else { code };
            assert_eq!(encoded, expected, "code {code:#x}");
        }
    }

    #[test]
    fn sign_codes_and_negative_zero_are_canonical() {
        let tensor = MxFp4Tensor::quantize(&[-0.0, -0.5, -1.0, -6.0]).unwrap();
        assert_eq!(tensor.element_codes(), vec![0x0, 0x9, 0xa, 0xf]);
        assert_eq!(tensor.decode(), vec![0.0, -0.5, -1.0, -6.0]);
    }

    #[test]
    fn ties_choose_even_mantissa_code() {
        assert_eq!(encode_e2m1(0.25), 0); // halfway 0 and 0.5
        assert_eq!(encode_e2m1(1.25), 2); // halfway 1 and 1.5
        assert_eq!(encode_e2m1(3.5), 6); // halfway 3 and 4
        assert_eq!(encode_e2m1(-3.5), 0xe);
    }

    #[test]
    fn partial_blocks_have_independent_scales_and_odd_packing() {
        let mut values = vec![1.0; 33];
        values[32] = 12.0;
        let tensor = MxFp4Tensor::quantize(&values).unwrap();
        assert_eq!(tensor.packed_elements().len(), 17);
        assert_eq!(tensor.e8m0_scales(), &[125, 128]);
        assert_eq!(tensor.decode()[32], 12.0);
        assert_eq!(tensor.element_codes().len(), 33);
    }

    #[test]
    fn zero_empty_and_non_finite_inputs_have_explicit_behavior() {
        let zero = MxFp4Tensor::quantize(&[0.0; BLOCK_SIZE]).unwrap();
        assert_eq!(zero.e8m0_scales(), &[127]);
        assert_eq!(zero.decode(), vec![0.0; BLOCK_SIZE]);

        let empty = MxFp4Tensor::quantize(&[]).unwrap();
        assert!(empty.e8m0_scales().is_empty());
        assert!(empty.decode().is_empty());

        assert!(matches!(
            MxFp4Tensor::quantize(&[f32::NAN]),
            Err(QuantizationError::NonFiniteInput { index: 0, .. })
        ));
        assert!(matches!(
            MxFp4Tensor::quantize(&[f32::INFINITY]),
            Err(QuantizationError::NonFiniteInput { index: 0, .. })
        ));

        for value in [f32::MIN_POSITIVE, f32::from_bits(1), f32::MAX, -f32::MAX] {
            let tensor = MxFp4Tensor::quantize(&[value]).unwrap();
            assert_ne!(tensor.e8m0_scales()[0], 0xff);
            assert!(!tensor.decode()[0].is_nan());
        }
    }

    #[test]
    fn metadata_serializes_conversion_contract() {
        let value = serde_json::to_value(MxFp4Config::default()).unwrap();
        assert_eq!(value["format_name"], "MXFP4");
        assert_eq!(value["block_size"], 32);
        assert_eq!(value["element_rounding"], "nearest-ties-to-even");
        assert_eq!(value["scale_selection"], "cover-block-maximum");
    }
}
