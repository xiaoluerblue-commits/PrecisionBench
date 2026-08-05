use crate::error::{Error, Result};

#[derive(Clone, Debug, serde::Serialize)]
pub struct Statistics {
    pub count: usize,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
    pub trimmed_mean_ms: f64,
    pub median_ms: f64,
    pub stddev_ms: f64,
    pub coefficient_of_variation: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

impl Statistics {
    pub fn from_milliseconds(samples: &[f64]) -> Result<Self> {
        if samples.is_empty()
            || samples
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(Error::EmptySamples);
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let count = sorted.len();
        let mean = sorted.iter().sum::<f64>() / count as f64;
        let variance = if count > 1 {
            sorted
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (count - 1) as f64
        } else {
            0.0
        };
        let trim = ((count as f64) * 0.05).floor() as usize;
        let trimmed = &sorted[trim..count - trim];
        let trimmed_mean = trimmed.iter().sum::<f64>() / trimmed.len() as f64;
        Ok(Self {
            count,
            min_ms: sorted[0],
            max_ms: sorted[count - 1],
            mean_ms: mean,
            trimmed_mean_ms: trimmed_mean,
            median_ms: percentile(&sorted, 0.5),
            stddev_ms: variance.sqrt(),
            coefficient_of_variation: if mean == 0.0 {
                0.0
            } else {
                variance.sqrt() / mean
            },
            p90_ms: percentile(&sorted, 0.90),
            p95_ms: percentile(&sorted, 0.95),
            p99_ms: percentile(&sorted, 0.99),
        })
    }
}

fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    let rank = quantile * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let fraction = rank - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

#[cfg(test)]
mod tests {
    use super::Statistics;

    #[test]
    fn computes_sample_statistics_and_interpolated_percentiles() {
        let stats = Statistics::from_milliseconds(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(stats.count, 4);
        assert_eq!(stats.mean_ms, 2.5);
        assert_eq!(stats.median_ms, 2.5);
        assert!((stats.p95_ms - 3.85).abs() < 1e-12);
        assert!((stats.stddev_ms - 1.290_994_448_735_805_6).abs() < 1e-12);
    }

    #[test]
    fn trims_five_percent_from_each_tail() {
        let mut samples = vec![10.0; 20];
        samples[0] = 0.0;
        samples[19] = 100.0;
        let stats = Statistics::from_milliseconds(&samples).unwrap();
        assert_eq!(stats.trimmed_mean_ms, 10.0);
    }
}
