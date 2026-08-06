use std::path::Path;

use plotters::prelude::*;

use crate::error::{Error, Result};

/// Render a font-independent derived trend chart. The small built-in bitmap
/// alphabet makes axis semantics survive minimal/headless hosts without fontconfig.
pub(crate) fn write_sample_plot(
    path: &Path,
    title: &str,
    unit: &str,
    wall: &[f64],
    device: &[f64],
) -> Result<()> {
    if wall.is_empty()
        || wall
            .iter()
            .chain(device)
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(Error::Plot(
            "plot requires finite non-negative wall samples".into(),
        ));
    }
    if !device.is_empty() && device.len() != wall.len() {
        return Err(Error::Plot("device and wall sample counts differ".into()));
    }
    let root = BitMapBackend::new(path, (1200, 675)).into_drawing_area();
    root.fill(&WHITE).map_err(plot_error)?;
    let bounds = (90, 90, 1160, 610);
    root.draw(&Rectangle::new(
        [(bounds.0, bounds.1), (bounds.2, bounds.3)],
        BLACK,
    ))
    .map_err(plot_error)?;
    let maximum = wall
        .iter()
        .chain(device)
        .copied()
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    draw_series(&root, bounds, wall, maximum, BLUE)?;
    if !device.is_empty() {
        draw_series(&root, bounds, device, maximum, RED)?;
    }
    draw_text(&root, 90, 24, &title.to_ascii_uppercase(), BLACK, 2)?;
    draw_text(
        &root,
        90,
        58,
        &format!("Y={unit}; X=RECORDED RUN").to_ascii_uppercase(),
        BLACK,
        2,
    )?;
    draw_text(&root, 820, 24, "WALL", BLUE, 2)?;
    if !device.is_empty() {
        draw_text(&root, 930, 24, "DEVICE", RED, 2)?;
    }
    draw_text(
        &root,
        8,
        90,
        &format!("MAX {:.3} {unit}", maximum).to_ascii_uppercase(),
        BLACK,
        1,
    )?;
    draw_text(&root, 90, 630, &format!("RUNS 1..{}", wall.len()), BLACK, 2)?;
    root.present().map_err(plot_error)
}

fn draw_series<DB: DrawingBackend>(
    root: &DrawingArea<DB, plotters::coord::Shift>,
    bounds: (i32, i32, i32, i32),
    values: &[f64],
    maximum: f64,
    color: RGBColor,
) -> Result<()> {
    let last = values.len().saturating_sub(1).max(1) as f64;
    let points = values.iter().enumerate().map(|(index, value)| {
        let x = bounds.0 + ((bounds.2 - bounds.0) as f64 * index as f64 / last) as i32;
        let y = bounds.3 - ((bounds.3 - bounds.1) as f64 * (*value / (maximum * 1.05))) as i32;
        (x, y)
    });
    root.draw(&PathElement::new(
        points.collect::<Vec<_>>(),
        color.stroke_width(3),
    ))
    .map_err(plot_error)
}

fn draw_text<DB: DrawingBackend>(
    root: &DrawingArea<DB, plotters::coord::Shift>,
    x: i32,
    y: i32,
    text: &str,
    color: RGBColor,
    scale: i32,
) -> Result<()> {
    let mut cursor = x;
    for ch in text.chars() {
        let rows = glyph(ch);
        for (row, bits) in rows.iter().enumerate() {
            for column in 0..5 {
                if bits & (1 << (4 - column)) != 0 {
                    let px = cursor + column * scale;
                    let py = y + row as i32 * scale;
                    root.draw(&Rectangle::new(
                        [(px, py), (px + scale - 1, py + scale - 1)],
                        color.filled(),
                    ))
                    .map_err(plot_error)?;
                }
            }
        }
        cursor += 6 * scale;
    }
    Ok(())
}

fn glyph(ch: char) -> [u8; 7] {
    match ch {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [30, 1, 1, 14, 1, 1, 30],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 16, 30, 1, 1, 30],
        '6' => [14, 16, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 1, 14],
        '.' => [0, 0, 0, 0, 0, 6, 6],
        ':' => [0, 6, 6, 0, 6, 6, 0],
        ';' => [0, 6, 6, 0, 6, 4, 8],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '/' => [1, 2, 2, 4, 8, 8, 16],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        ' ' => [0; 7],
        _ => [31, 17, 2, 4, 0, 4, 0],
    }
}

fn plot_error<E: std::fmt::Display>(error: E) -> Error {
    Error::Plot(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_without_system_fonts() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trend.png");
        write_sample_plot(&path, "GEMM rate", "GFLOP/s", &[2.0, 3.0], &[1.5, 2.5]).unwrap();
        assert!(std::fs::metadata(path).unwrap().len() > 100);
    }
}
