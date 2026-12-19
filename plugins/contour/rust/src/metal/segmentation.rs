use super::{contrast::Histogram, otsu_mask, Shape};
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyModule},
};

#[pyfunction]
fn minimum_contrast<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    dark: bool,
    threshold: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if !image.getattr("shape")?.eq(mask.getattr("shape")?)? {
        return Err(PyValueError::new_err("Source and mask dimensions differ"));
    }
    let input = PyBuffer::<u8>::get(&np.call_method1("ascontiguousarray", (image,))?)?;
    let fg = PyBuffer::<u8>::get(&np.call_method1("ascontiguousarray", (mask,))?)?;
    let mut histogram = Histogram::new();
    let src = input
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid grayscale pixels"))?;
    let bits = fg
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid mask pixels"))?;
    for (v, m) in src.iter().zip(bits) {
        if m.get() == 0 {
            histogram.add(v.get());
        }
    }
    let Some(bg) = histogram.quantile(0.5) else {
        return np.call_method1("zeros_like", (mask,));
    };
    let smooth = cv.call_method1("GaussianBlur", (image, (9, 9), 0))?;
    let response = cv.call_method1(if dark { "min" } else { "max" }, (image, smooth))?;
    let threshold = threshold.clamp(1., 255.);
    let lut: [u8; 256] = std::array::from_fn(|i| {
        let difference = i as f32 - bg as f32;
        if (if dark { -difference } else { difference }) >= threshold {
            255
        } else {
            0
        }
    });
    let lookup = np.call_method1("frombuffer", (PyBytes::new(py, &lut), np.getattr("uint8")?))?;
    cv.call_method1("LUT", (response, lookup))
}

pub(crate) const PRESENCE_SIGMA: f64 = 12.;

#[pyfunction]
pub(crate) fn metal_presence(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    span: f64,
) -> PyResult<(bool, f64, f64, f64, f64)> {
    let bg = py
        .import("cv2")?
        .call_method1("GaussianBlur", (image, (0, 0), PRESENCE_SIGMA))?;
    presence_from_background(py, image, &bg, span)
}

pub(crate) fn presence_from_background(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    bg: &Bound<'_, PyAny>,
    span: f64,
) -> PyResult<(bool, f64, f64, f64, f64)> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let diff = cv.call_method1("absdiff", (image, bg))?;
    let limit = (0.18 * span).max(8.);
    let mask = np
        .call_method1("greater_equal", (diff, limit))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let coherent = super::morphology(&cv, &mask, 1, "MORPH_OPEN")?;
    let parts = cv.call_method1("connectedComponentsWithStats", (&coherent,))?;
    let stats = PyBuffer::<i32>::get(&parts.get_item(2)?)?;
    let areas = stats
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid component statistics"))?;
    let largest = areas
        .chunks_exact(5)
        .skip(1)
        .map(|row| row[4].get())
        .max()
        .unwrap_or(0);
    let size = image.getattr("size")?.extract::<f64>()?;
    let fraction = cv
        .call_method1("countNonZero", (coherent,))?
        .extract::<f64>()?
        / size;
    let peak = largest as f64 / size;
    Ok((span >= 96. || peak >= 0.002, span, fraction, peak, limit))
}

#[pyfunction]
fn segmentation_quality(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let fill = cv.call_method1("countNonZero", (mask,))?.extract::<f64>()?
        / mask.getattr("size")?.extract::<f64>()?;
    if fill <= 0.002 || fill >= 0.998 {
        return Ok(-1000.);
    }
    let parts = cv.call_method1("connectedComponentsWithStats", (mask,))?;
    let stats = PyBuffer::<i32>::get(&parts.get_item(2)?)?;
    let rows = stats
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid component statistics"))?;
    let (mut total, mut largest, mut tiny) = (0i64, 0i32, 0usize);
    for row in rows.chunks_exact(5).skip(1) {
        let area = row[4].get();
        total += i64::from(area);
        largest = largest.max(area);
        tiny += usize::from(area < 12);
    }
    let tiny_fraction = tiny as f64 / (rows.len() / 5).saturating_sub(1).max(1) as f64;
    let largest_share = largest as f64 / total.max(1) as f64;
    let kernel = np.call_method1("ones", ((3, 3), np.getattr("uint8")?))?;
    let boundary = cv.call_method1(
        "morphologyEx",
        (mask, cv.getattr("MORPH_GRADIENT")?, kernel),
    )?;
    let mut agreement = 0.;
    if cv.call_method1("countNonZero", (&boundary,))?.is_truthy()? {
        let gx = cv.call_method1("Sobel", (gray, cv.getattr("CV_32F")?, 1, 0))?;
        let gy = cv.call_method1("Sobel", (gray, cv.getattr("CV_32F")?, 0, 1))?;
        let gradient = cv.call_method1("magnitude", (gx, gy))?;
        let local = gradient.get_item(np.call_method1("greater", (boundary, 0))?)?;
        agreement = local.call_method0("mean")?.extract::<f64>()?
            / (gradient.call_method0("mean")?.extract::<f64>()? + 1e-6);
    }
    Ok(agreement + 0.35 * largest_share
        - 0.55 * tiny_fraction
        - ((fill - 0.35).abs() - 0.30).max(0.) * 4.)
}

#[pyfunction]
fn adaptive_window(shape: Shape, requested: i64) -> i64 {
    let shortest = shape.0.min(shape.1).max(3) as i64;
    let window = if requested <= 0 {
        ((shortest / 16) | 1).clamp(15, 63)
    } else {
        (requested | 1).max(3)
    };
    if window >= shortest {
        ((shortest - 1) | 1).max(3)
    } else {
        window
    }
}

#[pyfunction]
fn segment_intensity<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    strategy: &str,
    block: i64,
    c: f64,
    mean: bool,
) -> PyResult<(Bound<'py, PyAny>, bool, String)> {
    let cv = py.import("cv2")?;
    let variants = if strategy == "auto" {
        &["legacy_otsu", "local_adaptive"][..]
    } else {
        std::slice::from_ref(&strategy)
    };
    let mut best = None;
    let mut high = f64::NEG_INFINITY;
    for &name in variants {
        for dark in [false, true] {
            let mask = if name == "local_adaptive" {
                let window = adaptive_window(image.getattr("shape")?.extract()?, block);
                let method = cv.getattr(if mean {
                    "ADAPTIVE_THRESH_MEAN_C"
                } else {
                    "ADAPTIVE_THRESH_GAUSSIAN_C"
                })?;
                let mode = cv.getattr(if dark {
                    "THRESH_BINARY_INV"
                } else {
                    "THRESH_BINARY"
                })?;
                cv.call_method1("adaptiveThreshold", (image, 255, method, mode, window, c))?
            } else {
                otsu_mask(py, image, 0., dark)?
            };
            // With an explicitly selected strategy there is no ranking.
            if strategy != "auto" {
                return Ok((mask, dark, name.to_owned()));
            }
            let score = segmentation_quality(py, image, &mask)?;
            if score > high {
                high = score;
                best = Some((mask, dark, name.to_owned()));
            }
        }
    }
    best.ok_or_else(|| PyValueError::new_err("No segmentation candidates"))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(minimum_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(metal_presence, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_window, m)?)?;
    m.add_function(wrap_pyfunction!(segmentation_quality, m)?)?;
    m.add_function(wrap_pyfunction!(segment_intensity, m)?)
}
