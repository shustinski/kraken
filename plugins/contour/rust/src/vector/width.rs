use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub fn vector_width(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    contour: &Bound<'_, PyAny>,
    percentile: f64,
) -> PyResult<(f64, &'static str)> {
    if contour.is_none() || contour.len()? < 3 {
        return Ok((0., "invalid"));
    }
    let shape = mask.getattr("shape")?;
    let height = shape.get_item(0)?.extract::<i64>()?;
    let width = shape.get_item(1)?.extract::<i64>()?;
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (x, y, w, h) = cv
        .getattr("boundingRect")?
        .call1((contour,))?
        .extract::<(i64, i64, i64, i64)>()?;
    let pad = 4.max((0.08 * w.max(h).max(1) as f64).round_ties_even() as i64);
    let x0 = 0.max(x - pad);
    let y0 = 0.max(y - pad);
    let rw = width.min(x + w + pad) - x0;
    let rh = height.min(y + h + pad) - y0;
    if rw < 2 || rh < 2 {
        return Ok((0., "invalid"));
    }
    let offset = np
        .getattr("array")?
        .call1((vec![vec![(x0, y0)]], np.getattr("int32")?))?;
    let local = contour
        .call_method1("astype", (np.getattr("int32")?,))?
        .call_method1("__sub__", (offset,))?;
    let component = np
        .getattr("zeros")?
        .call1(((rh, rw), np.getattr("uint8")?))?;
    cv.getattr("drawContours")?
        .call1((&component, vec![local], 0, 255, -1))?;
    if cv
        .getattr("countNonZero")?
        .call1((&component,))?
        .extract::<i64>()?
        < 1
    {
        return Ok((0., "minAreaRect_fallback"));
    }
    let dist = cv
        .getattr("distanceTransform")?
        .call1((&component, cv.getattr("DIST_L2")?, 5))?;
    let foreground = PyBuffer::<u8>::get(&component)?;
    let distances = PyBuffer::<f32>::get(&dist)?;
    let foreground = foreground
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous component"))?;
    let distances = distances
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous distances"))?;
    let mut dmax = 0_f64;
    for (fg, d) in foreground.iter().zip(distances) {
        let value = d.get();
        if fg.get() > 0 && value.is_finite() {
            dmax = dmax.max(value as f64);
        }
    }
    if dmax <= 1e-6 || !dmax.is_finite() {
        let rect = cv.getattr("minAreaRect")?.call1((contour,))?;
        let (rw, rh) = rect.get_item(1)?.extract::<(f64, f64)>()?;
        return Ok((
            if rw > 0. && rh > 0. { rw.min(rh) } else { 0. },
            "minAreaRect_fallback",
        ));
    }
    let full_width = 2. * dmax;
    if dmax <= 0.6 {
        return Ok((full_width, "dt_dmax"));
    }
    let ones = np.getattr("ones")?.call1(((3, 3), np.getattr("uint8")?))?;
    let maximum = cv.getattr("dilate")?.call1((&dist, ones))?;
    let maximum = PyBuffer::<f32>::get(&maximum)?;
    let maximum = maximum
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous local maxima"))?;
    let values: Vec<f64> = foreground
        .iter()
        .zip(distances)
        .zip(maximum)
        .filter_map(|((fg, d), m)| {
            let d = d.get();
            if fg.get() > 0 && d >= m.get() - 1e-3_f32 && d > 0.5 && d.is_finite() {
                Some(d as f64 * 2.)
            } else {
                None
            }
        })
        .collect();
    if values.is_empty() {
        return Ok((full_width, "dt_dmax"));
    }
    // Transfer contiguous samples without allocating one Python float per medial pixel.
    let samples = np
        .getattr("empty")?
        .call1((values.len(), np.getattr("float64")?))?;
    {
        let buffer = PyBuffer::<f64>::get(&samples)?;
        let destination = buffer
            .as_mut_slice(py)
            .ok_or_else(|| PyValueError::new_err("Expected writable contiguous samples"))?;
        for (cell, value) in destination.iter().zip(values) {
            cell.set(value);
        }
    }
    let estimate = np
        .getattr("percentile")?
        .call1((samples, percentile))?
        .extract::<f64>()?;
    Ok((estimate.min(full_width), "dt_medial_percentile"))
}
