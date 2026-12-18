use super::*;
use pyo3::buffer::PyBuffer;

fn coordinate(buffer: &PyBuffer<i64>, index: usize) -> PyResult<i64> {
    if buffer.dimensions() != 1 || index >= buffer.shape()[0] {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "coordinate index outside NumPy view",
        ));
    }
    // SAFETY: PyBuffer<i64> validates the element format and retains the exporter.
    // get_ptr follows the actual NumPy stride after the explicit bounds check.
    // The GIL remains held throughout this read; unaligned views are supported.
    Ok(unsafe { std::ptr::read_unaligned(buffer.get_ptr(&[index]).cast::<i64>()) })
}

#[pyfunction]
pub fn legacy_blob(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    span: i64,
    bright: bool,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let data = u8image(py, gray)?.call_method1("astype", (np.getattr("float32")?,))?;
    let mut result = np
        .getattr("zeros_like")?
        .call1((&data, np.getattr("float32")?))?;
    for sigma in [
        (span as f64 * 0.20).max(0.65),
        (span as f64 * 0.34).max(0.85),
        (span as f64 * 0.5).max(1.10),
    ] {
        let blurred = cv.getattr("GaussianBlur")?.call1((&data, (0, 0), sigma))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("ksize", 3)?;
        let laplacian = cv
            .getattr("Laplacian")?
            .call((blurred, cv.getattr("CV_32F")?), Some(&kwargs))?;
        let local = if bright {
            laplacian.call_method0("__neg__")?
        } else {
            laplacian
        };
        let local = np
            .getattr("maximum")?
            .call1((local.call_method1("__mul__", (sigma * sigma,))?, 0.))?;
        let values = local.get_item(local.call_method1("__gt__", (0.,))?)?;
        if size(&values)? == 0 {
            continue;
        }
        let scale = np
            .getattr("percentile")?
            .call1((values, 99.5))?
            .extract::<f64>()?
            .max(40.);
        result = np.getattr("maximum")?.call1((
            result,
            np.getattr("clip")?.call1((
                local.call_method1("__mul__", (255. / scale,))?,
                0.,
                255.,
            ))?,
        ))?;
    }
    Ok(result
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn legacy_ring_response(
    py: Python<'_>,
    gradient: &Bound<'_, PyAny>,
    radii: Vec<i64>,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(gradient)? == 0 || radii.is_empty() {
        return Ok(np
            .getattr("zeros_like")?
            .call1((gradient, np.getattr("uint8")?))?
            .unbind());
    }
    let cv = py.import("cv2")?;
    let search = u8image(py, gradient)?
        .call_method1("astype", (np.getattr("float32")?,))?
        .call_method1("__truediv__", (255.,))?;
    let mut response = np
        .getattr("zeros")?
        .call1((gradient.getattr("shape")?, np.getattr("float32")?))?;
    let (h, w) = hw(gradient)?;
    for radius in radii {
        let radius = radius.max(2);
        let side = radius * 2 + 5;
        if h < side || w < side {
            continue;
        }
        let center = side / 2;
        let template = np
            .getattr("zeros")?
            .call1(((side, side), np.getattr("float32")?))?;
        let thickness = (radius as f64 * 0.22).round_ties_even().max(1.) as i64;
        cv.getattr("circle")?.call1((
            &template,
            (center, center),
            radius,
            1.,
            thickness,
            cv.getattr("LINE_AA")?,
        ))?;
        if template.call_method0("sum")?.extract::<f64>()? <= 0. {
            continue;
        }
        let scores = cv.getattr("matchTemplate")?.call1((
            &search,
            template,
            cv.getattr("TM_CCORR_NORMED")?,
        ))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("copy", false)?;
        let scores = np.getattr("nan_to_num")?.call((scores,), Some(&kwargs))?;
        if size(&scores)? == 0 {
            continue;
        }
        let placed = np
            .getattr("zeros_like")?
            .call1((&response, np.getattr("float32")?))?;
        let (ph, pw) = hw(&scores)?;
        placed.set_item(
            (
                PySlice::new(py, center as isize, (center + ph) as isize, 1),
                PySlice::new(py, center as isize, (center + pw) as isize, 1),
            ),
            scores,
        )?;
        response = np.getattr("maximum")?.call1((response, placed))?;
    }
    Ok(np
        .getattr("clip")?
        .call1((response.call_method1("__mul__", (255.,))?, 0., 255.))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn legacy_peaks(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    distance: i64,
) -> PyResult<Vec<(i64, i64)>> {
    if size(response)? == 0 {
        return Ok(vec![]);
    }
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let data = u8image(py, response)?;
    let values = data.get_item(data.call_method1("__gt__", (0,))?)?;
    if size(&values)? == 0 {
        return Ok(vec![]);
    }
    let percentile = np.getattr("percentile")?.call1((values, 90))?;
    let cutoff = 30.max(
        percentile
            .call_method1("__mul__", (0.65,))?
            .extract::<f64>()? as i64,
    );
    let kernel = (distance * 2 + 1).max(3);
    let dilated = cv.getattr("dilate")?.call1((
        &data,
        np.getattr("ones")?
            .call1(((kernel, kernel), np.getattr("uint8")?))?,
    ))?;
    let maxima = data
        .call_method1("__ge__", (dilated,))?
        .call_method1("__and__", (data.call_method1("__ge__", (cutoff,))?,))?;
    let coords = np.getattr("where")?.call1((maxima,))?;
    let ys = coords.get_item(0)?;
    let xs = coords.get_item(1)?;
    if xs.len()? == 0 {
        return Ok(vec![]);
    }
    let order = np
        .getattr("argsort")?
        .call1((data.get_item((&ys, &xs))?,))?;
    let order = PyBuffer::<i64>::get(&order)?;
    let ys = PyBuffer::<i64>::get(&ys)?;
    let xs = PyBuffer::<i64>::get(&xs)?;
    let (h, w) = hw(&data)?;
    let mut used = vec![false; (h * w) as usize];
    let mut selected = Vec::new();
    let radius = distance.max(1);
    for i in order.as_slice(py).unwrap().iter().rev() {
        let index = i.get() as usize;
        let y = coordinate(&ys, index)?;
        let x = coordinate(&xs, index)?;
        if used[(y * w + x) as usize] {
            continue;
        }
        selected.push((y, x));
        if selected.len() >= 2000 {
            break;
        }
        for row in (y - radius).max(0)..h.min(y + radius + 1) {
            for col in (x - radius).max(0)..w.min(x + radius + 1) {
                used[(row * w + col) as usize] = true;
            }
        }
    }
    Ok(selected)
}
fn empty(py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("contour.application.use_cases.processing._core")?
        .getattr("_EMPTY_ISOLATION")?
        .unbind())
}
#[pyfunction]
pub fn legacy_context(
    py: Python<'_>,
    intensity_mask: &Bound<'_, PyAny>,
    gray: &Bound<'_, PyAny>,
    bright: bool,
) -> PyResult<Py<PyAny>> {
    if size(intensity_mask)? == 0 {
        return empty(py);
    }
    let cv = py.import("cv2")?;
    let mut area = cv
        .getattr("countNonZero")?
        .call1((intensity_mask,))?
        .extract::<f64>()?;
    let total = size(intensity_mask)? as f64;
    if area <= 0. {
        return empty(py);
    }
    let mask = if area / total > 0.55 {
        let source = u8image(py, gray)?;
        let mode = cv.getattr("THRESH_BINARY")?.extract::<i64>()?
            + cv.getattr("THRESH_OTSU")?.extract::<i64>()?;
        let found = match cv.getattr("threshold")?.call1((source, 0, 255, mode)) {
            Ok(v) => v,
            Err(e) => {
                if py
                    .import("builtins")?
                    .getattr("isinstance")?
                    .call1((e.value(py), cv.getattr("error")?))?
                    .is_truthy()?
                {
                    py.import("logging")?
                        .call_method1(
                            "getLogger",
                            ("contour.application.use_cases.processing._core",),
                        )?
                        .call_method1(
                            "debug",
                            ("Isolation threshold unavailable: %s", e.to_string()),
                        )?;
                    return empty(py);
                }
                return Err(e);
            }
        };
        let otsu = found.get_item(1)?;
        let mask = if bright {
            otsu
        } else {
            cv.getattr("bitwise_not")?.call1((otsu,))?
        };
        let mask = cv.getattr("bitwise_and")?.call1((mask, intensity_mask))?;
        area = cv
            .getattr("countNonZero")?
            .call1((&mask,))?
            .extract::<f64>()?;
        if area <= 0. || area / total > 0.55 {
            return empty(py);
        }
        mask
    } else {
        intensity_mask.clone()
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 8)?;
    let found = cv
        .getattr("connectedComponentsWithStats")?
        .call((mask,), Some(&kwargs))?;
    if found.get_item(0)?.extract::<i64>()? <= 1 {
        return empty(py);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("active", true)?;
    kwargs.set_item("labels", found.get_item(1)?)?;
    kwargs.set_item("stats", found.get_item(2)?)?;
    Ok(py
        .import("contour.application.use_cases.processing._core_parts.extract_response_peaks")?
        .getattr("_IsolationContext")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn legacy_extent(
    py: Python<'_>,
    isolation: &Bound<'_, PyAny>,
    cx: i64,
    cy: i64,
) -> PyResult<Option<(i64, i64, i64)>> {
    if !isolation.getattr("active")?.is_truthy()? {
        return Ok(None);
    }
    let labels = isolation.getattr("labels")?;
    let (h, w) = hw(&labels)?;
    if cx < 0 || cy < 0 || cx >= w || cy >= h {
        return Ok(None);
    }
    let label = labels.get_item((cy, cx))?.extract::<i64>()?;
    if label == 0 {
        return Ok(None);
    }
    let stats = isolation.getattr("stats")?;
    if label >= stats.getattr("shape")?.get_item(0)?.extract::<i64>()? {
        return Ok(None);
    }
    let cv = py.import("cv2")?;
    Ok(Some((
        stats
            .get_item((label, cv.getattr("CC_STAT_AREA")?))?
            .extract()?,
        stats
            .get_item((label, cv.getattr("CC_STAT_WIDTH")?))?
            .extract()?,
        stats
            .get_item((label, cv.getattr("CC_STAT_HEIGHT")?))?
            .extract()?,
    )))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(legacy_blob, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_ring_response, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_context, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_extent, m)?)?;
    Ok(())
}
