use super::*;
use pyo3::types::PyDict;

#[pyfunction]
pub fn bright_preprocess(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    cfg: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let tile = cfg
        .getattr("clahe_tile_grid_size")?
        .extract::<i64>()?
        .max(1);
    let kwargs = PyDict::new(py);
    kwargs.set_item("clipLimit", number(cfg, "clahe_clip_limit")?)?;
    kwargs.set_item("tileGridSize", (tile, tile))?;
    let mut processed = cv
        .getattr("createCLAHE")?
        .call((), Some(&kwargs))?
        .call_method1("apply", (gray,))?;
    let kernel = cfg.getattr("median_blur_kernel")?.extract::<i64>()?;
    if kernel > 1 {
        processed = cv.getattr("medianBlur")?.call1((processed, kernel))?;
    }
    Ok(processed.unbind())
}
#[pyfunction]
pub fn bright_tophat(py: Python<'_>, gray: &Bound<'_, PyAny>, size: i64) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_ELLIPSE")?, (size, size)))?;
    Ok(cv
        .getattr("morphologyEx")?
        .call1((gray, cv.getattr("MORPH_TOPHAT")?, kernel))?
        .unbind())
}
#[pyfunction]
pub fn bright_dog(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    small: f64,
    large: f64,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let data = gray.call_method1("astype", (np.getattr("float32")?,))?;
    let a = cv.getattr("GaussianBlur")?.call1((&data, (0, 0), small))?;
    let b = cv.getattr("GaussianBlur")?.call1((data, (0, 0), large))?;
    Ok(np
        .getattr("maximum")?
        .call1((a.call_method1("__sub__", (b,))?, 0.))?
        .unbind())
}
#[pyfunction]
pub fn bright_kernel(py: Python<'_>, diameter: f64) -> PyResult<Py<PyAny>> {
    let d = diameter.max(3.);
    let radius = d * 0.5;
    let ring_width = (radius * 0.7).max(1.5);
    let mut size = (d + 2. * ring_width).ceil() as usize + 1;
    if size.is_multiple_of(2) {
        size += 1;
    }
    let center = size / 2;
    let mut core = Vec::with_capacity(size * size);
    let mut ring = Vec::with_capacity(size * size);
    let mut core_count = 0;
    let mut ring_count = 0;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center as f32;
            let dy = y as f32 - center as f32;
            let distance = (dx * dx + dy * dy).sqrt();
            let c = distance <= radius as f32;
            let r = distance > radius as f32 && distance <= (radius + ring_width) as f32;
            core.push(c);
            ring.push(r);
            if c {
                core_count += 1;
            }
            if r {
                ring_count += 1;
            }
        }
    }
    let values = if core_count == 0 || ring_count == 0 {
        vec![0_f32; size * size]
    } else {
        core.into_iter()
            .zip(ring)
            .map(|(c, r)| {
                (if c { 1_f32 / core_count as f32 } else { 0. })
                    - (if r { 1_f32 / ring_count as f32 } else { 0. })
            })
            .collect::<Vec<_>>()
    };
    Ok(array(py, &values, vec![size, size], "float32")?.unbind())
}
#[pyfunction]
pub fn bright_matched(
    py: Python<'_>,
    processed: &Bound<'_, PyAny>,
    diameter: f64,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(processed)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((processed, np.getattr("float32")?))?
            .unbind());
    }
    let kernel = bright_kernel(py, diameter)?.into_bound(py);
    if size(&kernel)? == 0 {
        let shape = hw(processed)?;
        return Ok(np
            .getattr("zeros")?
            .call1((shape, np.getattr("float32")?))?
            .unbind());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let data = processed.call_method("astype", (np.getattr("float32")?,), Some(&kwargs))?;
    let cv = py.import("cv2")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("borderType", cv.getattr("BORDER_REPLICATE")?)?;
    let response = cv
        .getattr("filter2D")?
        .call((data, cv.getattr("CV_32F")?, kernel), Some(&kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("out", &response)?;
    np.getattr("maximum")?
        .call((&response, 0.), Some(&kwargs))?;
    Ok(response.unbind())
}
#[pyfunction]
pub fn bright_percentile(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    percentile: f64,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(response)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((response, np.getattr("uint8")?))?
            .unbind());
    }
    let threshold = np
        .getattr("percentile")?
        .call1((response, percentile))?
        .extract::<f64>()?;
    let mask = response
        .call_method1("__ge__", (threshold,))?
        .call_method1("__and__", (response.call_method1("__gt__", (0,))?,))?;
    Ok(np
        .getattr("where")?
        .call1((mask, 255, 0))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn bright_tiled(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    percentile: f64,
    tile: i64,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(response)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((response, np.getattr("uint8")?))?
            .unbind());
    }
    let tile = tile.max(32);
    let (h, w) = hw(response)?;
    let mask = np.getattr("zeros")?.call1(((h, w), np.getattr("uint8")?))?;
    for y in (0..h).step_by(tile as usize) {
        for x in (0..w).step_by(tile as usize) {
            let y1 = h.min(y + tile);
            let x1 = w.min(x + tile);
            let data = roi(py, response, x, y, x1, y1)?;
            if size(&data)? == 0 {
                continue;
            }
            mask.set_item(
                (
                    PySlice::new(py, y as isize, y1 as isize, 1),
                    PySlice::new(py, x as isize, x1 as isize, 1),
                ),
                bright_percentile(py, &data, percentile)?.into_bound(py),
            )?;
        }
    }
    Ok(mask.unbind())
}
#[pyfunction]
pub fn bright_peak_mask(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    tile: i64,
    percentile: f64,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(gray)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((gray, np.getattr("uint8")?))?
            .unbind());
    }
    let floor = bright_tiled(py, gray, (percentile + 0.5).min(99.5), tile)?.into_bound(py);
    let work = gray.call_method1("astype", (np.getattr("float32")?,))?;
    work.set_item(floor.call_method1("__eq__", (0,))?, 0.)?;
    let cv = py.import("cv2")?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_RECT")?, (3, 3)))?;
    let dil = cv.getattr("dilate")?.call1((&work, kernel))?;
    Ok(work
        .call_method1("__ge__", (dil,))?
        .call_method1("__and__", (work.call_method1("__gt__", (0,))?,))?
        .call_method1("__and__", (floor.call_method1("__gt__", (0,))?,))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))?
        .unbind())
}
#[pyfunction]
pub fn bright_odd(value: i64) -> i64 {
    let size = value.max(3);
    if size % 2 == 0 {
        size + 1
    } else {
        size
    }
}
#[pyfunction]
pub fn bright_isolation(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    radius: i64,
) -> PyResult<Py<PyAny>> {
    if size(image)? == 0 {
        return Ok(py.None());
    }
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let mode = cv.getattr("THRESH_BINARY")?.extract::<i64>()?
        + cv.getattr("THRESH_OTSU")?.extract::<i64>()?;
    let otsu = cv
        .getattr("threshold")?
        .call1((gray(py, image)?, 0, 255, mode))?
        .get_item(1)?;
    let area = cv
        .getattr("countNonZero")?
        .call1((&otsu,))?
        .extract::<f64>()?;
    if area <= 0. {
        return Ok(py.None());
    }
    let mut mask = if area / size(&otsu)? as f64 > 0.55 {
        otsu.clone()
    } else {
        let threshold = np
            .getattr("percentile")?
            .call1((image, 92.))?
            .extract::<f64>()?;
        let candidate = np
            .getattr("where")?
            .call1((
                image
                    .call_method1("__ge__", (threshold,))?
                    .call_method1("__and__", (image.call_method1("__gt__", (0,))?,))?,
                255,
                0,
            ))?
            .call_method1("astype", (np.getattr("uint8")?,))?;
        if cv
            .getattr("countNonZero")?
            .call1((&candidate,))?
            .extract::<f64>()?
            / size(&candidate)? as f64
            > 0.40
        {
            otsu
        } else {
            candidate
        }
    };
    let k = bright_odd(3.max((radius as f64 * 0.45).round_ties_even() as i64));
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_ELLIPSE")?, (k, k)))?;
    mask = cv
        .getattr("morphologyEx")?
        .call1((mask, cv.getattr("MORPH_OPEN")?, kernel))?;
    if cv
        .getattr("countNonZero")?
        .call1((&mask,))?
        .extract::<i64>()?
        <= 0
    {
        return Ok(py.None());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 8)?;
    let components = cv
        .getattr("connectedComponentsWithStats")?
        .call((mask,), Some(&kwargs))?;
    if components.get_item(0)?.extract::<i64>()? <= 1 {
        return Ok(py.None());
    }
    Ok((components.get_item(1)?, components.get_item(2)?)
        .into_pyobject(py)?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn bright_isolation_score(
    py: Python<'_>,
    isolation: &Bound<'_, PyAny>,
    cx: i64,
    cy: i64,
    radius: i64,
) -> PyResult<f64> {
    if isolation.is_none() {
        return Ok(1.);
    }
    let labels = isolation.get_item(0)?;
    let stats = isolation.get_item(1)?;
    let (h, w) = hw(&labels)?;
    if cx < 0 || cy < 0 || cx >= w || cy >= h {
        return Ok(0.35);
    }
    let label = labels.get_item((cy, cx))?.extract::<i64>()?;
    if label <= 0 || label >= stats.getattr("shape")?.get_item(0)?.extract::<i64>()? {
        return Ok(0.35);
    }
    let cv = py.import("cv2")?;
    let w = stats
        .get_item((label, cv.getattr("CC_STAT_WIDTH")?))?
        .extract::<f64>()?;
    let h = stats
        .get_item((label, cv.getattr("CC_STAT_HEIGHT")?))?
        .extract::<f64>()?;
    let d = (radius * 2 + 1) as f64;
    let elongation = w.max(h) / w.min(h).max(1.);
    let span = w.max(h);
    let size_score = if span <= d * 2.5 {
        1.
    } else {
        (1. - (span - d * 2.5) / (d * 3.)).max(0.)
    };
    let elongation_score = if elongation <= 3. {
        1.
    } else {
        (1. - (elongation - 3.) / 5.).max(0.)
    };
    Ok(size_score.min(elongation_score))
}
#[pyfunction]
pub fn bright_quality(det: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(number(det, "circularity")? * number(det, "annular_contrast")?.max(1.))
}
#[pyfunction]
pub fn bright_raw_rank(raw: &Bound<'_, PyAny>) -> PyResult<f64> {
    let priority = match raw.getattr("source")?.extract::<String>()?.as_str() {
        "matched_peak" => 3.,
        "contour" => 2.,
        "tophat_peak" | "dog_peak" => 1.,
        _ => 0.,
    };
    Ok(priority * 256.
        + number(raw, "prelim")? * (number(raw, "circularity")? * 1.2).clamp(0.2, 1.))
}
#[pyfunction]
pub fn bright_metal(py: Python<'_>, gray: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(gray)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((gray, np.getattr("uint8")?))?
            .unbind());
    }
    let cv = py.import("cv2")?;
    let mode = cv.getattr("THRESH_BINARY")?.extract::<i64>()?
        + cv.getattr("THRESH_OTSU")?.extract::<i64>()?;
    let mask = cv
        .getattr("threshold")?
        .call1((gray, 0, 255, mode))?
        .get_item(1)?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_ELLIPSE")?, (5, 5)))?;
    Ok(cv
        .getattr("morphologyEx")?
        .call1((mask, cv.getattr("MORPH_CLOSE")?, kernel))?
        .unbind())
}
#[pyfunction]
pub fn bright_edge_distance(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if size(image)? == 0 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((image, np.getattr("float32")?))?
            .unbind());
    }
    let cv = py.import("cv2")?;
    let blur = cv
        .getattr("GaussianBlur")?
        .call1((gray(py, image)?, (3, 3), 0.))?;
    let median = np.getattr("median")?.call1((&blur,))?.extract::<f64>()?;
    let lower = (0.66 * median).max(0.) as i64;
    let upper = (1.33 * median).max((lower + 1) as f64).min(255.) as i64;
    let edges = cv.getattr("Canny")?.call1((blur, lower, upper))?;
    Ok(cv
        .getattr("distanceTransform")?
        .call1((
            cv.getattr("bitwise_not")?.call1((edges,))?,
            cv.getattr("DIST_L2")?,
            3,
        ))?
        .unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bright_preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(bright_tophat, m)?)?;
    m.add_function(wrap_pyfunction!(bright_dog, m)?)?;
    m.add_function(wrap_pyfunction!(bright_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(bright_matched, m)?)?;
    m.add_function(wrap_pyfunction!(bright_percentile, m)?)?;
    m.add_function(wrap_pyfunction!(bright_tiled, m)?)?;
    m.add_function(wrap_pyfunction!(bright_peak_mask, m)?)?;
    m.add_function(wrap_pyfunction!(bright_odd, m)?)?;
    m.add_function(wrap_pyfunction!(bright_isolation, m)?)?;
    m.add_function(wrap_pyfunction!(bright_isolation_score, m)?)?;
    m.add_function(wrap_pyfunction!(bright_quality, m)?)?;
    m.add_function(wrap_pyfunction!(bright_raw_rank, m)?)?;
    m.add_function(wrap_pyfunction!(bright_metal, m)?)?;
    m.add_function(wrap_pyfunction!(bright_edge_distance, m)?)?;
    Ok(())
}
