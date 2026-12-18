use super::*;
use pyo3::types::PyDict;
// Preserve the original detector's deliberately truncated diagonal sample offsets.
#[allow(clippy::approx_constant)]
const DIAGONAL: f64 = 0.70710678;

#[pyfunction]
pub fn bright_clip(value: f64) -> f64 {
    value.clamp(0., 1.)
}
#[pyfunction]
pub fn bright_gray_f32(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    if image.getattr("ndim")?.extract::<usize>()? == 2
        && image.getattr("dtype")?.eq(np.getattr("float32")?)?
    {
        return Ok(image.clone().unbind());
    }
    Ok(gray(py, image)?
        .call_method1("astype", (np.getattr("float32")?,))?
        .unbind())
}
#[pyfunction]
pub fn bright_normalize(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let data = gray(py, image)?;
    if size(&data)? == 0 {
        return Ok(data.unbind());
    }
    let low = data.call_method0("min")?.extract::<f64>()?;
    let high = data.call_method0("max")?.extract::<f64>()?;
    if high - low <= 1e-6 {
        return Ok(np
            .getattr("zeros_like")?
            .call1((data, np.getattr("uint8")?))?
            .unbind());
    }
    Ok(np
        .getattr("clip")?
        .call1((
            data.call_method1("astype", (np.getattr("float32")?,))?
                .call_method1("__sub__", (low,))?
                .call_method1("__mul__", (255. / (high - low),))?,
            0,
            255,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn bright_response(py: Python<'_>, response: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let data = np.getattr("nan_to_num")?.call(
        (response.call_method1("astype", (np.getattr("float32")?,))?,),
        Some(&kwargs),
    )?;
    let high = if size(&data)? > 0 {
        data.call_method0("max")?.extract::<f64>()?
    } else {
        0.
    };
    if high <= 1e-6 {
        return Ok(np
            .getattr("zeros")?
            .call1((data.getattr("shape")?, np.getattr("uint8")?))?
            .unbind());
    }
    Ok(np
        .getattr("clip")?
        .call1((data.call_method1("__mul__", (255. / high,))?, 0, 255))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn bright_mode(value: &Bound<'_, PyAny>) -> PyResult<&'static str> {
    let text = if value.is_truthy()? {
        value.str()?.to_str()?.trim().to_lowercase()
    } else {
        String::new()
    };
    Ok(match text.as_str() {
        "disabled" | "off" | "none" | "false" | "0" => "disabled",
        "strict" | "hard" => "strict",
        _ => "soft",
    })
}
#[pyfunction]
pub fn bright_expanded(center: Point, size: f64, shape: Vec<i64>) -> Bbox {
    let half = (size * 0.5).round_ties_even().max(1.) as i64;
    let cx = center.0.round_ties_even() as i64;
    let cy = center.1.round_ties_even() as i64;
    let left = (cx - half).max(0);
    let top = (cy - half).max(0);
    let right = shape[1].min(cx + half + 1);
    let bottom = shape[0].min(cy + half + 1);
    (left, top, (right - left).max(0), (bottom - top).max(0))
}
#[pyfunction]
pub fn bright_patch(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<Py<PyAny>> {
    if size(data)? == 0 {
        return Ok(data.clone().unbind());
    }
    let (h, w) = hw(data)?;
    let pad = radius.round_ties_even().max(1.) as i64;
    let x = cx.round_ties_even() as i64;
    let y = cy.round_ties_even() as i64;
    let left = (x - pad).max(0);
    let top = (y - pad).max(0);
    let right = w.min(x + pad + 1);
    let bottom = h.min(y + pad + 1);
    Ok(if right <= left || bottom <= top {
        py.import("numpy")?
            .getattr("zeros")?
            .call1(((0, 0), data.getattr("dtype")?))?
    } else {
        roi(py, data, left, top, right, bottom)?
    }
    .unbind())
}
#[pyfunction]
pub fn bright_inside(data: &Bound<'_, PyAny>, x: f64, y: f64) -> PyResult<bool> {
    if size(data)? == 0 {
        return Ok(false);
    }
    let (h, w) = hw(data)?;
    Ok(x >= 0. && x <= (w - 1) as f64 && y >= 0. && y <= (h - 1) as f64)
}
#[pyfunction]
pub fn bright_bilinear(data: &Bound<'_, PyAny>, x: f64, y: f64) -> PyResult<f64> {
    if size(data)? == 0 {
        return Ok(0.);
    }
    let (h, w) = hw(data)?;
    let x = x.clamp(0., ((w - 1) as f64).max(0.));
    let y = y.clamp(0., ((h - 1) as f64).max(0.));
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = x - x0 as f64;
    let dy = y - y0 as f64;
    let top = data.get_item((y0, x0))?.extract::<f64>()? * (1. - dx)
        + data.get_item((y0, x1))?.extract::<f64>()? * dx;
    let bottom = data.get_item((y1, x0))?.extract::<f64>()? * (1. - dx)
        + data.get_item((y1, x1))?.extract::<f64>()? * dx;
    Ok(top * (1. - dy) + bottom * dy)
}
#[pyfunction]
pub fn bright_disk_f32(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    radius: f64,
) -> PyResult<f64> {
    if size(data)? == 0 {
        return Ok(0.);
    }
    let (h, w) = hw(data)?;
    let (x, y, rw, rh) = bright_expanded(center, radius * 2., vec![h, w]);
    if rw <= 0 || rh <= 0 {
        return Ok(0.);
    }
    let source = f32buffer(py, data)?;
    let values = source.as_slice(py).unwrap();
    let mut selected = Vec::new();
    let limit = (radius.max(1.).powi(2)) as f32;
    for yy in y..y + rh {
        let dy = yy as f32 - center.1 as f32;
        for xx in x..x + rw {
            let dx = xx as f32 - center.0 as f32;
            if dx * dx + dy * dy <= limit {
                selected.push(values[(yy * w + xx) as usize].get());
            }
        }
    }
    if selected.is_empty() {
        return Ok(0.);
    }
    array(py, &selected, vec![selected.len()], "float32")?
        .call_method0("mean")?
        .extract()
}
#[pyfunction]
pub fn bright_disk(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    center: Point,
    radius: f64,
) -> PyResult<f64> {
    bright_disk_f32(
        py,
        &bright_gray_f32(py, image)?.into_bound(py),
        center,
        radius,
    )
}
#[pyfunction]
pub fn bright_center_f32(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    diameter: f64,
) -> PyResult<f64> {
    if size(data)? == 0 {
        return Ok(0.);
    }
    let radius = (diameter * 0.5).max(1.);
    let pad = (radius * 2.2).round_ties_even().max(2.) as i64;
    let (h, w) = hw(data)?;
    let cx = center.0.round_ties_even() as i64;
    let cy = center.1.round_ties_even() as i64;
    let left = (cx - pad).max(0);
    let right = w.min(cx + pad + 1);
    let top = (cy - pad).max(0);
    let bottom = h.min(cy + pad + 1);
    if right <= left || bottom <= top {
        return Ok(0.);
    }
    let source = f32buffer(py, data)?;
    let values = source.as_slice(py).unwrap();
    let c = ((radius * 0.45).max(1.).powi(2)) as f32;
    let r0 = ((radius * 0.85).max(1.).powi(2)) as f32;
    let r1 = ((radius * 1.65).max(2.).powi(2)) as f32;
    let mut core = Vec::new();
    let mut ring = Vec::new();
    for y in top..bottom {
        let dy = y as f32 - center.1 as f32;
        for x in left..right {
            let dx = x as f32 - center.0 as f32;
            let distance = dx * dx + dy * dy;
            let value = values[(y * w + x) as usize].get();
            if distance <= c {
                core.push(value);
            }
            if distance >= r0 && distance <= r1 {
                ring.push(value);
            }
        }
    }
    if core.is_empty() || ring.is_empty() {
        return Ok(0.);
    }
    let a = array(py, &core, vec![core.len()], "float32")?.call_method0("mean")?;
    let b = array(py, &ring, vec![ring.len()], "float32")?.call_method0("mean")?;
    a.call_method1("__sub__", (b,))?.extract()
}
#[pyfunction]
pub fn bright_center(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    diameter: f64,
) -> PyResult<f64> {
    bright_center_f32(
        py,
        &bright_gray_f32(py, data)?.into_bound(py),
        center,
        diameter,
    )
}
#[pyfunction]
pub fn bright_mean_f32(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    diameter: f64,
) -> PyResult<f64> {
    if size(data)? == 0 {
        Ok(0.)
    } else {
        bright_disk_f32(py, data, center, (diameter * 0.22).max(1.))
    }
}
#[pyfunction]
pub fn bright_mean(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    diameter: f64,
) -> PyResult<f64> {
    bright_mean_f32(
        py,
        &bright_gray_f32(py, data)?.into_bound(py),
        center,
        diameter,
    )
}
#[pyfunction]
pub fn bright_radial_f32(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    if size(data)? == 0 {
        return Ok(0.);
    }
    let radius = radius.max(1.);
    let mut samples = Vec::new();
    for (dx, dy) in [
        (0., -1.),
        (DIAGONAL, -DIAGONAL),
        (1., 0.),
        (DIAGONAL, DIAGONAL),
        (0., 1.),
        (-DIAGONAL, DIAGONAL),
        (-1., 0.),
        (-DIAGONAL, -DIAGONAL),
    ] {
        let x = cx + radius * dx;
        let y = cy + radius * dy;
        if bright_inside(data, x, y)? {
            samples.push(bright_bilinear(data, x, y)? as f32);
        }
    }
    if samples.len() < 3 {
        return Ok(0.);
    }
    py.import("numpy")?
        .getattr("std")?
        .call1((array(py, &samples, vec![samples.len()], "float32")?,))?
        .extract()
}
#[pyfunction]
pub fn bright_radial(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    bright_radial_f32(
        py,
        &bright_gray_f32(py, data)?.into_bound(py),
        cx,
        cy,
        radius,
    )
}
#[pyfunction]
pub fn bright_edge_f32(
    _py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    if size(data)? == 0 {
        return Ok(0.);
    }
    let radius = radius.max(1.);
    let mut difference = 0_f64;
    for ((ax, ay), (bx, by)) in [
        ((0., -1.), (0., 1.)),
        ((1., 0.), (-1., 0.)),
        ((DIAGONAL, -DIAGONAL), (-DIAGONAL, DIAGONAL)),
        ((DIAGONAL, DIAGONAL), (-DIAGONAL, -DIAGONAL)),
    ] {
        let (ax, ay) = (cx + radius * ax, cy + radius * ay);
        let (bx, by) = (cx + radius * bx, cy + radius * by);
        if bright_inside(data, ax, ay)? && bright_inside(data, bx, by)? {
            difference = difference
                .max((bright_bilinear(data, ax, ay)? - bright_bilinear(data, bx, by)?).abs());
        }
    }
    Ok(difference)
}
#[pyfunction]
pub fn bright_edge(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    bright_edge_f32(
        py,
        &bright_gray_f32(py, data)?.into_bound(py),
        cx,
        cy,
        radius,
    )
}
#[pyfunction]
pub fn bright_line_f32(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    let patch = bright_patch(py, data, cx, cy, (radius * 1.8).max(2.))?.into_bound(py);
    if size(&patch)? <= 4 {
        return Ok(0.);
    }
    let cv = py.import("cv2")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("ksize", 3)?;
    let gx = cv
        .getattr("Sobel")?
        .call((&patch, cv.getattr("CV_32F")?, 1, 0), Some(&kwargs))?;
    let gy = cv
        .getattr("Sobel")?
        .call((patch, cv.getattr("CV_32F")?, 0, 1), Some(&kwargs))?;
    let np = py.import("numpy")?;
    let jxx = np
        .getattr("mean")?
        .call1((gx.call_method1("__mul__", (&gx,))?,))?
        .extract::<f64>()?;
    let jyy = np
        .getattr("mean")?
        .call1((gy.call_method1("__mul__", (&gy,))?,))?
        .extract::<f64>()?;
    let jxy = np
        .getattr("mean")?
        .call1((gx.call_method1("__mul__", (gy,))?,))?
        .extract::<f64>()?;
    let trace = jxx + jyy;
    if trace <= 1e-6 {
        return Ok(0.);
    }
    let delta = np
        .getattr("sqrt")?
        .call1(((jxx - jyy) * (jxx - jyy) + 4. * jxy * jxy,))?
        .extract::<f64>()?;
    Ok((100. * delta / (trace + 1e-6)).clamp(0., 100.))
}
#[pyfunction]
pub fn bright_line(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cx: f64,
    cy: f64,
    radius: f64,
) -> PyResult<f64> {
    bright_line_f32(
        py,
        &bright_gray_f32(py, data)?.into_bound(py),
        cx,
        cy,
        radius,
    )
}
#[pyfunction]
pub fn bright_mask_fraction(py: Python<'_>, mask: &Bound<'_, PyAny>, bbox: Bbox) -> PyResult<f64> {
    let data = gray(py, mask)?;
    if size(&data)? == 0 {
        return Ok(0.);
    }
    let (h, w) = hw(&data)?;
    let left = bbox.0.max(0);
    let top = bbox.1.max(0);
    let right = w.min(left + bbox.2.max(0));
    let bottom = h.min(top + bbox.3.max(0));
    if right <= left || bottom <= top {
        return Ok(0.);
    }
    let patch = roi(py, &data, left, top, right, bottom)?;
    Ok(py
        .import("cv2")?
        .getattr("countNonZero")?
        .call1((&patch,))?
        .extract::<f64>()?
        / size(&patch)? as f64)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bright_clip, m)?)?;
    m.add_function(wrap_pyfunction!(bright_gray_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(bright_response, m)?)?;
    m.add_function(wrap_pyfunction!(bright_mode, m)?)?;
    m.add_function(wrap_pyfunction!(bright_expanded, m)?)?;
    m.add_function(wrap_pyfunction!(bright_patch, m)?)?;
    m.add_function(wrap_pyfunction!(bright_inside, m)?)?;
    m.add_function(wrap_pyfunction!(bright_bilinear, m)?)?;
    m.add_function(wrap_pyfunction!(bright_disk_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_disk, m)?)?;
    m.add_function(wrap_pyfunction!(bright_center_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_center, m)?)?;
    m.add_function(wrap_pyfunction!(bright_mean_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_mean, m)?)?;
    m.add_function(wrap_pyfunction!(bright_radial_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_radial, m)?)?;
    m.add_function(wrap_pyfunction!(bright_edge_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_edge, m)?)?;
    m.add_function(wrap_pyfunction!(bright_line_f32, m)?)?;
    m.add_function(wrap_pyfunction!(bright_line, m)?)?;
    m.add_function(wrap_pyfunction!(bright_mask_fraction, m)?)?;
    Ok(())
}
