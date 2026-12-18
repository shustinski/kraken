use super::*;
use pyo3::types::PyList;

#[pyfunction]
pub fn legacy_refine(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    cx: i64,
    cy: i64,
    radius: i64,
    bright: bool,
) -> PyResult<(f64, f64)> {
    let radius = radius.max(2);
    let half = radius.max((radius as f64 * 1.1).round_ties_even() as i64);
    let (h, w) = hw(gray)?;
    let x0 = (cx - half).max(0);
    let y0 = (cy - half).max(0);
    let x1 = w.min(cx + half + 1);
    let y1 = h.min(cy + half + 1);
    if x1 <= x0 || y1 <= y0 {
        return Ok((cx as f64, cy as f64));
    }
    let np = py.import("numpy")?;
    let patch = roi(py, gray, x0, y0, x1, y1)?.call_method1("astype", (np.getattr("float32")?,))?;
    let lo = patch.call_method0("min")?.extract::<f64>()?;
    let hi = patch.call_method0("max")?.extract::<f64>()?;
    if hi - lo < 5. {
        return Ok((cx as f64, cy as f64));
    }
    let threshold = lo + (hi - lo) * 0.5;
    let weights = patch.call_method1(if bright { "__sub__" } else { "__rsub__" }, (threshold,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("out", &weights)?;
    np.getattr("maximum")?.call((&weights, 0.), Some(&kwargs))?;
    let total = weights.call_method0("sum")?.extract::<f64>()?;
    if total <= 1e-6 {
        return Ok((cx as f64, cy as f64));
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np.getattr("float32")?)?;
    let ys = np
        .getattr("arange")?
        .call((y1 - y0,), Some(&kwargs))?
        .call_method1("reshape", (-1, 1))?;
    let xs = np
        .getattr("arange")?
        .call((x1 - x0,), Some(&kwargs))?
        .call_method1("reshape", (1, -1))?;
    let mean_x = weights
        .call_method1("__mul__", (xs,))?
        .call_method0("sum")?
        .call_method1("__truediv__", (total,))?
        .extract::<f64>()?;
    let mean_y = weights
        .call_method1("__mul__", (ys,))?
        .call_method0("sum")?
        .call_method1("__truediv__", (total,))?
        .extract::<f64>()?;
    let mut x = x0 as f64 + mean_x;
    let mut y = y0 as f64 + mean_y;
    let dx = x - cx as f64;
    let dy = y - cy as f64;
    let distance = np.getattr("hypot")?.call1((dx, dy))?.extract::<f64>()?;
    let max_move = radius as f64 * 0.9;
    if distance > max_move && distance > 1e-6 {
        let scale = max_move / distance;
        x = cx as f64 + dx * scale;
        y = cy as f64 + dy * scale;
    }
    Ok((x, y))
}
#[pyfunction]
pub fn legacy_isolation_score(extent: Option<(i64, i64, i64)>, radius: i64) -> f64 {
    let Some((_, w, h)) = extent else {
        return 1.;
    };
    let maximum = w.max(h) as f64;
    if maximum <= 0. {
        return 1.;
    }
    let diameter = (radius * 2 + 1) as f64;
    let lo = diameter * 2.5;
    let hi = diameter * 5.;
    if maximum <= lo {
        1.
    } else if maximum >= hi {
        0.
    } else {
        1. - (maximum - lo) / (hi - lo).max(1e-6)
    }
}
#[pyfunction]
pub fn legacy_radial(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    cx: i64,
    cy: i64,
    radius: i64,
    bright: bool,
) -> PyResult<f64> {
    let radius = radius.max(2);
    let padding = (radius as f64 * 0.7).round_ties_even().max(2.) as i64;
    let (h, w) = hw(gray)?;
    let left = (cx - radius - padding).max(0);
    let top = (cy - radius - padding).max(0);
    let right = w.min(cx + radius + padding + 1);
    let bottom = h.min(cy + radius + padding + 1);
    if right <= left || bottom <= top {
        return Ok(0.);
    }
    let np = py.import("numpy")?;
    let patch = roi(py, &u8image(py, gray)?, left, top, right, bottom)?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let yy = np
        .getattr("arange")?
        .call1((top - cy, bottom - cy))?
        .call_method1("reshape", (-1, 1))?;
    let xx = np
        .getattr("arange")?
        .call1((left - cx, right - cx))?
        .call_method1("reshape", (1, -1))?;
    let distance = xx
        .call_method1("__mul__", (&xx,))?
        .call_method1("__add__", (yy.call_method1("__mul__", (&yy,))?,))?;
    let inner = distance.call_method1("__le__", ((radius as f64 * 0.55).max(1.).powi(2),))?;
    let outer = distance
        .call_method1("__ge__", ((radius as f64 * 1.15).powi(2),))?
        .call_method1(
            "__and__",
            (distance.call_method1("__le__", ((radius as f64 * 1.75).powi(2),))?,),
        )?;
    if !np.getattr("any")?.call1((&inner,))?.is_truthy()?
        || !np.getattr("any")?.call1((&outer,))?.is_truthy()?
    {
        return Ok(0.);
    }
    let inside = np
        .getattr("mean")?
        .call1((patch.get_item(inner)?,))?
        .extract::<f64>()?;
    let outside = np
        .getattr("mean")?
        .call1((patch.get_item(outer)?,))?
        .extract::<f64>()?;
    Ok(if bright {
        inside - outside
    } else {
        outside - inside
    })
}
#[pyfunction]
pub fn legacy_coverage(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    gx: &Bound<'_, PyAny>,
    gy: &Bound<'_, PyAny>,
    sectors: i64,
) -> PyResult<f64> {
    let np = py.import("numpy")?;
    if sectors <= 0 || !np.getattr("any")?.call1((mask,))?.is_truthy()? {
        return Ok(0.);
    }
    let angles = np
        .getattr("arctan2")?
        .call1((gy.get_item(mask)?, gx.get_item(mask)?))?;
    let bins = np
        .getattr("floor")?
        .call1((angles
            .call_method1("__add__", (std::f64::consts::PI,))?
            .call_method1("__truediv__", (2. * std::f64::consts::PI,))?
            .call_method1("__mul__", (sectors,))?,))?
        .call_method1("astype", (np.getattr("int32")?,))?;
    let bins = np.getattr("clip")?.call1((bins, 0, sectors - 1))?;
    Ok(size(&np.getattr("unique")?.call1((bins,))?)? as f64 / sectors as f64)
}
#[pyfunction]
pub fn legacy_edge_ring(
    py: Python<'_>,
    gradient: &Bound<'_, PyAny>,
    cx: i64,
    cy: i64,
    radius: i64,
) -> PyResult<(f64, f64)> {
    let radius = radius.max(2);
    let padding = (radius as f64 * 0.35).round_ties_even().max(2.) as i64;
    let (h, w) = hw(gradient)?;
    let left = (cx - radius - padding).max(0);
    let top = (cy - radius - padding).max(0);
    let right = w.min(cx + radius + padding + 1);
    let bottom = h.min(cy + radius + padding + 1);
    if right <= left || bottom <= top || size(gradient)? == 0 {
        return Ok((0., 0.));
    }
    let patch = roi(py, gradient, left, top, right, bottom)?;
    if size(&patch)? == 0 {
        return Ok((0., 0.));
    }
    let np = py.import("numpy")?;
    let yy = np
        .getattr("arange")?
        .call1((top - cy, bottom - cy))?
        .call_method1("reshape", (-1, 1))?;
    let xx = np
        .getattr("arange")?
        .call1((left - cx, right - cx))?
        .call_method1("reshape", (1, -1))?;
    let gx = np.getattr("broadcast_to")?.call1((
        xx.call_method1("astype", (np.getattr("float32")?,))?,
        patch.getattr("shape")?,
    ))?;
    let gy = np.getattr("broadcast_to")?.call1((
        yy.call_method1("astype", (np.getattr("float32")?,))?,
        patch.getattr("shape")?,
    ))?;
    let distance = np.getattr("sqrt")?.call1((gx
        .call_method1("__mul__", (&gx,))?
        .call_method1("__add__", (gy.call_method1("__mul__", (&gy,))?,))?,))?;
    let inner = (radius as f64 - (radius as f64 * 0.30).max(1.)).max(1.);
    let outer = radius as f64 + (radius as f64 * 0.30).max(1.);
    let ring = distance
        .call_method1("__ge__", (inner,))?
        .call_method1("__and__", (distance.call_method1("__le__", (outer,))?,))?;
    if !np.getattr("any")?.call1((&ring,))?.is_truthy()? {
        return Ok((0., 0.));
    }
    let values = patch
        .get_item(&ring)?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let mean = if size(&values)? > 0 {
        values.call_method0("mean")?.extract::<f64>()?
    } else {
        0.
    };
    let strong = ring.call_method1(
        "__and__",
        (patch
            .call_method1("astype", (np.getattr("float32")?,))?
            .call_method1("__ge__", ((mean * 1.10).max(20.),))?,),
    )?;
    Ok((mean, legacy_coverage(py, &strong, &gx, &gy, 16)?))
}
#[pyfunction]
pub fn legacy_templates(py: Python<'_>, settings: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let out = PyList::empty(py);
    for payload in settings.getattr("via_template_images")?.try_iter()? {
        let payload = payload?;
        let template = np
            .getattr("asarray")?
            .call1((payload,))
            .and_then(|a| u8image(py, &a));
        let mut template = match template {
            Ok(v) => v,
            Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                py.import("logging")?
                    .call_method1(
                        "getLogger",
                        ("contour.application.use_cases.processing._core",),
                    )?
                    .call_method1(
                        "debug",
                        ("Skipping invalid saved via template: %s", e.to_string()),
                    )?;
                continue;
            }
            Err(e) => return Err(e),
        };
        if template.getattr("ndim")?.extract::<i64>()? == 3 {
            template = py
                .import(
                    "contour.application.use_cases.processing._core_parts.refine_conductor_mask_by",
                )?
                .getattr("_via_grayscale")?
                .call1((template,))?;
        }
        if template.getattr("ndim")?.extract::<i64>()? != 2 {
            continue;
        }
        let (h, w) = hw(&template)?;
        if h < 2 || w < 2 {
            continue;
        }
        out.append(template)?;
    }
    Ok(out.into_any().unbind())
}
#[pyfunction]
pub fn legacy_normalize(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let data = u8image(py, image)?;
    if size(&data)? == 0 {
        return Ok(data.unbind());
    }
    let low = data.call_method0("min")?.extract::<i64>()?;
    let high = data.call_method0("max")?.extract::<i64>()?;
    if high <= low {
        return Ok(data.unbind());
    }
    let np = py.import("numpy")?;
    Ok(np
        .getattr("clip")?
        .call1((
            data.call_method1("astype", (np.getattr("float32")?,))?
                .call_method1("__sub__", (low,))?
                .call_method1("__mul__", (255. / (high - low) as f64,))?,
            0,
            255,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(legacy_refine, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_isolation_score, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_radial, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_edge_ring, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_templates, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_normalize, m)?)?;
    Ok(())
}
