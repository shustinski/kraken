use pyo3::{prelude::*, types::PyDict};

#[pyfunction]
fn via_mask_mean(
    py: Python<'_>,
    patch: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let mask = mask.call_method1("view", (np.getattr("uint8")?,))?;
    if cv
        .call_method1("countNonZero", (&mask,))?
        .extract::<usize>()?
        == 0
    {
        return np.call_method1("mean", (patch,))?.extract();
    }
    let kw = PyDict::new(py);
    kw.set_item("mask", mask)?;
    cv.call_method("mean", (patch,), Some(&kw))?
        .get_item(0)?
        .extract()
}
#[pyfunction]
fn via_polarity_contrast(means: (f64, f64, f64), hypothesis: &str) -> f64 {
    let (c, i, o) = means;
    match hypothesis {
        "bright" => c - o,
        "dark" => o - c,
        "ring_light_ring" => ((i - c) + (i - o)).max(0.),
        "ring_dark_ring" => ((c - i) + (o - i)).max(0.),
        _ => 0.,
    }
}
#[pyfunction]
fn via_candidate_bbox(x: f64, y: f64, diameter: f64) -> (i64, i64, i64, i64) {
    let size = diameter.round_ties_even().max(1.);
    (
        (x - size * 0.5).round_ties_even() as i64,
        (y - size * 0.5).round_ties_even() as i64,
        size as i64,
        size as i64,
    )
}
#[pyfunction]
fn via_scales(py: Python<'_>, mut lo: f64, mut hi: f64, step: f64) -> PyResult<Vec<f64>> {
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    if step <= 0. {
        return Ok(vec![1.]);
    }
    let round = py.import("builtins")?.getattr("round")?;
    let mut out = Vec::new();
    while lo <= hi + 1e-6 {
        out.push(round.call1((lo, 4))?.extract()?);
        lo += step;
    }
    if out.is_empty() {
        out.push(1.);
    }
    Ok(out)
}
#[pyfunction]
fn via_hit_geometry(
    center: (f64, f64),
    bbox: (f64, f64),
    diameter: f64,
    strategy: &str,
    fixed: Vec<f64>,
) -> (f64, f64, f64, f64) {
    let observed = if diameter > 0. {
        diameter
    } else {
        (bbox.0 + bbox.1) * 0.5
    };
    let selected = fixed
        .into_iter()
        .filter(|v| (*v as i64) > 0)
        .min_by(|a, b| (a - observed).abs().total_cmp(&(b - observed).abs()));
    let (w, h) = if let Some(d) = selected {
        (d, d)
    } else if strategy.contains("template") && diameter > 0. {
        (diameter, diameter)
    } else if bbox.0 > 0. && bbox.1 > 0. {
        bbox
    } else if diameter > 0. {
        (diameter, diameter)
    } else {
        (4., 4.)
    };
    let offset = if strategy.contains("template") {
        0.
    } else {
        0.5
    };
    (center.0 + offset, center.1 + offset, w, h)
}
#[pyfunction]
fn via_bright_metrics(bbox: (f64, f64), responses: (f64, f64)) -> (f64, f64) {
    ((bbox.0 + bbox.1) * 0.5, (responses.0 + responses.1) * 0.5)
}
#[pyfunction]
fn via_center_in_range(value: f64, hypothesis: &str, config: &Bound<'_, PyAny>) -> PyResult<bool> {
    let prefix = match hypothesis {
        "bright" | "ring_dark_ring" => "bright",
        "dark" | "ring_light_ring" => "dark",
        _ => return Ok(true),
    };
    if !config
        .getattr(format!("{prefix}_range_enabled"))?
        .is_truthy()?
    {
        return Ok(true);
    }
    let lo = config
        .getattr(format!("{prefix}_range_min"))?
        .extract::<f64>()?;
    let hi = config
        .getattr(format!("{prefix}_range_max"))?
        .extract::<f64>()?;
    Ok(lo <= value && value <= hi)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_mask_mean, m)?)?;
    m.add_function(wrap_pyfunction!(via_polarity_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(via_candidate_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(via_scales, m)?)?;
    m.add_function(wrap_pyfunction!(via_hit_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(via_bright_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(via_center_in_range, m)?)?;
    m.add_function(wrap_pyfunction!(via_contact_center, m)?)?;
    m.add_function(wrap_pyfunction!(via_contact_square, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_crop, m)?)?;
    m.add_function(wrap_pyfunction!(via_scale01, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_detection, m)?)?;
    m.add_function(wrap_pyfunction!(via_coordinate_grids, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_image, m)?)?;
    Ok(())
}

#[pyfunction]
fn via_contact_center(bbox: (f64, f64, f64, f64), points: Vec<(f64, f64)>) -> (f64, f64) {
    let (x, y, w, h) = bbox;
    if w > 0. && h > 0. {
        return (x + 0.5 * w, y + 0.5 * h);
    }
    if points.is_empty() {
        return (0., 0.);
    }
    let n = points.len() as f64;
    (
        points.iter().map(|p| p.0).sum::<f64>() / n,
        points.iter().map(|p| p.1).sum::<f64>() / n,
    )
}
type ContactSquare = (Vec<(i64, i64)>, (i64, i64, i64, i64), f64, f64);
#[pyfunction]
fn via_contact_square(points: Vec<(f64, f64)>, diameter: i64) -> PyResult<ContactSquare> {
    let Some(&first) = points.first() else {
        return Err(pyo3::exceptions::PyValueError::new_err("empty contact"));
    };
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (first.0, first.0, first.1, first.1);
    for &(x, y) in &points {
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    let size = diameter.max(1);
    let half = size as f64 * 0.5;
    let x = ((xmin + xmax) * 0.5 - half).round_ties_even() as i64;
    let y = ((ymin + ymax) * 0.5 - half).round_ties_even() as i64;
    Ok((
        vec![(x, y), (x + size, y), (x + size, y + size), (x, y + size)],
        (x, y, size, size),
        (size * size) as f64,
        (4 * size) as f64,
    ))
}
#[pyfunction]
fn via_template_crop<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    region: (f64, f64, f64, f64),
) -> PyResult<Option<Bound<'py, PyAny>>> {
    use pyo3::types::PySlice;
    let data = py.import("numpy")?.call_method1("asarray", (image,))?;
    if data.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(None);
    }
    let shape = data.getattr("shape")?;
    let h = shape.get_item(0)?.extract::<i64>()?;
    let w = shape.get_item(1)?.extract::<i64>()?;
    let (x, y, width, height) = region;
    let left = (x.floor() as i64).max(0);
    let top = (y.floor() as i64).max(0);
    let right = ((x + width).ceil() as i64).min(w);
    let bottom = ((y + height).ceil() as i64).min(h);
    if right - left < 2 || bottom - top < 2 {
        return Ok(None);
    }
    let crop = data
        .get_item((
            PySlice::new(py, top as isize, bottom as isize, 1),
            PySlice::new(py, left as isize, right as isize, 1),
        ))?
        .call_method0("copy")?;
    Ok(Some(super::flow::via_gray(py, &crop)?))
}
#[pyfunction]
fn via_scale01(x: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        0.
    } else {
        ((x - lo) / (hi - lo)).min(1.).clamp(0., 1.)
    }
}
#[pyfunction]
fn via_template_threshold(config: &Bound<'_, PyAny>, index: usize) -> PyResult<f64> {
    let values = config.getattr("min_correlations")?;
    let value = if index < values.len()? {
        values.get_item(index)?.extract::<f64>()?
    } else {
        config.getattr("min_correlation")?.extract::<f64>()?
    };
    Ok(value.min(1.).clamp(0., 1.) * 100.)
}
#[pyfunction]
fn via_template_detection<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    for key in ["x", "y", "bbox", "score", "template_index"] {
        kw.set_item(key, raw.getattr(key)?)?;
    }
    let index = raw.getattr("template_index")?.extract::<usize>()?;
    let diameters = config.getattr("output_diameters")?;
    kw.set_item(
        "diameter_estimate",
        if index < diameters.len()? {
            diameters.get_item(index)?
        } else {
            raw.getattr("diameter_estimate")?
        },
    )?;
    let score = raw.getattr("score")?.extract::<f64>()?;
    let bbox = raw.getattr("bbox")?.extract::<(f64, f64, f64, f64)>()?;
    kw.set_item("contrast", score * 0.32)?;
    kw.set_item("prominence", score * 0.20)?;
    kw.set_item("compactness", 0.5)?;
    kw.set_item("aspect", bbox.2.max(bbox.3) / (bbox.2.min(bbox.3) + 1e-6))?;
    kw.set_item("polarity_hypothesis", "template")?;
    py.import("contour.vision.via_detection.result")?
        .getattr("ViaDetection")?
        .call((), Some(&kw))
}
#[pyfunction]
fn via_coordinate_grids(py: Python<'_>, shape: (usize, usize)) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    Ok(np.call_method("indices", (shape,), Some(&kw))?.unbind())
}

#[pyfunction]
fn via_template_image<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let np = py.import("numpy")?;
    let data = np.call_method1("asarray", (image, np.getattr("uint8")?))?;
    let data = if data.getattr("ndim")?.extract::<usize>()? == 3 {
        super::flow::via_gray(py, &data)?
    } else {
        data
    };
    if data.getattr("ndim")?.extract::<usize>()? != 2 {
        return Ok(None);
    }
    let shape = data.getattr("shape")?;
    if shape.get_item(0)?.extract::<usize>()? < 2 || shape.get_item(1)?.extract::<usize>()? < 2 {
        return Ok(None);
    }
    Ok(Some(data.call_method0("copy")?))
}
