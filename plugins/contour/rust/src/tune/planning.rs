use pyo3::exceptions::PyValueError;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PySlice},
};
type Bbox = (i64, i64, i64, i64);
fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("contour.application.use_cases.autotune")
}
#[pyfunction]
pub fn tune_roi(polygons: &Bound<'_, PyAny>, shape: Vec<i64>) -> PyResult<Bbox> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err("Expected image height and width"));
    }
    let mut boxes = polygons
        .try_iter()?
        .map(|p| p?.getattr("bbox")?.extract::<Bbox>())
        .collect::<PyResult<Vec<_>>>()?
        .into_iter();
    let (mut x0, mut y0, w, h) = boxes
        .next()
        .ok_or_else(|| PyValueError::new_err("min() iterable argument is empty"))?;
    let (mut x1, mut y1) = (x0 + w, y0 + h);
    for (x, y, w, h) in boxes {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + w);
        y1 = y1.max(y + h);
    }
    let px = 12.max(((x1 - x0) as f64 * 0.18).round_ties_even() as i64);
    let py = 12.max(((y1 - y0) as f64 * 0.18).round_ties_even() as i64);
    let left = 0.max(x0 - px);
    let top = 0.max(y0 - py);
    Ok((
        left,
        top,
        1.max(shape[1].min(x1 + px) - left),
        1.max(shape[0].min(y1 + py) - top),
    ))
}
#[pyfunction]
pub fn tune_shift<'py>(
    polygons: &Bound<'py, PyAny>,
    dx: i64,
    dy: i64,
) -> PyResult<Bound<'py, PyList>> {
    let py = polygons.py();
    let out = PyList::empty(py);
    let domain = py.import("contour.domain")?;
    for p in polygons.try_iter()? {
        let p = p?.call_method0("clone")?;
        let points = p.getattr("points")?.extract::<Vec<(f64, f64)>>()?;
        let shifted: Vec<_> = points
            .into_iter()
            .map(|(x, y)| (x + dx as f64, y + dy as f64))
            .collect();
        p.setattr("points", domain.call_method1("integer_points", (shifted,))?)?;
        let (x, y, w, h): Bbox = p.getattr("bbox")?.extract()?;
        p.setattr("bbox", (x + dx, y + dy, w, h))?;
        out.append(p)?;
    }
    Ok(out)
}
#[pyfunction]
pub fn tune_crop<'py>(image: &Bound<'py, PyAny>, bbox: Bbox) -> PyResult<Bound<'py, PyAny>> {
    let py = image.py();
    let (x, y, w, h) = bbox;
    image
        .get_item((
            PySlice::new(py, y as isize, (y + h) as isize, 1),
            PySlice::new(py, x as isize, (x + w) as isize, 1),
        ))?
        .call_method0("copy")
}
#[pyfunction]
pub fn tune_blocks(shape: Vec<i64>) -> PyResult<Vec<i64>> {
    let min = 3.max(
        *shape
            .iter()
            .take(2)
            .min()
            .ok_or_else(|| PyValueError::new_err("min() iterable argument is empty"))?,
    );
    let max = if min % 2 == 1 { min } else { min - 1 };
    let valid: Vec<_> = [11, 21, 31].into_iter().filter(|v| *v <= max).collect();
    if valid.is_empty() {
        Ok(vec![3.max(max)])
    } else {
        Ok(valid)
    }
}
#[pyfunction]
pub fn tune_object_type(polygons: &Bound<'_, PyAny>) -> PyResult<&'static str> {
    let mut via = 0;
    for p in polygons.try_iter()? {
        let p = p?;
        if p.getattr("category")?.eq("via")? || p.getattr("shape_hint")?.eq("box")? {
            via += 1;
        }
    }
    Ok(if via as f64 > polygons.len()? as f64 / 2. {
        "via"
    } else {
        "conductor"
    })
}
#[pyfunction]
pub fn tune_border(polygons: &Bound<'_, PyAny>, shape: Vec<i64>) -> PyResult<bool> {
    if shape.len() < 2 {
        return Err(PyValueError::new_err("Expected image height and width"));
    }
    for p in polygons.try_iter()? {
        let (x, y, w, h): Bbox = p?.getattr("bbox")?.extract()?;
        if x <= 0 || y <= 0 || x + w >= shape[1] || y + h >= shape[0] {
            return Ok(true);
        }
    }
    Ok(false)
}
#[pyfunction]
pub fn tune_limits(stats: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let mut limits = Vec::new();
    for (key, scale) in [("component_areas", 0.35), ("component_perimeters", 0.4)] {
        let values: Vec<f64> = stats.get_item(key)?.extract()?;
        limits.push(1f64.max(values.into_iter().reduce(f64::min).unwrap_or(0.) * scale));
    }
    Ok((limits[0], limits[1]))
}
#[pyfunction]
pub fn tune_scaled_steps<'py>(
    py: Python<'py>,
    scale: f64,
    steps: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    let m = module(py)?;
    let resize = |scale: f64, interpolation: &str| -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("scale", scale)?;
        kw.set_item("interpolation", interpolation)?;
        m.getattr("_step")?.call(("scale_resize",), Some(&kw))
    };
    if (scale - 1.).abs() > 1e-6 {
        out.append(resize(scale, "linear")?)?;
    }
    for step in steps.try_iter()? {
        out.append(step?.call_method0("clone")?)?;
    }
    if (scale - 1.).abs() > 1e-6 {
        out.append(resize(1. / scale, "nearest")?)?;
    }
    Ok(out)
}
#[pyfunction]
pub fn tune_contour_candidates<'py>(
    polygons: &Bound<'py, PyAny>,
    shape: Vec<i64>,
) -> PyResult<Bound<'py, PyList>> {
    let py = polygons.py();
    let mut areas = Vec::new();
    let mut perimeters = Vec::new();
    let mut hole = false;
    for p in polygons.try_iter()? {
        let p = p?;
        if p.getattr("is_hole")?.is_truthy()? {
            hole = true;
            continue;
        }
        let a = p.getattr("area")?.extract::<f64>()?;
        let r = p.getattr("perimeter")?.extract::<f64>()?;
        if a > 0. {
            areas.push(a);
        }
        if r > 0. {
            perimeters.push(r);
        }
    }
    let mut min_areas = vec![0.];
    let mut min_perimeters = vec![0.];
    if let Some(a) = areas.into_iter().reduce(f64::min) {
        min_areas.extend([1f64.max(a * 0.15), 1f64.max(a * 0.4)]);
    }
    if let Some(p) = perimeters.into_iter().reduce(f64::min) {
        min_perimeters.push(1f64.max(p * 0.2));
    }
    let object = tune_object_type(polygons)?;
    let border = tune_border(polygons, shape)?;
    let mut modes = vec!["RETR_EXTERNAL", "RETR_CCOMP"];
    if hole {
        modes.push("RETR_TREE");
    }
    let cls = module(py)?.getattr("ContourExtractionSettings")?;
    let unique = PyDict::new(py);
    let json = py.import("json")?;
    let json_kw = PyDict::new(py);
    json_kw.set_item("ensure_ascii", false)?;
    json_kw.set_item("sort_keys", true)?;
    for mode in modes {
        for approximation in ["CHAIN_APPROX_SIMPLE", "CHAIN_APPROX_NONE"] {
            for (epsilon, relative) in [
                (0., false),
                (0.75, false),
                (1.5, false),
                (2.5, false),
                (0.0015, true),
                (0.003, true),
            ] {
                for area in &min_areas {
                    for perimeter in &min_perimeters {
                        let kw = PyDict::new(py);
                        kw.set_item("retrieval_mode", mode)?;
                        kw.set_item("approximation_mode", approximation)?;
                        kw.set_item("epsilon", epsilon)?;
                        kw.set_item("epsilon_relative", relative)?;
                        kw.set_item("preserve_corners", true)?;
                        kw.set_item("min_area", area)?;
                        kw.set_item("max_area", py.None())?;
                        kw.set_item("min_perimeter", perimeter)?;
                        kw.set_item("min_points", 3)?;
                        kw.set_item("object_type", object)?;
                        kw.set_item(
                            "output_mode",
                            if object == "via" { "box" } else { "polygon" },
                        )?;
                        kw.set_item("exclude_border_touching", !border)?;
                        let candidate = cls.call((), Some(&kw))?;
                        let signature = json.call_method(
                            "dumps",
                            (candidate.call_method0("to_dict")?,),
                            Some(&json_kw),
                        )?;
                        unique.call_method1("setdefault", (signature, candidate))?;
                    }
                }
            }
        }
    }
    Ok(unique.values())
}

#[pyfunction]
fn tune_expand_candidates<'py>(
    templates: &Bound<'py, PyAny>,
    scales: Vec<f64>,
) -> PyResult<Bound<'py, PyList>> {
    let py = templates.py();
    let unique = PyDict::new(py);
    let m = module(py)?;
    let add = |scale: f64, parts: Vec<Bound<'py, PyAny>>| -> PyResult<()> {
        let steps = PyList::empty(py);
        for part in parts {
            for step in part.try_iter()? {
                steps.append(step?)?;
            }
        }
        let scaled = tune_scaled_steps(py, scale, steps.as_any())?;
        let config = m
            .getattr("PreprocessingPipeline")?
            .call1((scaled,))?
            .call_method0("to_dict")?;
        let signature = m.call_method1("_pipeline_signature", (&config,))?;
        unique.call_method1("setdefault", (signature, config))?;
        Ok(())
    };
    for scale in scales {
        for filter in templates.get_item("filters")?.try_iter()? {
            let filter = filter?;
            for bin in templates.get_item("binarizers")?.try_iter()? {
                let bin = bin?;
                for post in templates.get_item("post")?.try_iter()? {
                    add(scale, vec![filter.clone(), bin.clone(), post?])?;
                }
            }
        }
        for filter in templates.get_item("edge_filters")?.try_iter()? {
            let filter = filter?;
            for edge in templates.get_item("edges")?.try_iter()? {
                add(scale, vec![filter.clone(), edge?])?;
            }
        }
        for color in templates.get_item("colors")?.try_iter()? {
            add(scale, vec![color?])?;
        }
    }
    Ok(unique.values())
}
#[pyfunction]
fn tune_run<'py>(
    source: &Bound<'py, PyAny>,
    polygons: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = source.py();
    let m = module(py)?;
    let np = py.import("numpy")?;
    let image = py
        .import("contour.utils")?
        .call_method1("ensure_uint8", (np.call_method1("asarray", (source,))?,))?;
    let shape: Vec<i64> = image.getattr("shape")?.extract()?;
    if !(shape.len() == 2 || (shape.len() == 3 && [3, 4].contains(&shape[2]))) {
        return Err(PyValueError::new_err(
            "Auto tune expects a grayscale-compatible image.",
        ));
    }
    if polygons.len()? == 0 {
        return Err(PyValueError::new_err(
            "Auto tune requires at least one reference polygon.",
        ));
    }
    let roi = tune_roi(polygons, shape)?;
    let crop = tune_crop(&image, roi)?;
    let local = tune_shift(polygons, -roi.0, -roi.1)?;
    let crop_shape: Vec<i64> = crop.getattr("shape")?.extract()?;
    let target = m.call_method1("_render_polygon_mask", (crop.getattr("shape")?, &local))?;
    if !np.call_method1("any", (&target,))?.is_truthy()? {
        return Err(PyValueError::new_err(
            "Reference polygons do not cover any pixels.",
        ));
    }
    let stats = m.call_method1("_build_reference_stats", (&crop, &target))?;
    let candidates = m.call_method1(
        "_build_pipeline_candidates",
        (crop.getattr("shape")?, stats),
    )?;
    let ranked = m.call_method1("_rank_mask_candidates", (&crop, &target, candidates))?;
    let contours = tune_contour_candidates(local.as_any(), crop_shape)?;
    let count = local.iter().try_fold(0usize, |n, p| -> PyResult<usize> {
        Ok(n + usize::from(!p.getattr("is_hole")?.is_truthy()?))
    })?;
    let (pipeline, settings, score, mask_score, evaluations) = super::tune_contours(
        py,
        &target,
        ranked.get_item(0)?.cast::<PyList>()?,
        &contours,
        count,
    )?;
    let kw = PyDict::new(py);
    kw.set_item(
        "pipeline_config",
        py.import("builtins")?.call_method1("dict", (pipeline,))?,
    )?;
    kw.set_item(
        "contour_settings",
        m.getattr("ContourExtractionSettings")?
            .call_method1("from_dict", (settings.call_method0("to_dict")?,))?,
    )?;
    kw.set_item("score", score)?;
    kw.set_item("mask_score", mask_score)?;
    kw.set_item("roi_bbox", roi)?;
    kw.set_item(
        "evaluations",
        ranked.get_item(1)?.extract::<usize>()? + evaluations,
    )?;
    m.getattr("AutoTuneResult")?.call((), Some(&kw))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tune_expand_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(tune_run, m)?)?;
    m.add_function(wrap_pyfunction!(tune_roi, m)?)?;
    m.add_function(wrap_pyfunction!(tune_shift, m)?)?;
    m.add_function(wrap_pyfunction!(tune_crop, m)?)?;
    m.add_function(wrap_pyfunction!(tune_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(tune_object_type, m)?)?;
    m.add_function(wrap_pyfunction!(tune_border, m)?)?;
    m.add_function(wrap_pyfunction!(tune_limits, m)?)?;
    m.add_function(wrap_pyfunction!(tune_scaled_steps, m)?)?;
    m.add_function(wrap_pyfunction!(tune_contour_candidates, m)?)?;
    Ok(())
}
