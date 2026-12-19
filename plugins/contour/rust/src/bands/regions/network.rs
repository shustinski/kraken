use super::super::*;
use pyo3::types::{PyDict, PySlice};

fn binary<'py>(py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.utils")?
        .getattr("ensure_binary_mask")?
        .call1((value,))
}
#[pyfunction]
pub fn boundary_collapse(
    py: Python<'_>,
    nms: &Bound<'_, PyAny>,
    magnitude: &Bound<'_, PyAny>,
    orientation: &Bound<'_, PyAny>,
    maximum: i64,
) -> PyResult<Py<PyAny>> {
    if maximum <= 1 {
        return Ok(nms.clone().unbind());
    }
    let np = py.import("numpy")?;
    let mag = magnitude.call_method1("astype", (np.getattr("float32")?,))?;
    let kept = nms.call_method0("copy")?;
    let discrete = np
        .getattr("round")?
        .call1((orientation.call_method1("__truediv__", (std::f64::consts::PI / 4.,))?,))?
        .call_method1("astype", (np.getattr("int32")?,))?
        .call_method1("__mod__", (4,))?;
    let on = nms.call_method1("__gt__", (0,))?;
    let shift = py
        .import("contour.vision.metal_recovery.structural_watershed")?
        .getattr("_shift_no_wrap")?;
    for (index, (dx, dy)) in [(1, 0), (1, 1), (0, 1), (-1, 1)].into_iter().enumerate() {
        let direction = discrete
            .call_method1("__eq__", (index,))?
            .call_method1("__and__", (&on,))?;
        if !np.getattr("any")?.call1((&direction,))?.is_truthy()? {
            continue;
        }
        for offset in 2..=maximum {
            let partner = shift
                .call1((nms, dx * offset, dy * offset))?
                .call_method1("__gt__", (0,))?;
            let partner_mag = shift.call1((&mag, dx * offset, dy * offset))?;
            let mid = if offset == 2 {
                shift.call1((&mag, dx, dy))?
            } else {
                mag.clone()
            };
            let no_valley = mid.call_method1(
                "__ge__",
                (np.getattr("minimum")?
                    .call1((&mag, &partner_mag))?
                    .call_method1("__mul__", (0.85,))?,),
            )?;
            let weaker = direction
                .call_method1("__and__", (partner,))?
                .call_method1("__and__", (no_valley,))?
                .call_method1("__and__", (mag.call_method1("__lt__", (partner_mag,))?,))?;
            kept.set_item(weaker, 0)?;
        }
    }
    Ok(kept.unbind())
}
#[pyfunction]
pub fn boundary_hysteresis(
    py: Python<'_>,
    nms: &Bound<'_, PyAny>,
    magnitude: &Bound<'_, PyAny>,
    high: f64,
    low: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let np = py.import("numpy")?;
    let on = nms.call_method1("__gt__", (0,))?;
    let empty = np
        .getattr("zeros")?
        .call1((nms.getattr("shape")?, np.getattr("bool_")?))?;
    if !np.getattr("any")?.call1((&on,))?.is_truthy()? {
        return Ok((
            empty.clone().unbind(),
            empty.clone().unbind(),
            empty.unbind(),
        ));
    }
    let values = magnitude.get_item(&on)?;
    let hi = np
        .getattr("percentile")?
        .call1((&values, high))?
        .extract::<f64>()?;
    let lo = np
        .getattr("percentile")?
        .call1((values, low.min(high)))?
        .extract::<f64>()?;
    let strong = on.call_method1("__and__", (magnitude.call_method1("__ge__", (hi,))?,))?;
    let weak = on.call_method1("__and__", (magnitude.call_method1("__ge__", (lo,))?,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 8)?;
    let found = py.import("cv2")?.getattr("connectedComponents")?.call(
        (weak.call_method1("astype", (np.getattr("uint8")?,))?,),
        Some(&kwargs),
    )?;
    let labels = found.get_item(1)?;
    let keep = np
        .getattr("zeros")?
        .call1((found.get_item(0)?, np.getattr("bool_")?))?;
    keep.set_item(labels.get_item(&strong)?, true)?;
    keep.set_item(0, false)?;
    Ok((
        strong.unbind(),
        weak.unbind(),
        keep.get_item(labels)?.unbind(),
    ))
}
#[pyfunction]
pub fn boundary_local_contrast(
    py: Python<'_>,
    intensity: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let source = intensity.call_method1("astype", (np.getattr("float32")?,))?;
    let background = py
        .import("cv2")?
        .getattr("GaussianBlur")?
        .call1((&source, (0, 0), 6.))?;
    Ok(np
        .getattr("abs")?
        .call1((source.call_method1("__sub__", (background,))?,))?
        .unbind())
}
#[pyfunction]
pub fn boundary_substrate(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    cores: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let intensity = features
        .getattr("denoised")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let mag = features.getattr("magnitude")?;
    let dark = intensity.call_method1(
        "__le__",
        (np.getattr("percentile")?
            .call1((&intensity, 30.))?
            .extract::<f64>()?,),
    )?;
    let calm = mag.call_method1(
        "__le__",
        (np.getattr("percentile")?
            .call1((&mag, 35.))?
            .extract::<f64>()?,),
    )?;
    let away = py
        .import("cv2")?
        .getattr("dilate")?
        .call1((
            binary(py, cores)?,
            np.getattr("ones")?
                .call1(((15, 15), np.getattr("uint8")?))?,
        ))?
        .call_method1("__eq__", (0,))?;
    let seeds = np
        .getattr("where")?
        .call1((
            dark.call_method1("__and__", (calm,))?
                .call_method1("__and__", (away,))?,
            255,
            0,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("min_area", 32)?;
    kwargs.set_item("min_length", 8)?;
    Ok(py
        .import("contour.vision.metal_recovery.structural_watershed")?
        .getattr("_filter_short_components")?
        .call((seeds,), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn boundary_network(
    py: Python<'_>,
    features: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let structural = py.import("contour.vision.metal_recovery.structural_watershed")?;
    let magnitude = features
        .getattr("magnitude")?
        .call_method1("astype", (np.getattr("float32")?,))?;
    let orientation = features.getattr("structure_orientation")?;
    let along = orientation.call_method1("__add__", (std::f64::consts::PI * 0.5,))?;
    let nms = structural
        .getattr("_non_maximum_suppress")?
        .call1((&magnitude, &along))?;
    let collapsed = boundary_collapse(
        py,
        &nms,
        &magnitude,
        &orientation,
        config.getattr("collapse_parallel_offset_px")?.extract()?,
    )?
    .into_bound(py);
    let (strong, weak, hyst) = boundary_hysteresis(
        py,
        &collapsed,
        &magnitude,
        scalar(config, "hysteresis_high_percentile")?,
        scalar(config, "hysteresis_low_percentile")?,
    )?;
    let min_area = config.getattr("min_edge_area")?.extract::<i64>()?;
    let min_length = config.getattr("min_edge_length")?.extract::<i64>()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("min_area", min_area)?;
    kwargs.set_item("min_length", min_length)?;
    let cleaned = structural.getattr("_filter_short_components")?.call(
        (np.getattr("where")?
            .call1((hyst.into_bound(py), 255, 0))?
            .call_method1("astype", (np.getattr("uint8")?,))?,),
        Some(&kwargs),
    )?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("length_px", config.getattr("gap_link_px")?)?;
    let linked = structural
        .getattr("_link_along_orientation")?
        .call((cleaned, along), Some(&kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("min_area", 4.max(min_area.div_euclid(2)))?;
    kwargs.set_item("min_length", 3.max(min_length.div_euclid(2)))?;
    let barrier = structural
        .getattr("_filter_short_components")?
        .call((binary(py, &linked)?,), Some(&kwargs))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("magnitude", magnitude)?;
    kwargs.set_item("nms", binary(py, &nms)?)?;
    kwargs.set_item("nms_collapsed", binary(py, &collapsed)?)?;
    kwargs.set_item(
        "strong",
        binary(
            py,
            &np.getattr("where")?
                .call1((strong.into_bound(py), 255, 0))?,
        )?,
    )?;
    kwargs.set_item(
        "weak",
        binary(
            py,
            &np.getattr("where")?.call1((weak.into_bound(py), 255, 0))?,
        )?,
    )?;
    kwargs.set_item("linked", binary(py, &linked)?)?;
    kwargs.set_item("barrier", binary(py, &barrier)?)?;
    Ok(py
        .import("contour.vision.metal_recovery.boundary_regions")?
        .getattr("BarrierNetwork")?
        .call((), Some(&kwargs))?
        .unbind())
}
#[pyfunction]
pub fn boundary_u8(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let source = values.call_method1("astype", (np.getattr("float32")?,))?;
    let low = np
        .getattr("percentile")?
        .call1((&source, 1.))?
        .extract::<f64>()?;
    let high = np
        .getattr("percentile")?
        .call1((&source, 99.))?
        .extract::<f64>()?;
    let span = (high - low).max(1e-6);
    Ok(np
        .getattr("clip")?
        .call1((
            source
                .call_method1("__sub__", (low,))?
                .call_method1("__mul__", (255. / span,))?,
            0,
            255,
        ))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .unbind())
}
#[pyfunction]
pub fn boundary_region_overlay(py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let shape = ids.getattr("shape")?.extract::<Vec<usize>>()?;
    let mut out_shape = shape;
    out_shape.push(3);
    let color = np
        .getattr("zeros")?
        .call1((&out_shape, np.getattr("uint8")?))?;
    let positive = ids.call_method1("__gt__", (0,))?;
    if !np.getattr("any")?.call1((&positive,))?.is_truthy()? {
        return Ok(color.unbind());
    }
    let hue = ids
        .call_method1("astype", (np.getattr("int32")?,))?
        .call_method1("__mul__", (37,))?
        .call_method1("__mod__", (180,))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let hsv = np
        .getattr("zeros")?
        .call1((out_shape, np.getattr("uint8")?))?;
    let all = PySlice::full(py);
    hsv.set_item((&all, &all, 0), hue)?;
    for (channel, value) in [(1, 200), (2, 220)] {
        hsv.set_item(
            (&all, &all, channel),
            np.getattr("where")?
                .call1((&positive, value, 0))?
                .call_method1("astype", (np.getattr("uint8")?,))?,
        )?;
    }
    let cv = py.import("cv2")?;
    Ok(cv
        .getattr("cvtColor")?
        .call1((hsv, cv.getattr("COLOR_HSV2BGR")?))?
        .unbind())
}
#[pyfunction]
pub fn boundary_rasterize(
    py: Python<'_>,
    ids: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    ids.call_method0("max")?;
    let ids = buffer::<i32>(py, ids, "int32")?;
    let labels = buffer::<i32>(py, labels, "int32")?;
    let labels = labels.as_slice(py).unwrap();
    let mut values = Vec::with_capacity(ids.item_count());
    for id in ids.as_slice(py).unwrap() {
        let id = id.get();
        values.push(
            if id > 0 && labels.get(id as usize).is_some_and(|v| v.get() == 1) {
                255_u8
            } else {
                0
            },
        );
    }
    Ok(output(py, &values, ids.shape().to_vec(), "uint8")?.unbind())
}
#[pyfunction]
pub fn boundary_label_overlay(
    py: Python<'_>,
    ids: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    ids.call_method0("max")?;
    let ids = buffer::<i32>(py, ids, "int32")?;
    let labels = buffer::<i32>(py, labels, "int32")?;
    let labels = labels.as_slice(py).unwrap();
    let mut values = Vec::with_capacity(ids.item_count() * 3);
    for id in ids.as_slice(py).unwrap() {
        let id = id.get();
        let code = if id > 0 {
            labels.get(id as usize).map(|v| v.get()).unwrap_or(0)
        } else {
            0
        };
        values.extend_from_slice(match code {
            1 => &[36_u8, 36, 220],
            2 => &[180_u8, 90, 40],
            3 => &[160_u8, 160, 160],
            _ => &[0_u8, 0, 0],
        });
    }
    let mut shape = ids.shape().to_vec();
    shape.push(3);
    Ok(output(py, &values, shape, "uint8")?.unbind())
}
#[pyfunction]
pub fn boundary_debug(
    features: &Bound<'_, PyAny>,
    network: &Bound<'_, PyAny>,
    ids: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
    metal: &Bound<'_, PyAny>,
    cores: &Bound<'_, PyAny>,
    substrate: &Bound<'_, PyAny>,
) -> PyResult<Py<PyDict>> {
    let py = features.py();
    let out = PyDict::new(py);
    out.set_item(
        "metal_boundary_gradient_magnitude",
        boundary_u8(py, &network.getattr("magnitude")?)?.into_bound(py),
    )?;
    for field in [
        "nms",
        "nms_collapsed",
        "strong",
        "weak",
        "linked",
        "barrier",
    ] {
        out.set_item(format!("metal_boundary_{field}"), network.getattr(field)?)?;
    }
    out.set_item(
        "metal_boundary_region_ids",
        boundary_region_overlay(py, ids)?.into_bound(py),
    )?;
    out.set_item(
        "metal_boundary_region_labels",
        boundary_label_overlay(py, ids, labels)?.into_bound(py),
    )?;
    out.set_item("metal_boundary_metal_mask", metal)?;
    out.set_item("metal_boundary_core_anchors", cores)?;
    out.set_item("metal_boundary_substrate_seeds", substrate)?;
    out.set_item(
        "metal_boundary_denoised",
        features
            .getattr("denoised")?
            .call_method1("astype", (py.import("numpy")?.getattr("uint8")?,))?,
    )?;
    Ok(out.unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boundary_collapse, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_hysteresis, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_local_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_substrate, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_network, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_u8, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_region_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_rasterize, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_label_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_debug, m)?)?;
    Ok(())
}
