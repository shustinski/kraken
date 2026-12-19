pub(super) type BrightStage1Responses<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
pub(super) type BrightStage1Masks<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
pub(super) type BrightStage1AreaLimits = (f64, f64);
pub(super) type BrightRawPeakPeak = (f64, f64, f64);
pub(super) type BrightRawPeakAreaLimits = (f64, f64);
use super::filters::*;
use super::numeric::*;
use super::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

#[pyclass(module = "contour._native.backend", name = "BrightCenterDistanceIndex")]
pub struct CenterDistanceIndex {
    buckets: HashMap<(i64, i64), Vec<Point>>,
    cell: f64,
    distance: f64,
}
#[pymethods]
impl CenterDistanceIndex {
    #[new]
    pub fn new(distance: f64) -> Self {
        let distance = distance.max(0.);
        Self {
            buckets: HashMap::new(),
            cell: distance.max(1.),
            distance,
        }
    }
    pub fn is_close(&self, py: Python<'_>, cx: f64, cy: f64) -> PyResult<bool> {
        if self.distance <= 0. {
            return Ok(false);
        }
        let ix = (cx / self.cell).floor() as i64;
        let iy = (cy / self.cell).floor() as i64;
        let hypot = py.import("numpy")?.getattr("hypot")?;
        for dx in [-1, 0, 1] {
            for dy in [-1, 0, 1] {
                if let Some(points) = self.buckets.get(&(ix + dx, iy + dy)) {
                    for &(x, y) in points {
                        if hypot.call1((cx - x, cy - y))?.extract::<f64>()? < self.distance {
                            return Ok(true);
                        }
                    }
                }
            }
        }
        Ok(false)
    }
    pub fn add(&mut self, cx: f64, cy: f64) {
        self.buckets
            .entry((
                (cx / self.cell).floor() as i64,
                (cy / self.cell).floor() as i64,
            ))
            .or_default()
            .push((cx, cy));
    }
}
#[pyfunction]
pub fn bright_maxima(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    support: &Bound<'_, PyAny>,
) -> PyResult<Vec<(f64, f64, f64)>> {
    if size(response)? == 0 {
        return Ok(vec![]);
    }
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let work = response.call_method1("astype", (np.getattr("float32")?,))?;
    work.set_item(support.call_method1("__eq__", (0,))?, 0.)?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_RECT")?, (3, 3)))?;
    let dil = cv.getattr("dilate")?.call1((&work, kernel))?;
    let maxima = work
        .call_method1("__ge__", (dil,))?
        .call_method1("__and__", (work.call_method1("__gt__", (0,))?,))?
        .call_method1("__and__", (support.call_method1("__gt__", (0,))?,))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    if cv
        .getattr("countNonZero")?
        .call1((&maxima,))?
        .extract::<i64>()?
        == 0
    {
        return Ok(vec![]);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 8)?;
    let components = cv
        .getattr("connectedComponentsWithStats")?
        .call((maxima,), Some(&kwargs))?;
    let labels = components.get_item(1)?;
    let stats = components.get_item(2)?;
    let mut points = Vec::new();
    for label in 1..components.get_item(0)?.extract::<i64>()? {
        let stat = stats.get_item(label)?;
        let x = stat.get_item(0)?.extract::<i64>()?;
        let y = stat.get_item(1)?.extract::<i64>()?;
        let w = stat.get_item(2)?.extract::<i64>()?;
        let h = stat.get_item(3)?.extract::<i64>()?;
        if stat.get_item(4)?.extract::<i64>()? <= 0 {
            continue;
        }
        let patch = roi(py, &work, x, y, x + w, y + h)?;
        let region = roi(py, &labels, x, y, x + w, y + h)?.call_method1("__eq__", (label,))?;
        let peak = np
            .getattr("max")?
            .call1((patch.get_item(&region)?,))?
            .extract::<f64>()?;
        let coordinates = np
            .getattr("nonzero")?
            .call1((region.call_method1("__and__", (patch.call_method1("__eq__", (peak,))?,))?,))?;
        points.push((
            x as f64
                + np.getattr("mean")?
                    .call1((coordinates.get_item(1)?,))?
                    .extract::<f64>()?,
            y as f64
                + np.getattr("mean")?
                    .call1((coordinates.get_item(0)?,))?
                    .extract::<f64>()?,
            peak,
        ));
    }
    points.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    Ok(points)
}
#[pyfunction]
pub fn bright_raw_nms(
    py: Python<'_>,
    raws: &Bound<'_, PyAny>,
    distance: f64,
) -> PyResult<Py<PyAny>> {
    if raws.len()? == 0 || distance <= 0. {
        return Ok(raws.clone().unbind());
    }
    let mut ranked = raws
        .try_iter()?
        .map(|r| {
            let r = r?;
            Ok((bright_raw_rank(&r)?, r))
        })
        .collect::<PyResult<Vec<_>>>()?;
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut index = CenterDistanceIndex::new(distance);
    let out = PyList::empty(py);
    for (_, r) in ranked {
        let (x, y) = r.getattr("center")?.extract::<Point>()?;
        if index.is_close(py, x, y)? {
            continue;
        }
        out.append(r)?;
        index.add(x, y);
    }
    Ok(out.into_any().unbind())
}
#[pyfunction]
pub fn bright_suppress(
    py: Python<'_>,
    detections: &Bound<'_, PyAny>,
    distance: i64,
) -> PyResult<Py<PyAny>> {
    let mut input = detections.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut kept = Vec::new();
    if distance <= 0 || input.is_empty() {
        kept = input;
    } else {
        let mut ranked = Vec::new();
        for d in input.drain(..) {
            ranked.push((
                (
                    number(&d, "isolation_score")?,
                    bright_quality(&d)?,
                    number(&d, "final_score")?,
                ),
                d,
            ));
        }
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut index = CenterDistanceIndex::new(distance as f64);
        for (_, d) in ranked {
            let (x, y) = d.getattr("center")?.extract::<Point>()?;
            if index.is_close(py, x, y)? {
                continue;
            }
            kept.push(d);
            index.add(x, y);
        }
    }
    let mut sorted = kept
        .into_iter()
        .map(|d| {
            let (x, y) = d.getattr("center")?.extract::<Point>()?;
            Ok(((y, x), d))
        })
        .collect::<PyResult<Vec<_>>>()?;
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(PyList::new(py, sorted.into_iter().map(|(_, d)| d))?
        .into_any()
        .unbind())
}
#[pyfunction]
pub fn bright_gate(value: f64, cfg: &Bound<'_, PyAny>) -> PyResult<bool> {
    let bright = cfg.getattr("bright_range_enabled")?.is_truthy()?;
    let dark = cfg.getattr("dark_range_enabled")?.is_truthy()?;
    Ok(if bright || dark {
        (bright
            && number(cfg, "bright_range_min")? <= value
            && value <= number(cfg, "bright_range_max")?)
            || (dark
                && number(cfg, "dark_range_min")? <= value
                && value <= number(cfg, "dark_range_max")?)
    } else {
        value >= number(cfg, "bright_center_min_score")? * 0.999
    })
}
fn formatted(py: Python<'_>, value: &Bound<'_, PyAny>, spec: &str) -> PyResult<String> {
    py.import("builtins")?
        .getattr("format")?
        .call1((value, spec))?
        .extract()
}
#[pyfunction]
pub fn bright_gate_reason(py: Python<'_>, value: f64, cfg: &Bound<'_, PyAny>) -> PyResult<String> {
    let value = value.into_pyobject(py)?;
    let bright = cfg.getattr("bright_range_enabled")?.is_truthy()?;
    let dark = cfg.getattr("dark_range_enabled")?.is_truthy()?;
    if bright || dark {
        let mut parts = Vec::new();
        if bright {
            parts.push(format!(
                "bright={}-{}",
                formatted(py, &cfg.getattr("bright_range_min")?, ".0f")?,
                formatted(py, &cfg.getattr("bright_range_max")?, ".0f")?
            ));
        }
        if dark {
            parts.push(format!(
                "dark={}-{}",
                formatted(py, &cfg.getattr("dark_range_min")?, ".0f")?,
                formatted(py, &cfg.getattr("dark_range_max")?, ".0f")?
            ));
        }
        Ok(format!(
            "brightness_out_of_range (raw={}, {})",
            formatted(py, value.as_any(), ".1f")?,
            parts.join("; ")
        ))
    } else {
        Ok(format!(
            "low_center (raw={} min={})",
            formatted(py, value.as_any(), ".1f")?,
            cfg.getattr("bright_center_min_score")?.str()?.to_str()?
        ))
    }
}
#[pyfunction]
pub fn bright_contours(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    _minimum: f64,
    maximum: f64,
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let contours = cv
        .getattr("findContours")?
        .call1((
            mask,
            cv.getattr("RETR_EXTERNAL")?,
            cv.getattr("CHAIN_APPROX_SIMPLE")?,
        ))?
        .get_item(0)?;
    let out = PyList::empty(py);
    for c in contours.try_iter()? {
        let c = c?;
        let area = cv.getattr("contourArea")?.call1((&c,))?.extract::<f64>()?;
        if area > maximum * 1.2 || area < 2. {
            continue;
        }
        out.append((c, "contour"))?;
    }
    Ok(out.into_any().unbind())
}
#[pyfunction]
pub fn bright_contour_center(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    x: i64,
    y: i64,
    w: i64,
    h: i64,
) -> PyResult<Point> {
    let moments = py.import("cv2")?.getattr("moments")?.call1((contour,))?;
    let mass = moments.call_method1("get", ("m00", 0.))?.extract::<f64>()?;
    if mass.abs() > 1e-6 {
        Ok((
            moments.get_item("m10")?.extract::<f64>()? / mass,
            moments.get_item("m01")?.extract::<f64>()? / mass,
        ))
    } else {
        Ok((x as f64 + w as f64 * 0.5, y as f64 + h as f64 * 0.5))
    }
}
#[pyfunction]
pub fn bright_raw_contour(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    tophat: &Bound<'_, PyAny>,
    dog: &Bound<'_, PyAny>,
    tag: &str,
    pi: f64,
) -> PyResult<Py<PyAny>> {
    let cv = py.import("cv2")?;
    let area = cv
        .getattr("contourArea")?
        .call1((contour,))?
        .extract::<f64>()?;
    let perimeter = cv
        .getattr("arcLength")?
        .call1((contour, true))?
        .extract::<f64>()?;
    if perimeter <= 1e-6 || area <= 1. {
        return Ok(py.None());
    }
    let circularity = 4. * pi * area / (perimeter * perimeter);
    let (x, y, w, h) = cv
        .getattr("boundingRect")?
        .call1((contour,))?
        .extract::<Bbox>()?;
    let center = bright_contour_center(py, contour, x, y, w, h)?;
    let a = bright_disk_f32(py, tophat, center, ((w + h) as f64 * 0.2).max(1.))?;
    let b = bright_disk_f32(py, dog, center, ((w + h) as f64 * 0.2).max(1.))?;
    let prelim = a.max(b) * (circularity * 1.2).clamp(0.2, 1.);
    let kwargs = PyDict::new(py);
    kwargs.set_item("center", center)?;
    kwargs.set_item("contour", contour)?;
    kwargs.set_item("bbox", (x, y, w, h))?;
    kwargs.set_item("area", area)?;
    kwargs.set_item("circularity", circularity)?;
    kwargs.set_item("aspect", w as f64 / h.max(1) as f64)?;
    kwargs.set_item("prelim", prelim)?;
    kwargs.set_item("source", tag)?;
    Ok(kind(py, "_RawStage1")?.call((), Some(&kwargs))?.unbind())
}
#[pyfunction]
pub fn bright_raw_peak(
    py: Python<'_>,
    peak: BrightRawPeakPeak,
    _response: &Bound<'_, PyAny>,
    label: &str,
    cfg: &Bound<'_, PyAny>,
    area_limits: BrightRawPeakAreaLimits,
    pi: f64,
) -> PyResult<Py<PyAny>> {
    let (cx, cy, value) = peak;
    let (minimum, maximum) = area_limits;
    let d = (number(cfg, "diameter_min")? + number(cfg, "diameter_max")?) * 0.5;
    let r = (d * 0.5).max(1.);
    let side = d.round_ties_even().max(2.) as i64;
    let x = cx.round_ties_even() as i64 - side / 2;
    let y = cy.round_ties_even() as i64 - side / 2;
    let area = pi * r * r;
    if !(minimum * 0.5 <= area && area <= maximum * 1.2) {
        return Ok(py.None());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("center", (cx, cy))?;
    kwargs.set_item("contour", py.None())?;
    kwargs.set_item("bbox", (x, y, side, side))?;
    kwargs.set_item("area", area)?;
    kwargs.set_item("circularity", 1.)?;
    kwargs.set_item("aspect", 1.)?;
    kwargs.set_item("prelim", value)?;
    kwargs.set_item("source", label)?;
    Ok(kind(py, "_RawStage1")?.call((), Some(&kwargs))?.unbind())
}
#[pyfunction]
pub fn bright_geometry_center(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<Point> {
    let contour = raw.getattr("contour")?;
    if contour.is_none() {
        return raw.getattr("center")?.extract();
    }
    let (x, y, w, h) = raw.getattr("bbox")?.extract::<Bbox>()?;
    let bbox = (
        x as f64 + 0.5 * (w - 1).max(0) as f64,
        y as f64 + 0.5 * (h - 1).max(0) as f64,
    );
    let cv = py.import("cv2")?;
    let rect = cv
        .getattr("minAreaRect")?
        .call1((&contour,))?
        .get_item(0)?
        .extract::<Point>()?;
    let circle = cv
        .getattr("minEnclosingCircle")?
        .call1((contour,))?
        .get_item(0)?
        .extract::<Point>()?;
    let median = py.import("numpy")?.getattr("median")?;
    Ok((
        median.call1((vec![bbox.0, rect.0, circle.0],))?.extract()?,
        median.call1((vec![bbox.1, rect.1, circle.1],))?.extract()?,
    ))
}
#[pyfunction]
pub fn bright_refine(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    center: Point,
    diameter: f64,
) -> PyResult<Point> {
    let (h, w) = hw(data)?;
    let radius = (diameter * 0.6).round_ties_even().max(2.) as i64;
    let cx = center.0.round_ties_even() as i64;
    let cy = center.1.round_ties_even() as i64;
    let x0 = (cx - radius).max(0);
    let y0 = (cy - radius).max(0);
    let x1 = w.min(cx + radius + 1);
    let y1 = h.min(cy + radius + 1);
    if x1 - x0 < 2 || y1 - y0 < 2 {
        return Ok(center);
    }
    let patch = roi(py, data, x0, y0, x1, y1)?;
    let weights = patch.call_method1("__sub__", (patch.call_method0("min")?.extract::<f64>()?,))?;
    let peak = weights.call_method0("max")?.extract::<f64>()?;
    if peak <= 1e-6 {
        return Ok(center);
    }
    let np = py.import("numpy")?;
    let weights = np.getattr("where")?.call1((
        weights.call_method1("__ge__", (peak * 0.5,))?,
        &weights,
        0.,
    ))?;
    let total = weights.call_method0("sum")?.extract::<f64>()?;
    if total <= 1e-6 {
        return Ok(center);
    }
    let xs = np
        .getattr("arange")?
        .call1((x0, x1))?
        .call_method1("reshape", (1, -1))?;
    let ys = np
        .getattr("arange")?
        .call1((y0, y1))?
        .call_method1("reshape", (-1, 1))?;
    let x = weights
        .call_method1("__mul__", (xs,))?
        .call_method0("sum")?
        .call_method1("__truediv__", (total,))?
        .extract::<f64>()?;
    let y = weights
        .call_method1("__mul__", (ys,))?
        .call_method0("sum")?
        .call_method1("__truediv__", (total,))?
        .extract::<f64>()?;
    Ok(
        if (x - center.0).powi(2) + (y - center.1).powi(2) > (radius * radius) as f64 {
            center
        } else {
            (x, y)
        },
    )
}
#[pyfunction]
pub fn bright_fixed_bbox(center: Point, diameter: f64, shape: Vec<i64>) -> Bbox {
    let side = diameter.round_ties_even().max(1.) as i64;
    let mut x = (center.0 - side as f64 / 2.).round_ties_even() as i64;
    let mut y = (center.1 - side as f64 / 2.).round_ties_even() as i64;
    if shape.len() >= 2 {
        x = x.clamp(0, (shape[1] - side).max(0));
        y = y.clamp(0, (shape[0] - side).max(0));
    }
    (x, y, side, side)
}
#[pyfunction]
pub fn bright_stage1(
    py: Python<'_>,
    responses: BrightStage1Responses<'_>,
    masks: BrightStage1Masks<'_>,
    cfg: &Bound<'_, PyAny>,
    area_limits: BrightStage1AreaLimits,
) -> PyResult<Py<PyAny>> {
    let (gray, tophat, dog, matched) = responses;
    let gray = &gray;
    let tophat = &tophat;
    let dog = &dog;
    let matched = &matched;
    let (tophat_mask, dog_mask, matched_mask, via_mask) = masks;
    let tophat_mask = &tophat_mask;
    let dog_mask = &dog_mask;
    let matched_mask = &matched_mask;
    let via_mask = &via_mask;
    let (minimum, maximum) = area_limits;
    let out = PyList::empty(py);
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let topf = tophat.call_method("astype", (np.getattr("float32")?,), Some(&kwargs))?;
    let dogf = dog.call_method("astype", (np.getattr("float32")?,), Some(&kwargs))?;
    let pi = std::f64::consts::PI;
    for (x, y, v) in bright_maxima(py, matched, matched_mask)? {
        let r = bright_raw_peak(
            py,
            (x, y, v),
            matched,
            "matched_peak",
            cfg,
            (minimum, maximum),
            pi,
        )?
        .into_bound(py);
        if !r.is_none() {
            out.append(r)?;
        }
    }
    for pair in bright_contours(py, via_mask, minimum, maximum)?
        .into_bound(py)
        .try_iter()?
    {
        let pair = pair?;
        let r = bright_raw_contour(
            py,
            &pair.get_item(0)?,
            &topf,
            &dogf,
            pair.get_item(1)?.extract::<String>()?.as_str(),
            pi,
        )?
        .into_bound(py);
        if !r.is_none() {
            out.append(r)?;
        }
    }
    let gray_mask = bright_percentile(py, gray, 95.)?.into_bound(py);
    for (name, mask, response) in [
        ("tophat_peak", tophat_mask, tophat),
        ("dog_peak", dog_mask, dog),
        ("gray_peak", &gray_mask, gray),
    ] {
        for (x, y, v) in bright_maxima(py, response, mask)? {
            let r = bright_raw_peak(py, (x, y, v), response, name, cfg, (minimum, maximum), pi)?
                .into_bound(py);
            if !r.is_none() {
                out.append(r)?;
            }
        }
    }
    Ok(out.into_any().unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CenterDistanceIndex>()?;
    m.add_function(wrap_pyfunction!(bright_maxima, m)?)?;
    m.add_function(wrap_pyfunction!(bright_raw_nms, m)?)?;
    m.add_function(wrap_pyfunction!(bright_suppress, m)?)?;
    m.add_function(wrap_pyfunction!(bright_gate, m)?)?;
    m.add_function(wrap_pyfunction!(bright_gate_reason, m)?)?;
    m.add_function(wrap_pyfunction!(bright_contours, m)?)?;
    m.add_function(wrap_pyfunction!(bright_contour_center, m)?)?;
    m.add_function(wrap_pyfunction!(bright_raw_contour, m)?)?;
    m.add_function(wrap_pyfunction!(bright_raw_peak, m)?)?;
    m.add_function(wrap_pyfunction!(bright_geometry_center, m)?)?;
    m.add_function(wrap_pyfunction!(bright_refine, m)?)?;
    m.add_function(wrap_pyfunction!(bright_fixed_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(bright_stage1, m)?)?;
    Ok(())
}
