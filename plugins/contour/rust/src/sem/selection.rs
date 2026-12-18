use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::collections::HashMap;

struct Limits {
    min: f64,
    max: Option<f64>,
}
impl Limits {
    fn read(config: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        Ok(Self {
            min: config.getattr(format!("min_{name}"))?.extract()?,
            max: config.getattr(format!("max_{name}"))?.extract()?,
        })
    }
    fn outside(&self, v: f64) -> bool {
        v < self.min || self.max.is_some_and(|m| v > m)
    }
}

#[pyfunction]
fn sem_perimeter(points: Vec<(f64, f64)>) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(&(x, y), &(u, v))| (u - x).hypot(v - y))
        .sum()
}

#[pyfunction]
#[pyo3(signature=(items,shape,config,mask=None))]
fn sem_select<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyList>,
    shape: (i64, i64),
    config: &Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let (rows, cols) = shape;
    let area = Limits::read(config, "area")?;
    let perimeter = Limits::read(config, "perimeter")?;
    let width = Limits::read(config, "bbox_width")?;
    let height = Limits::read(config, "bbox_height")?;
    let aspect = Limits::read(config, "aspect_ratio")?;
    let depth = Limits::read(config, "hierarchy_depth")?;
    let hierarchy = config.getattr("preserve_hierarchy")?.is_truthy()?;
    let exclude = config.getattr("exclude_border_touching")?.is_truthy()?;
    let inner = config.getattr("min_inner_hole_area")?.extract::<f64>()?;
    let ratio = config
        .getattr("max_hole_area_ratio")?
        .extract::<Option<f64>>()?;
    let min_width = config.getattr("min_polygon_width_px")?.extract::<f64>()?;
    let mut areas = HashMap::<i64, f64>::new();
    if ratio.is_some() {
        for p in items.iter() {
            areas.insert(p.getattr("id")?.extract()?, p.getattr("area")?.extract()?);
        }
    }
    let keep = PyList::empty(py);
    let replace = py.import("dataclasses")?.getattr("replace")?;
    let kw = PyDict::new(py);
    kw.set_item("score", 1.)?;
    kw.set_item("source_strategy", "sem_filled_mask")?;
    let np = py.import("numpy")?;
    for p in items.iter() {
        let hole = p.getattr("is_hole")?.is_truthy()?;
        let size = p.getattr("area")?.extract::<f64>()?;
        if area.outside(size) || (hole && (!hierarchy || size < inner)) {
            continue;
        }
        let (x, y, w, h) = p.getattr("bbox_xywh")?.extract::<(i64, i64, i64, i64)>()?;
        if width.outside(w as f64)
            || height.outside(h as f64)
            || aspect.outside(w as f64 / h.max(1) as f64)
        {
            continue;
        }
        if exclude
            && (x <= 0 || y <= 0 || x.saturating_add(w) >= cols || y.saturating_add(h) >= rows)
        {
            continue;
        }
        if depth.outside(p.getattr("depth")?.extract()?) {
            continue;
        }
        if let (true, Some(max), Some(parent)) = (
            hole,
            ratio,
            p.getattr("parent_id")?.extract::<Option<i64>>()?,
        ) {
            if areas
                .get(&parent)
                .is_some_and(|&base| base > 0. && size / base > max)
            {
                continue;
            }
        }
        let points = p.getattr("points")?;
        if perimeter.outside(sem_perimeter(points.extract()?)) {
            continue;
        }
        if min_width > 0. && points.len()? >= 3 {
            let source = mask.ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "Width measurement requires the segmentation mask",
                )
            })?;
            let coords = np
                .call_method1("rint", (points,))?
                .call_method1("astype", (np.getattr("int32")?,))?
                .call_method1("reshape", (-1, 1, 2))?;
            let (estimated, _) = crate::vector::width::vector_width(py, source, &coords, 20.)?;
            if estimated < min_width {
                continue;
            }
        }
        keep.append(replace.call((p,), Some(&kw))?)?;
    }
    Ok(keep)
}

#[pyfunction]
fn sem_remap<'py>(py: Python<'py>, items: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyList>> {
    let mut ids = HashMap::<i64, usize>::new();
    for (i, p) in items.iter().enumerate() {
        ids.insert(p.getattr("id")?.extract()?, i + 1);
    }
    let out = PyList::empty(py);
    let replace = py.import("dataclasses")?.getattr("replace")?;
    let kw = PyDict::new(py);
    for (i, p) in items.iter().enumerate() {
        let parent = p.getattr("parent_id")?.extract::<Option<i64>>()?;
        kw.set_item("id", i + 1)?;
        kw.set_item("parent_id", parent.and_then(|id| ids.get(&id)))?;
        out.append(replace.call((p,), Some(&kw))?)?;
    }
    Ok(out)
}

#[pyfunction]
fn sem_box<'py>(
    py: Python<'py>,
    component: &Bound<'py, PyAny>,
    rotated: bool,
    box_type: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("is_hole", false)?;
    kw.set_item("parent_id", py.None())?;
    kw.set_item("depth", 0)?;
    let points = component.getattr("points")?;
    let strategy = component.getattr("source_strategy")?.extract::<String>()?;
    if rotated && points.len()? >= 3 {
        let np = py.import("numpy")?;
        let cv = py.import("cv2")?;
        let coords = np
            .call_method1("asarray", (points, np.getattr("float32")?))?
            .call_method1("reshape", (-1, 1, 2))?;
        let rect = cv.call_method1("minAreaRect", (coords,))?;
        let ((cx, cy), (w, h), angle) = rect.extract::<((f64, f64), (f64, f64), f64)>()?;
        let corners = cv.call_method1("boxPoints", (rect,))?;
        let raw = corners.call_method0("tolist")?.extract::<Vec<[f64; 2]>>()?;
        let points: Vec<_> = raw
            .into_iter()
            .map(|[x, y]| (x.round_ties_even() as i64, y.round_ties_even() as i64))
            .collect();
        kw.set_item("points", points)?;
        kw.set_item("area", w.max(1.) * h.max(1.))?;
        kw.set_item("bbox_xywh", cv.call_method1("boundingRect", (corners,))?)?;
        kw.set_item("rotated_box", box_type.call1((cx, cy, w, h, angle))?)?;
        kw.set_item("source_strategy", format!("{strategy}:rbox"))?;
    } else {
        let (x, y, w, h) = component
            .getattr("bbox_xywh")?
            .extract::<(f64, f64, f64, f64)>()?;
        let right = x + w.max(1.);
        let bottom = y + h.max(1.);
        kw.set_item(
            "points",
            vec![(x, y), (right, y), (right, bottom), (x, bottom)],
        )?;
        kw.set_item("area", w * h)?;
        kw.set_item("source_strategy", format!("{strategy}:box"))?;
    }
    py.import("dataclasses")?
        .call_method("replace", (component,), Some(&kw))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sem_perimeter, m)?)?;
    m.add_function(wrap_pyfunction!(sem_select, m)?)?;
    m.add_function(wrap_pyfunction!(sem_remap, m)?)?;
    m.add_function(wrap_pyfunction!(sem_box, m)?)
}
