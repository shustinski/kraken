mod automatic;
mod contrast;
mod refinement;
pub(crate) mod segmentation;
mod visuals;
use crate::image::component_area;
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyList, PySlice},
};
use std::collections::{HashMap, HashSet};

type Shape = (usize, usize);
type Pair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

/// Avoid indexing an array by the largest external instance identifier.
/// Dense labels use a compact table, sparse ones are bounded by pixel count.
#[pyfunction]
fn filter_instances<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    minimum: i64,
) -> PyResult<Pair<'py>> {
    let np = py.import("numpy")?;
    let data = np.call_method1("ascontiguousarray", (labels, np.getattr("int32")?))?;
    let shape = data.getattr("shape")?.extract::<Shape>()?;
    let buffer = PyBuffer::<i32>::get(&data)?;
    let ids = buffer
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid label array"))?;
    let mask = np.call_method1("zeros", (shape, np.getattr("uint8")?))?;
    let max = ids.iter().map(|id| id.get()).max().unwrap_or(0);
    if max <= 0 {
        return Ok((data, mask));
    }
    let mut table = vec![0usize; (max as usize).min(ids.len().min(65535)) + 1];
    let mut extra = HashMap::<usize, usize>::new();
    for cell in ids {
        let id = cell.get().max(0) as usize;
        if let Some(n) = table.get_mut(id) {
            *n += 1;
        } else {
            *extra.entry(id).or_default() += 1;
        }
    }
    let filtered = np.call_method1("zeros", (shape, np.getattr("int32")?))?;
    let outbuf = PyBuffer::<i32>::get(&filtered)?;
    let maskbuf = PyBuffer::<u8>::get(&mask)?;
    let out = outbuf
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid output labels"))?;
    let foreground = maskbuf
        .as_mut_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid output mask"))?;
    for (i, cell) in ids.iter().enumerate() {
        let id = cell.get().max(0) as usize;
        if id != 0
            && table
                .get(id)
                .or_else(|| extra.get(&id))
                .is_some_and(|&v| v >= minimum.max(1) as usize)
        {
            out[i].set(id as i32);
            foreground[i].set(255);
        }
    }
    Ok((filtered, mask))
}

#[pyfunction]
fn otsu_mask<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    offset: f64,
    dark: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let mode = cv
        .getattr(if dark {
            "THRESH_BINARY_INV"
        } else {
            "THRESH_BINARY"
        })?
        .extract::<i32>()?;
    let first = cv.call_method1(
        "threshold",
        (
            image,
            0,
            255,
            mode | cv.getattr("THRESH_OTSU")?.extract::<i32>()?,
        ),
    )?;
    if offset.abs() <= 0.05 {
        return first.get_item(1);
    }
    let t = (first.get_item(0)?.extract::<f64>()? + offset)
        .round_ties_even()
        .clamp(1., 254.);
    cv.call_method1("threshold", (image, t, 255, mode))?
        .get_item(1)
}

pub(crate) fn morphology<'py>(
    cv: &Bound<'py, PyModule>,
    image: &Bound<'py, PyAny>,
    radius: i64,
    op: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if radius <= 0 {
        return Ok(image.clone());
    }
    let d = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| PyValueError::new_err("Invalid morphology radius"))?;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
    )?;
    cv.call_method1("morphologyEx", (image, cv.getattr(op)?, kernel))
}

#[pyfunction]
pub(crate) fn repair_mask<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyAny>,
    close: i64,
    max_hole_area: i64,
    open: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let closed = morphology(&cv, raw, close, "MORPH_CLOSE")?;
    let mut mask = np
        .call_method1("greater", (&closed, 0))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))?;
    let count = cv
        .call_method1("countNonZero", (&mask,))?
        .extract::<usize>()?;
    let (h, w) = mask.getattr("shape")?.extract::<Shape>()?;
    if count > 0 && count < h * w {
        let inv = cv.call_method1("bitwise_not", (&mask,))?;
        let flood = inv.call_method0("copy")?;
        let border = np.call_method1("zeros", ((h + 2, w + 2), np.getattr("uint8")?))?;
        cv.call_method1("floodFill", (&flood, border, (0, 0), 255))?;
        let holes = cv.call_method1("subtract", (inv, flood))?;
        if cv.call_method1("countNonZero", (&holes,))?.is_truthy()? {
            let large = component_area(py, &holes, max_hole_area as f64 + 1., 0.)?;
            mask = cv.call_method1("subtract", (mask, large))?;
        }
    }
    morphology(&cv, &mask, open, "MORPH_OPEN")
}

struct Ring {
    id: i64,
    area: f64,
    points: Vec<(i32, i32)>,
}
impl Ring {
    fn read(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let coords: Vec<(f64, f64)> = obj.getattr("points")?.extract()?;
        Ok(Self {
            id: obj.getattr("id")?.extract()?,
            area: obj.getattr("area")?.extract::<f64>()?.abs(),
            points: coords
                .into_iter()
                .map(|(x, y)| (x as i32, y as i32))
                .collect(),
        })
    }
    fn fill(
        &self,
        cv: &Bound<'_, PyModule>,
        np: &Bound<'_, PyModule>,
        target: &Bound<'_, PyAny>,
        origin: (i32, i32),
        color: u8,
    ) -> PyResult<()> {
        if self.points.len() >= 3 {
            let coords: Vec<_> = self
                .points
                .iter()
                .map(|(x, y)| (x.wrapping_sub(origin.0), y.wrapping_sub(origin.1)))
                .collect();
            let pts = np.call_method1("asarray", (coords, np.getattr("int32")?))?;
            cv.call_method1("fillPoly", (target, vec![pts], color))?;
        }
        Ok(())
    }
}

#[pyfunction]
fn metal_raster<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyAny>,
    shape: Shape,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let mut holes = HashMap::<i64, Vec<Ring>>::new();
    let mut outer = Vec::new();
    for p in polygons.try_iter()? {
        let p = p?;
        if p.getattr("is_hole")?.is_truthy()? {
            if let Some(parent) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
                holes.entry(parent).or_default().push(Ring::read(&p)?);
            }
        } else {
            outer.push(Ring::read(&p)?);
        }
    }
    outer.sort_by(|a, b| b.area.total_cmp(&a.area));
    let mask = np.call_method1("zeros", (shape, np.getattr("uint8")?))?;
    for ring in outer {
        if ring.points.len() < 3 {
            continue;
        }
        let (mut x0, mut y0) = (i32::MAX, i32::MAX);
        let (mut x1, mut y1) = (i32::MIN, i32::MIN);
        for &(x, y) in &ring.points {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        x0 = x0.max(0);
        y0 = y0.max(0);
        x1 = x1.min(shape.1 as i32 - 1);
        y1 = y1.min(shape.0 as i32 - 1);
        if x1 < x0 || y1 < y0 {
            continue;
        }
        let region =
            np.call_method1("zeros", ((y1 - y0 + 1, x1 - x0 + 1), np.getattr("uint8")?))?;
        ring.fill(&cv, &np, &region, (x0, y0), 255)?;
        if let Some(family) = holes.get(&ring.id) {
            for hole in family {
                hole.fill(&cv, &np, &region, (x0, y0), 0)?;
            }
        }
        let target = mask.get_item((
            PySlice::new(py, y0 as isize, y1 as isize + 1, 1),
            PySlice::new(py, x0 as isize, x1 as isize + 1, 1),
        ))?;
        cv.call_method1("bitwise_or", (&target, region, &target))?;
    }
    Ok(mask)
}

#[pyfunction]
fn accept_metal<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    shape: Shape,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let min_len = config.getattr("min_length_px")?.extract::<f64>()?;
    let max_width = config
        .getattr("max_width_px")?
        .extract::<Option<f64>>()?
        .unwrap_or(0.);
    let border = config.getattr("border_mode")?;
    let mode = if border.is_truthy()? {
        border.str()?.to_str()?.trim().to_lowercase()
    } else {
        "mark".to_owned()
    };
    let mut kept = Vec::new();
    let mut parents = HashSet::<i64>::new();
    for obj in polygons.try_iter()? {
        let p = obj?;
        let hole = p.getattr("is_hole")?.is_truthy()?;
        let mut category = "conductor";
        if !hole {
            let (_, _, w, h) = p.getattr("bbox")?.extract::<(f64, f64, f64, f64)>()?;
            if (min_len > 0. && w.max(h) < min_len) || (max_width > 0. && w.min(h) > max_width) {
                continue;
            }
            let points: Vec<(f64, f64)> = p.getattr("points")?.extract()?;
            if points.iter().any(|&(x, y)| {
                x <= 1. || y <= 1. || x >= shape.1 as f64 - 2. || y >= shape.0 as f64 - 2.
            }) {
                if mode == "ignore" {
                    continue;
                }
                if mode == "mark" {
                    category = "metal_border";
                }
            }
            parents.insert(p.getattr("id")?.extract()?);
        }
        let cloned = p.call_method0("clone")?;
        cloned.setattr("category", category)?;
        kept.push((cloned, hole));
    }
    let accepted = PyList::empty(py);
    let mut ids = HashMap::<i64, usize>::new();
    for (p, hole) in kept {
        if hole
            && !p
                .getattr("parent_id")?
                .extract::<Option<i64>>()?
                .is_some_and(|id| parents.contains(&id))
        {
            continue;
        }
        accepted.append(&p)?;
        ids.insert(p.getattr("id")?.extract()?, accepted.len());
    }
    let border = PyList::empty(py);
    let record = py
        .import("contour.vision.metal_recovery.detector_parts.contour_extraction_settings_metal")?
        .getattr("MetalPolygonRecord")?;
    for p in accepted.iter() {
        p.setattr("id", ids[&p.getattr("id")?.extract::<i64>()?])?;
        if let Some(parent) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
            if let Some(new) = ids.get(&parent) {
                p.setattr("parent_id", new)?;
            }
        }
        if p.getattr("category")?.eq("metal_border")? {
            border.append(record.call1((
                p.call_method0("clone")?,
                p.getattr("area")?,
                p.getattr("perimeter")?,
                true,
            ))?)?;
        }
    }
    Ok((accepted, border))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    visuals::register(m)?;
    segmentation::register(m)?;
    contrast::register(m)?;
    automatic::register(m)?;
    refinement::register(m)?;
    m.add_function(wrap_pyfunction!(filter_instances, m)?)?;
    m.add_function(wrap_pyfunction!(otsu_mask, m)?)?;
    m.add_function(wrap_pyfunction!(repair_mask, m)?)?;
    m.add_function(wrap_pyfunction!(metal_raster, m)?)?;
    m.add_function(wrap_pyfunction!(accept_metal, m)?)
}
