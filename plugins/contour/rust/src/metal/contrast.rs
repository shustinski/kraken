//! Source contrast is measured on local polygon fills. Keep the raster ROI
//! local and use exact integer histograms in place of gathering pixel arrays.
use super::{Ring, Shape};
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyList, PySlice},
};
use std::collections::{HashMap, HashSet};

pub(super) struct Histogram {
    bins: [usize; 256],
    size: usize,
}
impl Histogram {
    pub(super) fn new() -> Self {
        Self {
            bins: [0; 256],
            size: 0,
        }
    }
    pub(super) fn add(&mut self, value: u8) {
        self.bins[value as usize] += 1;
        self.size += 1;
    }
    pub(super) fn quantile(&self, p: f64) -> Option<f64> {
        if self.size == 0 {
            return None;
        }
        let rank = (self.size - 1) as f64 * p;
        let mut sum = 0;
        let mut lo = None;
        for (i, &n) in self.bins.iter().enumerate() {
            sum += n;
            if sum > rank.floor() as usize && lo.is_none() {
                lo = Some(i);
            }
            if sum > rank.ceil() as usize {
                let a = lo? as f64;
                let b = i as f64;
                let f = rank.fract();
                return Some(if f < 0.5 {
                    a + (b - a) * f
                } else {
                    b - (b - a) * (1. - f)
                });
            }
        }
        None
    }
}

fn data<'py>(np: &Bound<'py, PyModule>, image: &Bound<'py, PyAny>) -> PyResult<PyBuffer<u8>> {
    PyBuffer::<u8>::get(&np.call_method1("ascontiguousarray", (image,))?)
}
fn slice<'a>(
    py: Python<'a>,
    buf: &'a PyBuffer<u8>,
) -> PyResult<&'a [pyo3::buffer::ReadOnlyCell<u8>]> {
    buf.as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Invalid image buffer"))
}
fn crop<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    x: i32,
    y: i32,
    right: i32,
    bottom: i32,
) -> PyResult<Bound<'py, PyAny>> {
    image.get_item((
        PySlice::new(py, y as isize, bottom as isize + 1, 1),
        PySlice::new(py, x as isize, right as isize + 1, 1),
    ))
}

#[pyfunction]
fn interior_median<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    polygon: &Bound<'py, PyAny>,
    excluded: Vec<Bound<'py, PyAny>>,
) -> PyResult<Option<f64>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (h, w) = image.getattr("shape")?.extract::<Shape>()?;
    let coords = polygon.getattr("points")?.extract::<Vec<(f32, f32)>>()?;
    if coords.len() < 3 {
        return Ok(None);
    }
    let (mut x, mut y, mut right, mut bottom) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for &(a, b) in &coords {
        x = x.min(a.floor() as i32);
        y = y.min(b.floor() as i32);
        right = right.max(a.ceil() as i32);
        bottom = bottom.max(b.ceil() as i32);
    }
    x = x.max(0);
    y = y.max(0);
    right = right.min(w as i32 - 1);
    bottom = bottom.min(h as i32 - 1);
    if right < x || bottom < y {
        return Ok(None);
    }
    let mask = np.call_method1(
        "zeros",
        ((bottom - y + 1, right - x + 1), np.getattr("uint8")?),
    )?;
    let fill = |points: Vec<(f32, f32)>, value: u8| -> PyResult<()> {
        if points.len() >= 3 {
            let local: Vec<(i32, i32)> = points
                .into_iter()
                .map(|(a, b)| {
                    (
                        ((a - x as f32).round_ties_even() as i32),
                        ((b - y as f32).round_ties_even() as i32),
                    )
                })
                .collect();
            let pts = np.call_method1("asarray", (local, np.getattr("int32")?))?;
            cv.call_method1("fillPoly", (&mask, vec![pts], value))?;
        }
        Ok(())
    };
    fill(coords, 255)?;
    for hole in excluded {
        fill(hole.getattr("points")?.extract()?, 0)?;
    }
    let local = data(&np, &crop(py, image, x, y, right, bottom)?)?;
    let region = PyBuffer::<u8>::get(&mask)?;
    let mut hist = Histogram::new();
    for (v, m) in slice(py, &local)?.iter().zip(slice(py, &region)?) {
        if m.get() > 0 {
            hist.add(v.get());
        }
    }
    Ok(hist.quantile(0.5))
}

#[pyfunction]
fn contrast_holes<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyList>,
    image: &Bound<'py, PyAny>,
    min_contrast: f64,
    fraction: f64,
) -> PyResult<Bound<'py, PyList>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let threshold = cv
        .call_method1("threshold", (image, 0, 255, cv.getattr("THRESH_OTSU")?))?
        .get_item(0)?
        .extract::<f64>()?;
    let source = data(&np, image)?;
    let mut low = Histogram::new();
    let mut high = Histogram::new();
    for v in slice(py, &source)? {
        if v.get() as f64 <= threshold {
            low.add(v.get());
        } else {
            high.add(v.get());
        }
    }
    let (Some(a), Some(b)) = (low.quantile(0.5), high.quantile(0.5)) else {
        return Ok(polygons.clone());
    };
    if b <= a {
        return Ok(polygons.clone());
    }
    let contrast = min_contrast.max(0.).max((b - a) * fraction.clamp(0., 1.));
    let mut holes = HashMap::<i64, Vec<Bound<'py, PyAny>>>::new();
    let mut by_id = HashMap::new();
    let mut islands = HashSet::new();
    for p in polygons.iter() {
        let id = p.getattr("id")?.extract::<i64>()?;
        if let Some(parent) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
            if p.getattr("is_hole")?.is_truthy()? {
                holes.entry(parent).or_default().push(p.clone());
            } else {
                islands.insert(parent);
            }
        }
        by_id.insert(id, p);
    }
    let mut medians = HashMap::new();
    let result = PyList::empty(py);
    for p in polygons.iter() {
        if !p.getattr("is_hole")?.is_truthy()? {
            result.append(p)?;
            continue;
        }
        let Some(parent_id) = p.getattr("parent_id")?.extract::<Option<i64>>()? else {
            continue;
        };
        let Some(parent) = by_id.get(&parent_id) else {
            continue;
        };
        if parent.getattr("is_hole")?.is_truthy()? {
            continue;
        }
        if islands.contains(&p.getattr("id")?.extract::<i64>()?) {
            result.append(p)?;
            continue;
        }
        let parent_value = match medians.entry(parent_id) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => *e.insert(interior_median(
                py,
                image,
                parent,
                holes.remove(&parent_id).unwrap_or_default(),
            )?),
        };
        if let (Some(outer), Some(inner)) =
            (parent_value, interior_median(py, image, &p, Vec::new())?)
        {
            if inner <= threshold && outer - inner >= contrast {
                result.append(p)?;
            }
        }
    }
    Ok(result)
}

#[pyfunction]
#[pyo3(signature=(polygons, image, minimum, rim, fraction))]
fn contrast_conductors<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyList>,
    image: &Bound<'py, PyAny>,
    minimum: f64,
    rim: Option<f64>,
    fraction: Option<f64>,
) -> PyResult<Bound<'py, PyList>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let (h, w) = image.getattr("shape")?.extract::<Shape>()?;
    let limit = fraction.unwrap_or(1.).clamp(1e-6, 1.);
    let required = rim.unwrap_or(0.).max(0.);
    let mut holes = HashMap::<i64, Vec<Ring>>::new();
    for p in polygons.iter() {
        if p.getattr("is_hole")?.is_truthy()? {
            if let Some(parent) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
                holes.entry(parent).or_default().push(Ring::read(&p)?);
            }
        }
    }
    let mut keep = HashSet::new();
    let wide = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (21, 21)),
    )?;
    let narrow = np.call_method1("ones", ((3, 3), np.getattr("uint8")?))?;
    for p in polygons.iter() {
        if p.getattr("is_hole")?.is_truthy()? {
            continue;
        }
        let ring = Ring::read(&p)?;
        if ring.points.is_empty() {
            return Err(PyValueError::new_err("Empty conductor ring"));
        }
        let (mut x, mut y, mut right, mut bottom) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &(a, b) in &ring.points {
            x = x.min(a);
            y = y.min(b);
            right = right.max(a);
            bottom = bottom.max(b);
        }
        x = x.saturating_sub(10).max(0);
        y = y.saturating_sub(10).max(0);
        right = right.saturating_add(10).min(w as i32 - 1);
        bottom = bottom.saturating_add(10).min(h as i32 - 1);
        if right < x || bottom < y {
            return Err(PyValueError::new_err(
                "Conductor is outside the source image",
            ));
        }
        let region = crop(py, image, x, y, right, bottom)?;
        let filled = np.call_method1("zeros", (region.getattr("shape")?, np.getattr("uint8")?))?;
        ring.fill(&cv, &np, &filled, (x, y), 255)?;
        let interior = if let Some(family) = holes.get(&ring.id) {
            let target = filled.call_method0("copy")?;
            for hole in family {
                hole.fill(&cv, &np, &target, (x, y), 0)?;
            }
            target
        } else {
            filled.clone()
        };
        let outside = cv.call_method1("dilate", (&filled, &wide))?;
        let source = data(&np, &region)?;
        let filled_buf = PyBuffer::<u8>::get(&filled)?;
        let inner_buf = PyBuffer::<u8>::get(&interior)?;
        let dilated_buf = PyBuffer::<u8>::get(&outside)?;
        let src = slice(py, &source)?;
        let all = slice(py, &filled_buf)?;
        let inside = slice(py, &inner_buf)?;
        let outer = slice(py, &dilated_buf)?;
        let mut inner_hist = Histogram::new();
        let mut outer_hist = Histogram::new();
        for (i, v) in src.iter().enumerate() {
            if inside[i].get() > 0 {
                inner_hist.add(v.get());
            }
            if all[i].get() == 0 && outer[i].get() > 0 {
                outer_hist.add(v.get());
            }
        }
        let (Some(a), Some(b)) = (inner_hist.quantile(0.5), outer_hist.quantile(0.5)) else {
            keep.insert(ring.id);
            continue;
        };
        let contrast = a - b;
        let area = inner_hist.size as f64 / (h * w).max(1) as f64;
        if contrast >= minimum
            && (contrast >= 2. * minimum || (fraction.is_some() && area >= limit))
        {
            keep.insert(ring.id);
            continue;
        }
        if rim.is_none() {
            continue;
        }
        let erode = PyBuffer::<u8>::get(&cv.call_method1("erode", (&interior, &narrow))?)?;
        let near = PyBuffer::<u8>::get(&cv.call_method1("dilate", (&filled, &narrow))?)?;
        let eroded = slice(py, &erode)?;
        let grown = slice(py, &near)?;
        let mut edges = Histogram::new();
        let mut neighbors = Histogram::new();
        for (i, v) in src.iter().enumerate() {
            if inside[i].get() > 0 && eroded[i].get() == 0 {
                edges.add(v.get());
            }
            if all[i].get() == 0 && grown[i].get() > 0 {
                neighbors.add(v.get());
            }
        }
        let rim_contrast = match (edges.quantile(0.9), neighbors.quantile(0.5)) {
            (Some(a), Some(b)) => a - b,
            _ => 0.,
        };
        let accept = if contrast >= minimum {
            rim_contrast >= required
        } else {
            fraction.is_some()
                && ((area >= 6. * limit
                    && contrast >= 0.75 * minimum
                    && rim_contrast >= 0.75 * required)
                    || (area >= 50. * limit && rim_contrast >= (2. / 3.) * required))
        };
        if accept {
            keep.insert(ring.id);
        }
    }
    let result = PyList::empty(py);
    for p in polygons.iter() {
        let field = if p.getattr("is_hole")?.is_truthy()? {
            "parent_id"
        } else {
            "id"
        };
        if p.getattr(field)?
            .extract::<Option<i64>>()?
            .is_some_and(|id| keep.contains(&id))
        {
            result.append(p)?;
        }
    }
    Ok(result)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(interior_median, m)?)?;
    m.add_function(wrap_pyfunction!(contrast_holes, m)?)?;
    m.add_function(wrap_pyfunction!(contrast_conductors, m)?)
}
