use super::matching::vector_fixed_via;
use super::Point;
use pyo3::prelude::*;
use pyo3::types::PyDict;
pub type Bbox = (i64, i64, i64, i64);
pub fn number(o: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    o.getattr(name)?.extract()
}
pub fn exceeds(o: &Bound<'_, PyAny>, name: &str, v: f64) -> PyResult<bool> {
    let a = o.getattr(name)?;
    Ok(!a.is_none() && v > a.extract::<f64>()?)
}
#[pyfunction]
pub fn vector_depth(
    index: usize,
    hierarchy: &Bound<'_, PyAny>,
    cache: &Bound<'_, PyDict>,
) -> PyResult<usize> {
    let mut path = Vec::new();
    let mut current = index;
    let mut depth = loop {
        if let Some(value) = cache.get_item(current)? {
            break value.extract::<usize>()?;
        }
        let parent = hierarchy.get_item(current)?.get_item(3)?.extract::<i64>()?;
        if parent == -1 {
            cache.set_item(current, 0)?;
            break 0;
        }
        path.push(current);
        current = parent as usize;
    };
    for i in path.into_iter().rev() {
        depth += 1;
        cache.set_item(i, depth)?;
    }
    Ok(depth)
}
#[pyfunction]
pub fn vector_raw(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    index: usize,
    chain: i32,
    dense: &Bound<'_, PyAny>,
    use_dense: bool,
    aligned: bool,
) -> PyResult<Py<PyAny>> {
    if !use_dense || chain != 2 || dense.is_none() || dense.len()? == 0 {
        return Ok(contour.clone().unbind());
    }
    if aligned && index < dense.len()? {
        let c = dense.get_item(index)?;
        if !c.is_none() && c.len()? >= 3 {
            return Ok(c.unbind());
        }
    }
    super::matching::vector_match_dense(py, contour, index, dense)
}
pub(super) struct MinimumSize {
    pub area: f64,
    pub inner: f64,
    pub perimeter: f64,
    pub width: f64,
    pub height: f64,
}
impl MinimumSize {
    pub fn read(config: &Bound<'_, PyAny>, has_holes: bool) -> PyResult<Self> {
        Ok(Self {
            area: number(config, "min_area")?,
            inner: if has_holes {
                number(config, "min_inner_hole_area")?
            } else {
                0.
            },
            perimeter: number(config, "min_perimeter")?,
            width: number(config, "min_bbox_width")?,
            height: number(config, "min_bbox_height")?,
        })
    }
    pub fn rejects(
        &self,
        cv: &Bound<'_, PyModule>,
        contour: &Bound<'_, PyAny>,
        hole: bool,
    ) -> PyResult<bool> {
        let min_area = if hole {
            self.area.max(0.).max(self.inner)
        } else {
            self.area.max(0.)
        };
        if min_area > 0. {
            let hull = cv.getattr("convexHull")?.call1((contour,))?;
            let upper = cv
                .getattr("contourArea")?
                .call1((&hull,))?
                .extract::<f64>()?
                .abs()
                + cv.getattr("arcLength")?
                    .call1((hull, true))?
                    .extract::<f64>()?
                + 4.;
            if upper < min_area {
                return Ok(true);
            }
        }
        let min_perimeter = self.perimeter;
        if min_perimeter > 0.
            && cv
                .getattr("arcLength")?
                .call1((contour, true))?
                .extract::<f64>()?
                * 1.5
                + 4.
                < min_perimeter
        {
            return Ok(true);
        }
        let mw = self.width;
        let mh = self.height;
        if mw > 0. || mh > 0. {
            let (_, _, w, h) = cv
                .getattr("boundingRect")?
                .call1((contour,))?
                .extract::<Bbox>()?;
            if ((w + 2) as f64) < mw || ((h + 2) as f64) < mh {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
#[pyfunction]
pub fn vector_cannot_pass(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
    hole: bool,
) -> PyResult<bool> {
    MinimumSize::read(config, hole)?.rejects(&py.import("cv2")?, contour, hole)
}
#[pyfunction]
pub fn vector_box_points(b: Bbox) -> Vec<Point> {
    let (x, y, w, h) = b;
    vec![
        (x as f64, y as f64),
        ((x + w.max(1)) as f64, y as f64),
        ((x + w.max(1)) as f64, (y + h.max(1)) as f64),
        (x as f64, (y + h.max(1)) as f64),
    ]
}
#[pyfunction]
pub fn vector_overlap(a: Bbox, b: Bbox) -> bool {
    a.0 < b.0 + b.2 && a.0 + a.2 > b.0 && a.1 < b.1 + b.3 && a.1 + a.3 > b.1
}
#[pyfunction]
pub fn vector_center_inside(a: Bbox, b: Bbox) -> bool {
    let x = a.0 as f64 + a.2 as f64 / 2.;
    let y = a.1 as f64 + a.3 as f64 / 2.;
    b.0 as f64 <= x && x <= (b.0 + b.2) as f64 && b.1 as f64 <= y && y <= (b.1 + b.3) as f64
}
#[pyfunction]
pub fn vector_centered(b: Bbox, w: i64, h: i64) -> Bbox {
    (
        (b.0 as f64 + b.2 as f64 / 2. - w as f64 / 2.).round_ties_even() as i64,
        (b.1 as f64 + b.3 as f64 / 2. - h as f64 / 2.).round_ties_even() as i64,
        w.max(1),
        h.max(1),
    )
}
#[pyfunction]
pub fn vector_size_matches(actual: i64, target: i64) -> bool {
    (actual - target).abs() <= 2.max((target as f64 * 0.25).round_ties_even() as i64)
}
#[pyfunction]
pub fn vector_aspect_matches(w: i64, h: i64, tw: i64, th: i64) -> bool {
    let target = tw as f64 / th.max(1) as f64;
    ((w as f64 / h.max(1) as f64) - target).abs() / target.max(1e-6) <= 0.15
}
#[pyfunction]
pub fn vector_via_size(w: i64, h: i64, config: &Bound<'_, PyAny>) -> PyResult<bool> {
    if config.getattr("via_size_mode")?.extract::<String>()? == "fixed" {
        let widths = config.getattr("fixed_via_widths")?.extract::<Vec<i64>>()?;
        let heights = config.getattr("fixed_via_heights")?.extract::<Vec<i64>>()?;
        if !widths.is_empty() || !heights.is_empty() {
            return Ok(vector_fixed_via((0, 0, w, h), widths, heights).is_some());
        }
    }
    Ok(w as f64 >= number(config, "min_via_width")?
        && !exceeds(config, "max_via_width", w as f64)?
        && h as f64 >= number(config, "min_via_height")?
        && !exceeds(config, "max_via_height", h as f64)?)
}
#[pyfunction]
pub fn vector_roundness(
    py: Python<'_>,
    contour: &Bound<'_, PyAny>,
    w: i64,
    h: i64,
) -> PyResult<f64> {
    let cv = py.import("cv2")?;
    let a = cv
        .getattr("contourArea")?
        .call1((contour,))?
        .extract::<f64>()?
        .abs();
    let p = cv
        .getattr("arcLength")?
        .call1((contour, true))?
        .extract::<f64>()?;
    if a <= 0. || p <= 0. {
        return Ok(0.);
    }
    Ok((100. * (4. * std::f64::consts::PI * a / (p * p).max(1e-6)))
        .min(100. * w.min(h) as f64 / w.max(h).max(1) as f64)
        .clamp(0., 100.))
}
#[pyfunction]
pub fn vector_nearest(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let delta = points.call_method1("__sub__", (target,))?;
    let squares = delta.call_method1("__mul__", (&delta,))?;
    let np = py.import("numpy")?;
    let distances = np.getattr("sum")?.call1((squares, 1))?;
    np.getattr("argmin")?.call1((distances,))?.extract()
}
#[pyfunction]
pub fn vector_coords_equal(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}
#[pyfunction]
pub fn vector_epsilon(
    py: Python<'_>,
    raw: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let mut e = number(config, "epsilon")?;
    if config.getattr("epsilon_relative")?.is_truthy()? {
        e *= py
            .import("cv2")?
            .getattr("arcLength")?
            .call1((raw, true))?
            .extract::<f64>()?;
    }
    Ok(e.max(0.))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_depth, m)?)?;
    m.add_function(wrap_pyfunction!(vector_raw, m)?)?;
    m.add_function(wrap_pyfunction!(vector_cannot_pass, m)?)?;
    m.add_function(wrap_pyfunction!(vector_box_points, m)?)?;
    m.add_function(wrap_pyfunction!(vector_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(vector_center_inside, m)?)?;
    m.add_function(wrap_pyfunction!(vector_centered, m)?)?;
    m.add_function(wrap_pyfunction!(vector_size_matches, m)?)?;
    m.add_function(wrap_pyfunction!(vector_aspect_matches, m)?)?;
    m.add_function(wrap_pyfunction!(vector_via_size, m)?)?;
    m.add_function(wrap_pyfunction!(vector_roundness, m)?)?;
    m.add_function(wrap_pyfunction!(vector_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(vector_coords_equal, m)?)?;
    m.add_function(wrap_pyfunction!(vector_epsilon, m)?)?;
    Ok(())
}
