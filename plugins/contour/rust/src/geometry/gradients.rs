use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use std::collections::HashSet;
type Arrow = (f64, f64, f64, f64);
type ArrowSettings = (f64, f64, f64, f64, i64);
#[pyfunction]
fn gradient_peak(gx: &Bound<'_, PyAny>, gy: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x = PyBuffer::<f64>::get(gx)?;
    let y = PyBuffer::<f64>::get(gy)?;
    if x.shape() != y.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "gradient shapes must match",
        ));
    }
    let mut peak: f64 = 0.;
    for (&a, &b) in x.to_vec(gx.py())?.iter().zip(y.to_vec(gy.py())?.iter()) {
        let v = a * a + b * b;
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        peak = peak.max(v);
    }
    Ok(peak.sqrt())
}
fn grid(start: f64, stop: f64, step: f64) -> Vec<f64> {
    if step <= 1e-12 || stop <= start {
        return vec![];
    }
    let origin = 0.5 * step;
    let mut first = origin + ((start - origin) / step - 1e-12).ceil() * step;
    if first < start {
        first += step;
    }
    if first >= stop {
        return vec![];
    }
    // Match numpy.arange's actual floating-point increment.
    let increment = (first + step) - first;
    (0..((stop - first) / step).ceil() as usize)
        .map(|i| first + i as f64 * increment)
        .collect()
}
#[pyfunction]
#[pyo3(signature=(gx, gy, rect, settings, peak=None))]
fn gradient_arrows(
    gx: &Bound<'_, PyAny>,
    gy: &Bound<'_, PyAny>,
    rect: Arrow,
    settings: ArrowSettings,
    peak: Option<f64>,
) -> PyResult<Vec<Arrow>> {
    let x = PyBuffer::<f64>::get(gx)?;
    let y = PyBuffer::<f64>::get(gy)?;
    if x.shape() != y.shape() || x.item_count() == 0 {
        return Ok(vec![]);
    }
    let (h, w) = (x.shape()[0], x.shape()[1]);
    let x = x.to_vec(gx.py())?;
    let y = y.to_vec(gy.py())?;
    let (a, b, c, d) = rect;
    let (l, t, r, bot) = (
        a.min(c).max(0.),
        b.min(d).max(0.),
        a.max(c).min(w as f64),
        b.max(d).min(h as f64),
    );
    if r <= l || bot <= t {
        return Ok(vec![]);
    }
    let (scale, spacing, length, fraction, limit) = settings;
    if limit <= 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "max_arrows must be positive",
        ));
    }
    let mut step = spacing.max(1e-6) * scale.max(1e-12);
    let estimate = ((r - l) / step).ceil().max(1.) * ((bot - t) / step).ceil().max(1.);
    if estimate > limit as f64 {
        step *= (estimate / limit as f64).sqrt();
    }
    let length = length.max(0.) * scale.max(1e-12);
    if length <= 1e-12 {
        return Ok(vec![]);
    }
    let peak = match peak {
        Some(v) => v,
        None => gradient_peak(gx, gy)?,
    };
    if peak <= 1e-12 {
        return Ok(vec![]);
    }
    let threshold = (fraction * peak).powi(2);
    let mut seen = HashSet::new();
    let mut result = vec![];
    let xs = grid(l, r, step);
    for py in grid(t, bot, step) {
        for &px in &xs {
            let ix = (px.round_ties_even() as isize).clamp(0, w as isize - 1) as usize;
            let iy = (py.round_ties_even() as isize).clamp(0, h as isize - 1) as usize;
            let (dx, dy) = (x[iy * w + ix], y[iy * w + ix]);
            let sq = dx * dx + dy * dy;
            if sq >= threshold && seen.insert((ix, iy)) {
                let factor = length / sq.sqrt().max(1e-12);
                result.push((px, py, dx * factor, dy * factor));
            }
        }
    }
    if result.len() > limit as usize {
        let stride = result.len().div_ceil(limit as usize);
        result = result
            .into_iter()
            .step_by(stride)
            .take(limit as usize)
            .collect();
    }
    Ok(result)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gradient_surface, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_project, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_shade, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_prepare, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_stretch, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_faces, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_trace, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_integrate, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_peak, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_arrows, m)?)?;
    Ok(())
}
struct Field {
    values: Vec<f32>,
    rows: usize,
    cols: usize,
}
impl Field {
    fn read(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buffer = PyBuffer::<f32>::get(value)?;
        if buffer.dimensions() != 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "expected a two-dimensional field",
            ));
        }
        Ok(Self {
            rows: buffer.shape()[0],
            cols: buffer.shape()[1],
            values: buffer.to_vec(value.py())?,
        })
    }
    fn sample(&self, col: f64, row: f64) -> f64 {
        let c = col.floor();
        let r = row.floor();
        let c0 = (c as isize).clamp(0, self.cols as isize - 1) as usize;
        let r0 = (r as isize).clamp(0, self.rows as isize - 1) as usize;
        let c1 =
            ((c as isize + 1).min(self.cols as isize - 1)).rem_euclid(self.cols as isize) as usize;
        let r1 =
            ((r as isize + 1).min(self.rows as isize - 1)).rem_euclid(self.rows as isize) as usize;
        let (tc, tr) = (col - c, row - r);
        let v = |r, c| self.values[r * self.cols + c] as f64;
        (1. - tc) * (1. - tr) * v(r0, c0)
            + tc * (1. - tr) * v(r0, c1)
            + (1. - tc) * tr * v(r1, c0)
            + tc * tr * v(r1, c1)
    }
}
type Point3 = (f32, f32, f32);
#[pyfunction]
fn gradient_integrate(
    fields: Vec<Bound<'_, PyAny>>,
    start: (f64, f64),
    settings: (f64, f64),
) -> PyResult<Vec<Point3>> {
    let fields = fields
        .iter()
        .map(Field::read)
        .collect::<PyResult<Vec<_>>>()?;
    integrate(&fields, start, settings)
}
fn integrate(fields: &[Field], start: (f64, f64), settings: (f64, f64)) -> PyResult<Vec<Point3>> {
    if fields.len() != 5 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected five fields",
        ));
    }
    let (gx, gy, height, x, y) = (&fields[0], &fields[1], &fields[2], &fields[3], &fields[4]);
    if fields
        .iter()
        .any(|f| f.rows != height.rows || f.cols != height.cols)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "field shapes must match",
        ));
    }
    if height.rows == 0 || height.cols == 0 {
        return Ok(vec![]);
    }
    let xs = if height.cols > 1 {
        (x.values[1] - x.values[0]) as f64
    } else {
        1.
    };
    let ys = if height.rows > 1 {
        (y.values[height.cols] - y.values[0]) as f64
    } else {
        1.
    };
    let ds = 0.38 * xs.abs().max(ys.abs()).max(1e-6);
    let (mut col, mut row) = start;
    let (direction, min_mag) = settings;
    let mut points = vec![];
    for _ in 0..80 {
        if col < 0. || row < 0. || col > (height.cols - 1) as f64 || row > (height.rows - 1) as f64
        {
            break;
        }
        let (vx, vy) = (gx.sample(col, row), gy.sample(col, row));
        let speed = (vx * vx + vy * vy).sqrt();
        if speed < min_mag {
            break;
        }
        points.push((
            x.sample(col, row) as f32,
            y.sample(col, row) as f32,
            (height.sample(col, row) + 0.018) as f32,
        ));
        col += direction * (vx / speed) * (ds / xs.abs().max(1e-6));
        row += direction * (vy / speed) * (ds / ys.abs().max(1e-6));
    }
    Ok(points)
}

#[pyfunction]
fn gradient_trace(fields: Vec<Bound<'_, PyAny>>, count: usize) -> PyResult<Vec<Vec<Point3>>> {
    if fields.len() != 5 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected five fields",
        ));
    }
    let py = fields[0].py();
    let magnitude = py
        .import("cv2")?
        .call_method1("magnitude", (&fields[0], &fields[1]))?;
    let peak = magnitude.call_method0("max")?.extract::<f64>()?;
    if peak <= 1e-8 {
        return Ok(vec![]);
    }
    let mag = Field::read(&magnitude)?;
    let fields = fields
        .iter()
        .map(Field::read)
        .collect::<PyResult<Vec<_>>>()?;
    let threshold = 0.10 * peak;
    let seeds = (count as f64).sqrt().round_ties_even().max(3.) as usize;
    let rows = fields[2].rows;
    let cols = fields[2].cols;
    let np = py.import("numpy")?;
    let rs = np
        .call_method1("linspace", (1, rows as isize - 2, seeds))?
        .extract::<Vec<f64>>()?;
    let cs = np
        .call_method1("linspace", (1, cols as isize - 2, seeds))?
        .extract::<Vec<f64>>()?;
    let mut result = vec![];
    for row in rs {
        for &col in &cs {
            if (mag.values[row.round_ties_even() as usize * cols + col.round_ties_even() as usize]
                as f64)
                < threshold
            {
                continue;
            }
            let forward = integrate(&fields, (col, row), (1., threshold))?;
            let mut backward = integrate(&fields, (col, row), (-1., threshold))?;
            let merged = if !backward.is_empty() && !forward.is_empty() {
                backward.reverse();
                backward.extend_from_slice(&forward[1..]);
                backward
            } else {
                forward
            };
            if merged.len() >= 6 {
                result.push(merged);
            }
        }
    }
    Ok(result)
}
type SurfaceFaces = (Vec<[usize; 4]>, Vec<Point3>, Vec<[u16; 3]>);
#[pyfunction]
fn gradient_faces(fields: Vec<Bound<'_, PyAny>>, lut: &Bound<'_, PyAny>) -> PyResult<SurfaceFaces> {
    if fields.len() != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected four surface fields",
        ));
    }
    let fields = fields
        .iter()
        .map(Field::read)
        .collect::<PyResult<Vec<_>>>()?;
    let (x, y, z, h) = (&fields[0], &fields[1], &fields[2], &fields[3]);
    if fields.iter().any(|f| f.rows != z.rows || f.cols != z.cols) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "field shapes must match",
        ));
    }
    let colors = PyBuffer::<u8>::get(lut)?.to_vec(lut.py())?;
    if colors.len() != 768 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected 256 RGB colors",
        ));
    }
    let (mut faces, mut normals, mut shades) = (vec![], vec![], vec![]);
    for r in 0..z.rows.saturating_sub(1) {
        for c in 0..z.cols.saturating_sub(1) {
            let i = r * z.cols + c;
            let indices = [i, i + 1, i + z.cols + 1, i + z.cols];
            let a = [
                x.values[i + 1] - x.values[i],
                y.values[i + 1] - y.values[i],
                z.values[i + 1] - z.values[i],
            ];
            let b = [
                x.values[i + z.cols] - x.values[i],
                y.values[i + z.cols] - y.values[i],
                z.values[i + z.cols] - z.values[i],
            ];
            let normal = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let norm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                .sqrt()
                .max(1e-8);
            let height = indices.iter().map(|&k| h.values[k]).sum::<f32>() / 4.;
            let color = (height * 255.).round_ties_even().clamp(0., 255.) as usize * 3;
            faces.push(indices);
            normals.push((normal[0] / norm, normal[1] / norm, normal[2] / norm));
            shades.push([
                colors[color] as u16,
                colors[color + 1] as u16,
                colors[color + 2] as u16,
            ]);
        }
    }
    Ok((faces, normals, shades))
}
#[pyfunction]
fn gradient_stretch<'py>(height: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::types::PyDict;
    let py = height.py();
    let np = py.import("numpy")?;
    let values = np.call_method1("asarray", (height, np.getattr("float32")?))?;
    if values.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(values);
    }
    let finite = values.get_item(np.call_method1("isfinite", (&values,))?)?;
    if finite.getattr("size")?.extract::<usize>()? == 0 {
        return np.call_method1("zeros_like", (&values,));
    }
    let mut lo = np
        .call_method1("percentile", (&finite, 2.))?
        .extract::<f64>()?;
    let mut hi = np
        .call_method1("percentile", (&finite, 98.))?
        .extract::<f64>()?;
    if hi - lo <= 1e-6 {
        hi = finite.call_method0("max")?.extract()?;
        lo = finite.call_method0("min")?.extract()?;
    }
    if hi - lo <= 1e-6 {
        return np.call_method1("zeros_like", (&values,));
    }
    let scaled = values
        .call_method1("__sub__", (lo,))?
        .call_method1("__truediv__", (hi - lo,))?;
    let clipped = np.call_method1("clip", (scaled, 0., 1.))?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("float32")?)?;
    np.call_method("power", (clipped, 0.85), Some(&kw))
}
fn lowpass<'py>(
    values: &Bound<'py, PyAny>,
    shape: (usize, usize),
    sigma: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let py = values.py();
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let mut data = np.call_method1("ascontiguousarray", (values, np.getattr("float32")?))?;
    let (h, w): (usize, usize) = data.getattr("shape")?.extract()?;
    if h.min(w) >= 12 {
        let kernel = ((sigma * 6.).round_ties_even() as i64 | 1).max(3);
        data = cv.call_method1("GaussianBlur", (data, (kernel, kernel), sigma))?;
    }
    let kw = pyo3::types::PyDict::new(py);
    kw.set_item("interpolation", cv.getattr("INTER_AREA")?)?;
    let resized = cv.call_method("resize", (data, shape), Some(&kw))?;
    cv.call_method1("GaussianBlur", (resized, (5, 5), 1.15))
}
#[pyfunction]
fn gradient_prepare<'py>(
    gx: &Bound<'py, PyAny>,
    gy: &Bound<'py, PyAny>,
    intensity: &Bound<'py, PyAny>,
    height_mode: &str,
    max_side: i64,
    streamline_count: i64,
    lut: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    use pyo3::types::{PyDict, PyTuple};
    let py = gx.py();
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let f32type = np.getattr("float32")?;
    let gx = np.call_method1("asarray", (gx, &f32type))?;
    let gy = np.call_method1("asarray", (gy, &f32type))?;
    if gx.getattr("ndim")?.extract::<usize>()? != 2
        || !gx.getattr("shape")?.eq(gy.getattr("shape")?)?
        || gx.getattr("size")?.extract::<usize>()? == 0
    {
        let empty = np.call_method1("zeros", ((0, 0), &f32type))?;
        return PyTuple::new(
            py,
            [
                empty.clone(),
                empty.clone(),
                empty.clone(),
                empty.clone(),
                empty,
                PyTuple::empty(py).into_any(),
                np.call_method1("zeros", ((0, 4), np.getattr("int32")?))?,
                np.call_method1("zeros", ((0, 3), &f32type))?,
                np.call_method1("zeros", ((0, 3), np.getattr("uint8")?))?,
            ],
        );
    }
    let (rows, cols): (usize, usize) = gx.getattr("shape")?.extract()?;
    let scale = (max_side.max(8) as f64 / rows.max(cols).max(1) as f64).min(1.);
    let rows = (rows as f64 * scale).round_ties_even().max(8.) as usize;
    let cols = (cols as f64 * scale).round_ties_even().max(8.) as usize;
    let gx = lowpass(&gx, (cols, rows), 2.)?;
    let gy = lowpass(&gy, (cols, rows), 2.)?;
    let magnitude = cv.call_method1("magnitude", (&gx, &gy))?;
    let mut height = magnitude.clone();
    if height_mode == "intensity" && !intensity.is_none() {
        let mut source = np.call_method1("asarray", (intensity, &f32type))?;
        if source.getattr("ndim")?.extract::<usize>()? == 3 {
            let bgr = py
                .import("contour.graphics.gradient_field_3d")?
                .call_method1("ensure_bgr_uint8", (source,))?;
            source = cv
                .call_method1("cvtColor", (bgr, cv.getattr("COLOR_BGR2GRAY")?))?
                .call_method1("astype", (&f32type,))?;
        }
        if source.getattr("ndim")?.extract::<usize>()? == 2
            && source.getattr("size")?.extract::<usize>()? > 0
        {
            height = lowpass(&source, (cols, rows), 3.2)?;
        }
    }
    let height = gradient_stretch(&height)?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", &f32type)?;
    let xs = np.call_method("linspace", (-1., 1., cols), Some(&kw))?;
    let ys = np.call_method("linspace", (1., -1., rows), Some(&kw))?;
    let kw = PyDict::new(py);
    kw.set_item("indexing", "xy")?;
    let grids = np.call_method("meshgrid", (xs, ys), Some(&kw))?;
    let x = grids
        .get_item(0)?
        .call_method1("__mul__", ((cols as f64 / rows.max(1) as f64).max(1.),))?;
    let y = grids.get_item(1)?;
    let z = height.call_method1("__mul__", (0.38,))?;
    let (faces, normals, colors) =
        gradient_faces(vec![x.clone(), y.clone(), z.clone(), height], lut)?;
    let faces = np
        .call_method1("asarray", (faces, np.getattr("int32")?))?
        .call_method1("reshape", (-1, 4))?;
    let normals = np
        .call_method1("asarray", (normals, &f32type))?
        .call_method1("reshape", (-1, 3))?;
    let colors = np
        .call_method1("asarray", (colors, np.getattr("uint8")?))?
        .call_method1("reshape", (-1, 3))?;
    let mut lines = vec![];
    if streamline_count > 0 {
        for line in gradient_trace(
            vec![gx.clone(), gy.clone(), z.clone(), x.clone(), y.clone()],
            streamline_count.max(4) as usize,
        )? {
            lines.push(
                np.call_method1("asarray", (line, &f32type))?
                    .call_method1("reshape", (-1, 3))?,
            );
        }
    }
    PyTuple::new(
        py,
        [
            x,
            y,
            z,
            gx,
            gy,
            PyTuple::new(py, lines)?.into_any(),
            faces,
            normals,
            colors,
        ],
    )
}
type ProjectedGrid<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
#[pyfunction]
fn gradient_project<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    angles: (f64, f64),
) -> PyResult<ProjectedGrid<'py>> {
    let (az, el) = (angles.0.to_radians(), angles.1.to_radians());
    let (ca, sa, ce, se) = (az.cos(), az.sin(), el.cos(), el.sin());
    let xp = x
        .call_method1("__mul__", (ca,))?
        .call_method1("__sub__", (y.call_method1("__mul__", (sa,))?,))?;
    let yp = x
        .call_method1("__mul__", (sa,))?
        .call_method1("__add__", (y.call_method1("__mul__", (ca,))?,))?;
    let sy = yp
        .call_method1("__mul__", (se,))?
        .call_method1("__add__", (z.call_method1("__mul__", (ce,))?,))?;
    let depth = yp
        .call_method1("__mul__", (ce,))?
        .call_method1("__sub__", (z.call_method1("__mul__", (se,))?,))?;
    Ok((xp, sy, depth))
}
#[pyfunction]
fn gradient_shade<'py>(
    normals: &Bound<'py, PyAny>,
    angles: (f64, f64),
) -> PyResult<Bound<'py, PyAny>> {
    let py = normals.py();
    let np = py.import("numpy")?;
    let all = pyo3::types::PySlice::full(py);
    let (_, cam_z, _) = gradient_project(
        &normals.get_item((&all, 0))?,
        &normals.get_item((&all, 1))?,
        &normals.get_item((&all, 2))?,
        angles,
    )?;
    let shade = np
        .call_method1("abs", (cam_z,))?
        .call_method1("__mul__", (0.42,))?
        .call_method1("__add__", (0.58,))?;
    np.call_method1("clip", (shade, 0.45, 1.12))?
        .call_method1("astype", (np.getattr("float32")?,))
}
type PaintedSurface<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);
#[pyfunction]
fn gradient_surface<'py>(
    mapped: &Bound<'py, PyAny>,
    depth: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    normals: &Bound<'py, PyAny>,
    colors: &Bound<'py, PyAny>,
    angles: (f64, f64),
) -> PyResult<PaintedSurface<'py>> {
    let py = mapped.py();
    let np = py.import("numpy")?;
    let pts = mapped.call_method1("reshape", (-1, 2))?;
    let depths = depth
        .call_method1("reshape", (-1,))?
        .get_item(faces)?
        .call_method1("mean", (1,))?;
    let shade = gradient_shade(normals, angles)?.call_method1("reshape", (-1, 1))?;
    let lit = colors
        .call_method1("astype", (np.getattr("float32")?,))?
        .call_method1("__mul__", (shade,))?;
    let lit = np
        .call_method1("clip", (lit, 0, 255))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    let order = np.call_method1("argsort", (depths,))?;
    let polys = pts
        .get_item(faces)?
        .call_method1("astype", (np.getattr("int32")?,))?;
    Ok((polys.get_item(&order)?, lit.get_item(&order)?))
}
