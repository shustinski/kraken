type FragmentMeasurements = ((f64, f64), f64, f64, f64);
use super::cast;
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice, PyTuple},
};
fn n(o: &Bound<'_, PyAny>, k: &str) -> PyResult<f64> {
    o.getattr(k)?.extract()
}
fn integer(o: &Bound<'_, PyAny>, k: &str) -> PyResult<i64> {
    o.getattr(k)?.extract()
}
#[pyfunction]
fn structural_principal<'py>(
    py: Python<'py>,
    roi: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let indices = np.call_method1("nonzero", (roi,))?;
    let rows = indices.get_item(0)?;
    let cols = indices.get_item(1)?;
    let size = rows.getattr("size")?.extract::<usize>()?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("int32")?)?;
    if size == 0 {
        return np.call_method("zeros", ((0, 2),), Some(&kw));
    }
    if size == 1 {
        return np.call_method(
            "array",
            (vec![(
                rows.get_item(0)?.extract::<i64>()?,
                cols.get_item(0)?.extract::<i64>()?,
            )],),
            Some(&kw),
        );
    }
    let coords = np.call_method1(
        "column_stack",
        ((cast(&np, &cols, "float32")?, cast(&np, &rows, "float32")?),),
    )?;
    let mean_kw = PyDict::new(py);
    mean_kw.set_item("axis", 0)?;
    mean_kw.set_item("keepdims", true)?;
    let centered = np.call_method1(
        "subtract",
        (&coords, coords.call_method("mean", (), Some(&mean_kw))?),
    )?;
    let gram = np.call_method1("matmul", (centered.getattr("T")?, &centered))?;
    let vectors = np
        .getattr("linalg")?
        .call_method1("eigh", (gram,))?
        .get_item(1)?;
    let axis = vectors.get_item((PySlice::new(py, 0, isize::MAX, 1), -1))?;
    let projection = np.call_method1("matmul", (centered, axis))?;
    let a = np
        .call_method1("argmin", (&projection,))?
        .extract::<usize>()?;
    let b = np
        .call_method1("argmax", (&projection,))?
        .extract::<usize>()?;
    np.call_method(
        "array",
        (vec![
            (
                rows.get_item(a)?.extract::<i64>()?,
                cols.get_item(a)?.extract::<i64>()?,
            ),
            (
                rows.get_item(b)?.extract::<i64>()?,
                cols.get_item(b)?.extract::<i64>()?,
            ),
        ],),
        Some(&kw),
    )
}
#[pyfunction]
fn structural_tangent(
    py: Python<'_>,
    evidence: &Bound<'_, PyAny>,
    row: i64,
    col: i64,
    centroid_row: f64,
    centroid_col: f64,
) -> PyResult<(f64, f64)> {
    let np = py.import("numpy")?;
    let o = evidence.getattr("ridge_orientation")?;
    let h = o.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = o.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let patch = o.get_item((
        PySlice::new(py, (row - 2).max(0) as isize, h.min(row + 3) as isize, 1),
        PySlice::new(py, (col - 2).max(0) as isize, w.min(col + 3) as isize, 1),
    ))?;
    let angle = if patch.getattr("size")?.extract::<usize>()? > 0 {
        np.call_method1("median", (patch,))?.extract::<f64>()?
    } else {
        0.
    };
    let mut x = np.call_method1("cos", (angle,))?.extract::<f64>()?;
    let mut y = np.call_method1("sin", (angle,))?.extract::<f64>()?;
    if x * (col as f64 - centroid_col) + y * (row as f64 - centroid_row) < 0. {
        x = -x;
        y = -y;
    }
    let norm = np
        .call_method1("hypot", (x, y))?
        .extract::<f64>()?
        .max(1e-6);
    Ok((y / norm, x / norm))
}
#[pyfunction]
fn structural_endpoints<'py>(
    py: Python<'py>,
    id: i64,
    roi: &Bound<'py, PyAny>,
    origin: (i64, i64),
    neighbors: &Bound<'py, PyAny>,
    evidence: &Bound<'py, PyAny>,
    measurements: FragmentMeasurements,
) -> PyResult<Bound<'py, PyTuple>> {
    let (centroid, width, intensity, ridge) = measurements;
    let np = py.import("numpy")?;
    let mut ends = np.call_method1(
        "argwhere",
        (np.call_method1(
            "logical_and",
            (roi, np.call_method1("less_equal", (neighbors, 1))?),
        )?,),
    )?;
    let count = ends.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    if count > 2 {
        ends = super::consolidation::structural_farthest(py, &ends)?;
    }
    if count < 2 {
        ends = structural_principal(py, roi)?;
    }
    let cls = py
        .import("contour.vision.metal_recovery.marker_consolidation_parts.ridge_link")?
        .getattr("_Endpoint")?;
    let mut out = Vec::new();
    for (index, p) in ends.try_iter()?.take(2).enumerate() {
        let p = p?;
        let row = origin.0 + p.get_item(0)?.extract::<i64>()?;
        let col = origin.1 + p.get_item(1)?.extract::<i64>()?;
        let (ty, tx) = structural_tangent(py, evidence, row, col, centroid.0, centroid.1)?;
        out.push(cls.call1((id, index, row, col, ty, tx, width, intensity, ridge))?);
    }
    PyTuple::new(py, out)
}
#[pyfunction]
pub(super) fn structural_extract_fragments<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    count: i64,
    stats: &Bound<'py, PyAny>,
    centroids: &Bound<'py, PyAny>,
    evidence: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let binary = cast(&np, &np.call_method1("greater", (labels, 0))?, "uint8")?;
    let kernel = py
        .import("contour.vision.metal_recovery.marker_consolidation_parts.module_state")?
        .getattr("_NEIGHBOR_KERNEL")?;
    let neighbors = cv.call_method1(
        "filter2D",
        (
            cast(&np, &binary, "float32")?,
            cv.getattr("CV_32F")?,
            cast(&np, &kernel, "float32")?,
        ),
    )?;
    let h = labels.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = labels.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let cls = py
        .import("contour.vision.metal_recovery.marker_consolidation_parts.ridge_link")?
        .getattr("_Fragment")?;
    let mut out = Vec::new();
    for id in 1..=count {
        let x = stats.get_item((id, 0))?.extract::<i64>()?;
        let y = stats.get_item((id, 1))?.extract::<i64>()?;
        let width = stats.get_item((id, 2))?.extract::<i64>()?;
        let height = stats.get_item((id, 3))?.extract::<i64>()?;
        let area = stats.get_item((id, 4))?.extract::<i64>()?;
        let y0 = (y - 1).max(0);
        let x0 = (x - 1).max(0);
        let slices = (
            PySlice::new(py, y0 as isize, h.min(y + height + 1) as isize, 1),
            PySlice::new(py, x0 as isize, w.min(x + width + 1) as isize, 1),
        );
        let roi = np.call_method1("equal", (labels.get_item(&slices)?, id))?;
        if !np.call_method1("any", (&roi,))?.is_truthy()? {
            continue;
        }
        let intensity = np
            .call_method1(
                "mean",
                (evidence
                    .getattr("intensity")?
                    .get_item(&slices)?
                    .get_item(&roi)?,),
            )?
            .extract::<f64>()?;
        let ridge = np
            .call_method1(
                "mean",
                (evidence
                    .getattr("ridge_confidence")?
                    .get_item(&slices)?
                    .get_item(&roi)?,),
            )?
            .extract::<f64>()?;
        let distance = cv.call_method1(
            "distanceTransform",
            (cast(&np, &roi, "uint8")?, cv.getattr("DIST_L2")?, 3),
        )?;
        let width = distance.call_method0("max")?.extract::<f64>()?.max(1.);
        let cy = centroids.get_item((id, 1))?.extract::<f64>()?;
        let cx = centroids.get_item((id, 0))?.extract::<f64>()?;
        let ends = structural_endpoints(
            py,
            id,
            &roi,
            (y0, x0),
            &neighbors.get_item(&slices)?,
            evidence,
            ((cy, cx), width, intensity, ridge),
        )?;
        out.push(cls.call1((id, area, cy, cx, intensity, ridge, width, ends))?);
    }
    PyTuple::new(py, out)
}
#[pyfunction]
pub(super) fn structural_corridor<'py>(
    py: Python<'py>,
    ra: i64,
    ca: i64,
    rb: i64,
    cb: i64,
    e: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let norm = np
        .call_method1("hypot", (cb - ca, rb - ra))?
        .extract::<f64>()?;
    let length = norm.round_ties_even().max(1.) as i64;
    let rows = np.call_method1("linspace", (ra, rb, length + 1))?;
    let cols = np.call_method1("linspace", (ca, cb, length + 1))?;
    let norm = norm.max(1e-6);
    let dx = (cb - ca) as f64 / norm;
    let dy = (rb - ra) as f64 / norm;
    let intensity = e.getattr("intensity")?;
    let h = intensity.getattr("shape")?.get_item(0)?.extract::<i64>()?;
    let w = intensity.getattr("shape")?.get_item(1)?.extract::<i64>()?;
    let mut edges = Vec::new();
    let mut center = None;
    for offset in [-1.5, 0., 1.5] {
        let yy = np.call_method1(
            "clip",
            (
                cast(
                    &np,
                    &np.call_method1("round", (np.call_method1("add", (&rows, offset * dx))?,))?,
                    "int32",
                )?,
                0,
                h - 1,
            ),
        )?;
        let xx = np.call_method1(
            "clip",
            (
                cast(
                    &np,
                    &np.call_method1("round", (np.call_method1("add", (&cols, offset * (-dy)))?,))?,
                    "int32",
                )?,
                0,
                w - 1,
            ),
        )?;
        let indices = (&yy, &xx);
        let edge = cast(
            &np,
            &e.getattr("persistent_edge")?.get_item(indices)?,
            "float32",
        )?;
        edges.push(edge.clone());
        if offset == 0. {
            let ci = cast(&np, &intensity.get_item(indices)?, "float32")?;
            let cr = cast(
                &np,
                &e.getattr("ridge_confidence")?.get_item(indices)?,
                "float32",
            )?;
            let gx = cast(&np, &e.getattr("gradient_x")?.get_item(indices)?, "float32")?;
            let gy = cast(&np, &e.getattr("gradient_y")?.get_item(indices)?, "float32")?;
            let m = np.call_method1(
                "maximum",
                (
                    cast(&np, &e.getattr("magnitude")?.get_item(indices)?, "float32")?,
                    1e-3,
                ),
            )?;
            let crossing = np.call_method1(
                "divide",
                (
                    np.call_method1(
                        "abs",
                        (np.call_method1(
                            "add",
                            (
                                np.call_method1("multiply", (gx, dx))?,
                                np.call_method1("multiply", (gy, dy))?,
                            ),
                        )?,),
                    )?,
                    m,
                ),
            )?;
            center = Some((ci, cr, edge, crossing));
        }
    }
    let Some((ci, cr, ce, cross)) = center else {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "Missing corridor center",
        ));
    };
    let n = ci.getattr("size")?.extract::<usize>()?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("bool_")?)?;
    let interior = np.call_method("ones", (n,), Some(&kw))?;
    if n >= 5 {
        let trim = (0.15 * n as f64).round_ties_even().max(1.) as isize;
        interior.set_item(PySlice::new(py, 0, trim, 1), false)?;
        interior.set_item(PySlice::new(py, -trim, isize::MAX, 1), false)?;
    }
    let edge = np.call_method1("concatenate", (edges,))?;
    let all = np.call_method1("concatenate", (vec![&interior, &interior, &interior],))?;
    py.import("contour.vision.metal_recovery.marker_consolidation_parts.corridor_boundary_veto")?
        .getattr("_CorridorSample")?
        .call1((ci, cr, ce, cross, interior, edge, all))
}
#[pyfunction]
fn structural_continuation<'py>(
    source: &Bound<'py, PyAny>,
    target: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    veto: f64,
    dy: f64,
    dx: f64,
    orientation_aware: bool,
) -> PyResult<Py<PyAny>> {
    let py = source.py();
    let np = py.import("numpy")?;
    let length = np.call_method1("hypot", (dx, dy))?.extract::<f64>()?;
    if length == 0. {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float division by zero",
        ));
    }
    let diry = dy / length;
    let dirx = dx / length;
    let forward = dirx * n(source, "tangent_x")? + diry * n(source, "tangent_y")?;
    let backward = (-dirx) * n(target, "tangent_x")? + (-diry) * n(target, "tangent_y")?;
    if forward < 0.82 || backward < 0.82 {
        return Ok(py.None());
    }
    let sa = np
        .call_method1(
            "arctan2",
            (n(source, "tangent_y")?, n(source, "tangent_x")?),
        )?
        .extract::<f64>()?;
    let ta = np
        .call_method1(
            "arctan2",
            (n(target, "tangent_y")?, n(target, "tangent_x")?),
        )?
        .extract::<f64>()?;
    let delta = ((sa - ta + std::f64::consts::PI * 0.5).rem_euclid(std::f64::consts::PI)
        - std::f64::consts::PI * 0.5)
        .abs();
    let maxangle = np.call_method1("deg2rad", (25.,))?.extract::<f64>()?;
    let orientation = (1. - delta / maxangle).max(0.);
    let longitudinal = forward.min(backward);
    let transverse = length
        * np.call_method1("sqrt", ((1. - longitudinal * longitudinal).max(0.),))?
            .extract::<f64>()?;
    let width_limit = (0.6 * (n(source, "width")? + n(target, "width")?)).max(3.);
    let offset = (transverse / width_limit.max(1e-3)).min(1.);
    let corridor = structural_corridor(
        py,
        integer(source, "row")?,
        integer(source, "col")?,
        integer(target, "row")?,
        integer(target, "col")?,
        e,
    )?;
    let mut interior = corridor.getattr("center_interior")?;
    if !np.call_method1("any", (&interior,))?.is_truthy()? {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("bool_")?)?;
        interior = np.call_method(
            "ones",
            (corridor
                .getattr("center_intensity")?
                .getattr("shape")?
                .get_item(0)?,),
            Some(&kw),
        )?;
    }
    let mean = |key: &str| -> PyResult<f64> {
        np.call_method1("mean", (corridor.getattr(key)?.get_item(&interior)?,))?
            .extract()
    };
    let max = |key: &str| -> PyResult<f64> {
        np.call_method1("max", (corridor.getattr(key)?.get_item(&interior)?,))?
            .extract()
    };
    let ridge_mean = mean("center_ridge")?;
    let intensity_mean = mean("center_intensity")?;
    let edge = max("center_edge")?;
    let crossing = max("center_crossing")?;
    let fragment_ridge = (0.5 * (n(source, "mean_ridge")? + n(target, "mean_ridge")?)).max(1e-3);
    let fragment_intensity = 0.5 * (n(source, "mean_intensity")? + n(target, "mean_intensity")?);
    let ridge = (ridge_mean / fragment_ridge).min(1.);
    let intensity = 1. - ((intensity_mean - fragment_intensity).abs() / 35.).min(1.);
    let conductor = np.call_method1(
        "logical_or",
        (
            np.call_method1(
                "greater_equal",
                (
                    corridor.getattr("center_intensity")?,
                    fragment_intensity - 18.,
                ),
            )?,
            np.call_method1(
                "greater_equal",
                (corridor.getattr("center_ridge")?, 0.45 * fragment_ridge),
            )?,
        ),
    )?;
    let corridor_score = np
        .call_method1("mean", (conductor.get_item(&interior)?,))?
        .extract::<f64>()?;
    let boundary = if orientation_aware {
        crossing.min(1.)
    } else {
        if veto == 0. {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "float division by zero",
            ));
        }
        (edge / veto).min(1.)
    };
    let mut reason = "";
    if delta > maxangle {
        reason = "angle_mismatch";
    } else if transverse > width_limit {
        reason = "transverse_offset";
    } else if length > 3. {
        let blocked = if !orientation_aware {
            edge >= veto
        } else {
            let bands = py.import("contour.vision.metal_recovery.conductor_bands")?;
            let evidence = bands.call_method1("evidence_from_consolidation", (e,))?;
            let kw = PyDict::new(py);
            kw.set_item("edge_veto", veto)?;
            bands
                .call_method(
                    "corridor_has_transverse_separator",
                    (
                        evidence,
                        integer(source, "row")?,
                        integer(source, "col")?,
                        integer(target, "row")?,
                        integer(target, "col")?,
                    ),
                    Some(&kw),
                )?
                .is_truthy()?
        };
        if blocked {
            reason = "boundary_veto";
        } else if corridor_score < 0.28 {
            reason = "corridor_too_weak";
        }
    }
    let score = (0.22 * orientation
        + 0.22 * longitudinal
        + 0.18 * corridor_score
        + 0.14 * ridge
        + 0.12 * intensity
        - 0.45 * boundary
        - 0.35 * offset)
        .clamp(0., 1.);
    if reason.is_empty() && score < 0.55 && length > 3. {
        reason = "corridor_too_weak";
    }
    let kw = PyDict::new(py);
    kw.set_item("fragment_a", source.getattr("fragment_id")?)?;
    kw.set_item("fragment_b", target.getattr("fragment_id")?)?;
    kw.set_item("endpoint_a", source.getattr("index")?)?;
    kw.set_item("endpoint_b", target.getattr("index")?)?;
    kw.set_item(
        "point_a",
        (integer(source, "col")?, integer(source, "row")?),
    )?;
    kw.set_item(
        "point_b",
        (integer(target, "col")?, integer(target, "row")?),
    )?;
    for (k, v) in [
        ("score", score),
        ("orientation_score", orientation),
        ("longitudinal_score", longitudinal),
        ("corridor_score", corridor_score),
        ("ridge_score", ridge),
        ("intensity_score", intensity),
        ("boundary_score", boundary),
        ("offset_penalty", offset),
    ] {
        kw.set_item(k, v)?;
    }
    kw.set_item("reason", reason)?;
    Ok(py
        .import("contour.vision.metal_recovery.marker_consolidation_parts.ridge_link")?
        .getattr("RidgeLink")?
        .call((), Some(&kw))?
        .unbind())
}
#[pyfunction]
pub(super) fn structural_endpoint_pairs<'py>(
    py: Python<'py>,
    endpoints: &Bound<'py, PyAny>,
    evidence: &Bound<'py, PyAny>,
    veto: f64,
    orientation_aware: bool,
) -> PyResult<Vec<Py<PyAny>>> {
    let points: Vec<Bound<'py, PyAny>> = endpoints.try_iter()?.collect::<PyResult<_>>()?;
    let mut buckets: std::collections::HashMap<(i64, i64), Vec<usize>> =
        std::collections::HashMap::new();
    let mut positions = Vec::new();
    for (i, p) in points.iter().enumerate() {
        let row = integer(p, "row")?;
        let col = integer(p, "col")?;
        positions.push((row, col, integer(p, "fragment_id")?));
        buckets
            .entry((col.div_euclid(16), row.div_euclid(16)))
            .or_default()
            .push(i);
    }
    let mut out = Vec::new();
    for (i, source) in points.iter().enumerate() {
        let (row, col, fragment) = positions[i];
        for oy in -1..=1 {
            for ox in -1..=1 {
                if let Some(neighbors) =
                    buckets.get(&(col.div_euclid(16) + ox, row.div_euclid(16) + oy))
                {
                    for &j in neighbors {
                        if j <= i || positions[j].2 == fragment {
                            continue;
                        }
                        let dy = (positions[j].0 - row) as f64;
                        let dx = (positions[j].1 - col) as f64;
                        let d2 = dx * dx + dy * dy;
                        if !d2.is_nan() && !(1. ..=256.).contains(&d2) {
                            continue;
                        }
                        let link = structural_continuation(
                            source,
                            &points[j],
                            evidence,
                            veto,
                            dy,
                            dx,
                            orientation_aware,
                        )?;
                        if !link.is_none(py) {
                            out.push(link);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_principal, m)?)?;
    m.add_function(wrap_pyfunction!(structural_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(structural_endpoints, m)?)?;
    m.add_function(wrap_pyfunction!(structural_extract_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(structural_corridor, m)?)?;
    m.add_function(wrap_pyfunction!(structural_continuation, m)?)?;
    m.add_function(wrap_pyfunction!(structural_endpoint_pairs, m)?)?;
    Ok(())
}
