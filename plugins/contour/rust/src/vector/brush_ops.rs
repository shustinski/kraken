use super::brush::*;
use super::{helpers::Bbox, Point};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

#[pyfunction]
pub fn vector_densify(points: Vec<Point>, maximum: f64) -> PyResult<Vec<Point>> {
    if points.len() < 2 || maximum <= 1e-9 {
        return Ok(points);
    }
    let mut out = vec![points[0]];
    for &b in &points[1..] {
        let a = out[out.len() - 1];
        let distance = (b.0 - a.0).hypot(b.1 - a.1);
        if distance <= 1e-12 {
            continue;
        }
        let raw_steps = distance / maximum;
        if !raw_steps.is_finite() {
            return Err(pyo3::exceptions::PyOverflowError::new_err(
                "cannot convert non-finite float to integer",
            ));
        }
        let steps = (raw_steps as usize).max(1);
        let u = ((b.0 - a.0) / distance, (b.1 - a.1) / distance);
        for step in 1..steps {
            let fraction = step as f64 / steps as f64;
            out.push((
                a.0 + u.0 * fraction * distance,
                a.1 + u.1 * fraction * distance,
            ));
        }
        out.push(b);
    }
    Ok(out)
}
#[pyfunction]
pub fn vector_densify_chain(
    mut points: Vec<Point>,
    vertex: Point,
    maximum: f64,
) -> PyResult<Vec<Point>> {
    if points.is_empty() {
        return Ok(vec![vertex]);
    }
    let span = vector_densify(vec![points[points.len() - 1], vertex], maximum)?;
    points.extend_from_slice(&span[1..]);
    Ok(points)
}
#[pyfunction]
pub fn vector_octagon(center: Point, radius: f64) -> Vec<Point> {
    [0_f64, 45., 90., 135., 180., 225., 270., 315.]
        .into_iter()
        .map(|angle| {
            (
                center.0 + angle.to_radians().cos() * radius,
                center.1 + angle.to_radians().sin() * radius,
            )
        })
        .collect()
}
#[pyfunction]
pub fn vector_half_cap(center: Point, direction: Point, radius: f64) -> Vec<Point> {
    let (cx, cy) = center;
    let length = direction.0.hypot(direction.1);
    if length <= 1e-12 {
        return vector_octagon(center, radius);
    }
    let (ux, uy) = (direction.0 / length, direction.1 / length);
    let (nx, ny) = (-uy, ux);
    let diagonal = std::f64::consts::FRAC_1_SQRT_2;
    vec![
        (cx + nx * radius, cy + ny * radius),
        (
            cx + (ux + nx) * radius * diagonal,
            cy + (uy + ny) * radius * diagonal,
        ),
        (cx + ux * radius, cy + uy * radius),
        (
            cx + (ux - nx) * radius * diagonal,
            cy + (uy - ny) * radius * diagonal,
        ),
        (cx - nx * radius, cy - ny * radius),
    ]
}
#[pyfunction]
pub fn vector_caps(py: Python<'_>, points: Vec<Point>, radius: f64) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    if points.len() < 2 || points.first() == points.last() {
        return Ok(out.into_any().unbind());
    }
    let a = points[0];
    let b = points[1];
    let c = points[points.len() - 2];
    let d = points[points.len() - 1];
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    out.append(polygon.call1((vector_half_cap(a, (a.0 - b.0, a.1 - b.1), radius),))?)?;
    out.append(polygon.call1((vector_half_cap(d, (d.0 - c.0, d.1 - c.1), radius),))?)?;
    Ok(out.into_any().unbind())
}
#[pyfunction]
pub fn vector_brush_stroke(
    py: Python<'_>,
    points: Vec<Point>,
    diameter: f64,
    _quad_segs: i64,
) -> PyResult<Py<PyAny>> {
    let radius = if diameter / 2. < 0.5 {
        0.5
    } else {
        diameter / 2.
    };
    let mut cleaned = vector_ring_dedupe(points);
    let geometry = py.import("shapely.geometry")?;
    let shapely = py.import("shapely")?;
    if cleaned.is_empty() {
        return Ok(empty(py)?.unbind());
    }
    if cleaned.len() == 1 {
        return Ok(union_valid(
            py,
            &geometry
                .getattr("Polygon")?
                .call1((vector_octagon(cleaned[0], radius),))?,
        )?
        .unbind());
    }
    let mut centerline = geometry.getattr("LineString")?.call1((&cleaned,))?;
    if cleaned.len() > 8 {
        let kwargs = PyDict::new(py);
        kwargs.set_item("preserve_topology", false)?;
        centerline = centerline.call_method("simplify", (0.125,), Some(&kwargs))?;
        let simplified = centerline
            .getattr("coords")?
            .try_iter()?
            .map(|p| p?.extract::<Point>())
            .collect::<PyResult<Vec<_>>>()?;
        if simplified.len() >= 2 {
            cleaned = simplified;
        }
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("quad_segs", 1)?;
    kwargs.set_item(
        "cap_style",
        shapely.getattr("BufferCapStyle")?.getattr("flat")?,
    )?;
    kwargs.set_item(
        "join_style",
        shapely.getattr("BufferJoinStyle")?.getattr("bevel")?,
    )?;
    let geometry = centerline.call_method("buffer", (radius,), Some(&kwargs))?;
    let mut parts = vec![shapely.getattr("make_valid")?.call1((geometry,))?];
    for part in vector_caps(py, cleaned, radius)?
        .into_bound(py)
        .try_iter()?
    {
        parts.push(shapely.getattr("make_valid")?.call1((part?,))?);
    }
    Ok(shapely.getattr("unary_union")?.call1((parts,))?.unbind())
}
#[pyfunction]
pub fn vector_filled_geometry(py: Python<'_>, points: Vec<Point>) -> PyResult<Py<PyAny>> {
    if points.len() < 3 {
        Ok(empty(py)?.unbind())
    } else {
        vector_footprint(py, points, None)
    }
}
#[pyfunction]
pub fn vector_tool(
    py: Python<'_>,
    points: Vec<Point>,
    thickness: Option<f64>,
    quad: i64,
) -> PyResult<Py<PyAny>> {
    if let Some(thickness) = thickness {
        vector_brush_stroke(py, points, thickness, quad)
    } else {
        vector_filled_geometry(py, points)
    }
}
fn explanation(py: Python<'_>, geom: &Bound<'_, PyAny>, fallback: &str) -> PyResult<String> {
    match py.import("shapely.validation").and_then(|m| {
        m.getattr("explain_validity")?
            .call1((geom,))?
            .extract::<String>()
    }) {
        Ok(s) => Ok(s),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
            log_recovery(py, "Could not explain geometry validity", &e)?;
            Ok(fallback.to_owned())
        }
        Err(e) => Err(e),
    }
}
fn log_recovery(py: Python<'_>, message: &str, error: &PyErr) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("contour.graphics.brush_vector",))?
        .call_method1("debug", ("%s: %s", message, error.to_string()))?;
    Ok(())
}
#[pyfunction]
pub fn vector_validation(py: Python<'_>, geom: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if geom.is_none() || geom.getattr("is_empty")?.is_truthy()? {
        return Ok(None);
    }
    let stripped = union_valid(py, &vector_polygonal_union(py, geom)?.into_bound(py))?;
    if stripped.getattr("is_empty")?.is_truthy()? {
        return Ok(None);
    }
    if !stripped.getattr("is_valid")?.is_truthy()? {
        return Ok(Some(explanation(py, &stripped, "geometry is not valid")?));
    }
    let kind = stripped.getattr("geom_type")?.extract::<String>()?;
    Ok(if kind == "Polygon" || kind == "MultiPolygon" {
        None
    } else {
        Some(format!("unsupported result type after boolean: {kind}"))
    })
}
#[pyfunction]
pub fn vector_boolean(
    py: Python<'_>,
    base: &Bound<'_, PyAny>,
    tool: &Bound<'_, PyAny>,
    subtract: bool,
) -> PyResult<(Option<Py<PyAny>>, Option<String>)> {
    let run = || -> PyResult<(Option<Py<PyAny>>, Option<String>)> {
        let base = union_valid(py, base)?;
        let tool = union_valid(py, tool)?;
        let mut out = if base.getattr("is_empty")?.is_truthy()? {
            if !subtract {
                union_valid(py, &tool)?
            } else {
                empty(py)?
            }
        } else {
            union_valid(
                py,
                &base.call_method1(if subtract { "difference" } else { "union" }, (tool,))?,
            )?
        };
        out = union_valid(py, &vector_polygonal_union(py, &out)?.into_bound(py))?;
        if !out.getattr("is_empty")?.is_truthy()? && !out.getattr("is_valid")?.is_truthy()? {
            let explanation = explanation(py, &out, "invalid geometry after boolean")?;
            let repaired = union_valid(
                py,
                &vector_polygonal_union(py, &union_valid(py, &out.call_method1("buffer", (0,))?)?)?
                    .into_bound(py),
            )?;
            if repaired.getattr("is_empty")?.is_truthy()?
                || !repaired.getattr("is_valid")?.is_truthy()?
            {
                return Ok((None, Some(explanation)));
            }
            out = repaired;
        }
        let message = vector_validation(py, &out)?;
        if message.is_some() && !out.getattr("is_empty")?.is_truthy()? {
            return Ok((None, message));
        }
        Ok((Some(out.unbind()), None))
    };
    match run() {
        Ok(v) => Ok(v),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyException>(py) => {
            let kwargs = PyDict::new(py);
            kwargs.set_item(
                "exc_info",
                (error.get_type(py), error.value(py), error.traceback(py)),
            )?;
            py.import("logging")?
                .call_method1("getLogger", ("contour.graphics.brush_vector",))?
                .call_method("error", ("Brush geometry operation failed",), Some(&kwargs))?;
            let kind = error.get_type(py).name()?.to_string();
            let message = error.value(py).str()?.to_string();
            Ok((None, Some(format!("{kind}: {message}"))))
        }
        Err(e) => Err(e),
    }
}
#[pyfunction]
pub fn vector_simplify_ring(
    py: Python<'_>,
    coords: Vec<Point>,
    epsilon: f64,
) -> PyResult<Vec<Point>> {
    let simplified = super::antialias::vector_simplify_closed(py, coords.clone(), epsilon)?;
    if simplified.len() < 3 {
        return Ok(coords);
    }
    let collapsed =
        crate::geometry::ring_collapse(super::finalize::integer_points(py, simplified)?, true, 3);
    Ok(if collapsed.len() >= 3 {
        collapsed
    } else {
        coords
    })
}
#[pyfunction]
pub fn vector_simplify_geometry(
    py: Python<'_>,
    geom: &Bound<'_, PyAny>,
    epsilon: f64,
) -> PyResult<Py<PyAny>> {
    let polygons = vector_shapely_polygons(py, geom)?.into_bound(py);
    if polygons.len()? == 0 {
        return Ok(empty(py)?.unbind());
    }
    let by_id = PyDict::new(py);
    let mut ids = Vec::new();
    for polygon in polygons.try_iter()? {
        let polygon = polygon?;
        polygon.setattr(
            "points",
            vector_simplify_ring(py, polygon.getattr("points")?.extract()?, epsilon)?,
        )?;
        super::postprocess::pp_refresh(&polygon)?;
        let id = polygon.getattr("id")?.extract::<i64>()?;
        ids.push(id);
        by_id.set_item(id, polygon)?;
    }
    vector_region(py, &by_id, PyList::new(py, ids)?.as_any())
}
#[pyfunction]
pub fn vector_inclusive_overlap(a: Bbox, b: Bbox) -> bool {
    !(a.0 + a.2 < b.0 || a.0 > b.0 + b.2 || a.1 + a.3 < b.1 || a.1 > b.1 + b.3)
}
#[pyfunction]
pub fn vector_bounds_overlap(bounds: (f64, f64, f64, f64), bbox: Bbox) -> bool {
    !(((bbox.0 + bbox.2) as f64) < bounds.0
        || bbox.0 as f64 > bounds.2
        || ((bbox.1 + bbox.3) as f64) < bounds.1
        || bbox.1 as f64 > bounds.3)
}
fn footprint<'py>(py: Python<'py>, points: Vec<Point>) -> PyResult<Bound<'py, PyAny>> {
    union_valid(
        py,
        &vector_polygon(py, points, None)?
            .into_bound(py)
            .call_method1("buffer", (0,))?,
    )
}
#[pyfunction]
pub fn vector_preserved_entries(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut entries = Vec::new();
    for p in polygons.try_iter()? {
        let p = p?;
        let shape = match footprint(py, p.getattr("points")?.extract()?) {
            Ok(s) => {
                if s.getattr("is_empty")?.is_truthy()? {
                    None
                } else {
                    Some(s)
                }
            }
            Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                log_recovery(py, "Could not cache polygon footprint", &e)?;
                None
            }
            Err(e) => return Err(e),
        };
        entries.push((
            p.getattr("is_hole")?.is_truthy()?,
            p.getattr("bbox")?.extract::<Bbox>()?,
            p.getattr("area")?.extract::<f64>()?,
            shape,
        ));
    }
    Ok(PyTuple::new(py, entries)?.into_any().unbind())
}
#[pyfunction]
pub fn vector_equivalent(
    py: Python<'_>,
    polygon: &Bound<'_, PyAny>,
    preserved: &Bound<'_, PyAny>,
    cache: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if preserved.len()? == 0 {
        return Ok(false);
    }
    let bbox = polygon.getattr("bbox")?.extract::<Bbox>()?;
    let _area = polygon.getattr("area")?.extract::<f64>()?;
    let points = polygon.getattr("points")?;
    let hole = polygon.getattr("is_hole")?.is_truthy()?;
    for p in preserved.try_iter()? {
        let p = p?;
        if hole != p.getattr("is_hole")?.is_truthy()? {
            continue;
        }
        if points.eq(p.getattr("points")?)? {
            return Ok(true);
        }
    }
    let candidate = match footprint(py, points.extract()?) {
        Ok(s) => s,
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
            log_recovery(py, "Could not compare polygon footprint", &e)?;
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    if candidate.getattr("is_empty")?.is_truthy()? {
        return Ok(false);
    }
    let area = candidate.getattr("area")?.extract::<f64>()?;
    let entries = if cache.is_none() {
        vector_preserved_entries(py, preserved)?.into_bound(py)
    } else {
        cache.clone()
    };
    for entry in entries.try_iter()? {
        let entry = entry?;
        if hole != entry.get_item(0)?.is_truthy()?
            || !vector_inclusive_overlap(bbox, entry.get_item(1)?.extract()?)
        {
            continue;
        }
        let old_area = entry.get_item(2)?.extract::<f64>()?;
        let denominator = area.min(old_area).max(1e-9);
        let tolerance = (denominator * 1e-4).max(4.);
        if (area - old_area).abs() > tolerance {
            continue;
        }
        let shape = entry.get_item(3)?;
        if shape.is_none() {
            continue;
        }
        let symmetric = union_valid(
            py,
            &candidate.call_method1("symmetric_difference", (shape,))?,
        )?;
        if symmetric.getattr("area")?.extract::<f64>()? <= tolerance {
            return Ok(true);
        }
    }
    Ok(false)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_preview, m)?)?;
    m.add_function(wrap_pyfunction!(vector_densify, m)?)?;
    m.add_function(wrap_pyfunction!(vector_densify_chain, m)?)?;
    m.add_function(wrap_pyfunction!(vector_octagon, m)?)?;
    m.add_function(wrap_pyfunction!(vector_half_cap, m)?)?;
    m.add_function(wrap_pyfunction!(vector_caps, m)?)?;
    m.add_function(wrap_pyfunction!(vector_brush_stroke, m)?)?;
    m.add_function(wrap_pyfunction!(vector_filled_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(vector_tool, m)?)?;
    m.add_function(wrap_pyfunction!(vector_validation, m)?)?;
    m.add_function(wrap_pyfunction!(vector_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(vector_simplify_ring, m)?)?;
    m.add_function(wrap_pyfunction!(vector_simplify_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(vector_inclusive_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(vector_bounds_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(vector_preserved_entries, m)?)?;
    m.add_function(wrap_pyfunction!(vector_equivalent, m)?)?;
    Ok(())
}
#[pyfunction]
fn vector_preview(
    py: Python<'_>,
    points: Vec<Point>,
    thickness: f64,
    quad: i64,
) -> PyResult<Py<PyAny>> {
    let geometry = vector_tool(py, points, Some(thickness), quad)?;
    let valid = py
        .import("shapely")?
        .call_method1("make_valid", (geometry,))?;
    super::brush::vector_polygonal_union(py, &valid)
}
