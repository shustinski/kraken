use super::Point;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashSet;

#[pyfunction]
pub fn vector_ring_coords(mut points: Vec<Point>) -> Vec<Point> {
    if points.len() >= 3 && points.first() == points.last() {
        points.pop();
    }
    points
}
#[pyfunction]
pub fn vector_ring_dedupe(points: Vec<Point>) -> Vec<Point> {
    let mut out: Vec<Point> = Vec::new();
    for p in points {
        if out
            .last()
            .is_some_and(|q| (p.0 - q.0).hypot(p.1 - q.1) < 1e-9)
        {
            continue;
        }
        out.push(p);
    }
    out
}
#[pyfunction]
pub fn vector_signed_area(points: Vec<Point>) -> f64 {
    if points.len() < 3 {
        return 0.;
    }
    let mut area = 0.;
    for (i, &(x, y)) in points.iter().enumerate() {
        let (u, v) = points[(i + 1) % points.len()];
        area += x * v - u * y;
    }
    area * 0.5
}
#[pyfunction]
pub fn vector_usable_coords(points: Vec<Point>) -> Vec<Point> {
    let points = vector_ring_dedupe(vector_ring_coords(points));
    if !super::postprocess::pp_usable(points.clone()) {
        Vec::new()
    } else {
        points
    }
}
pub(super) fn empty(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("shapely.geometry")?.getattr("Polygon")?.call0()
}
pub(super) fn union_valid<'py>(
    py: Python<'py>,
    geometry: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shapely = py.import("shapely")?;
    shapely
        .getattr("unary_union")?
        .call1((shapely.getattr("make_valid")?.call1((geometry,))?,))
}
#[pyfunction]
pub fn vector_polygon(
    py: Python<'_>,
    points: Vec<Point>,
    holes: Option<Vec<Vec<Point>>>,
) -> PyResult<Py<PyAny>> {
    let shell = vector_usable_coords(points);
    if shell.is_empty() {
        return Ok(empty(py)?.unbind());
    }
    let holes = holes
        .unwrap_or_default()
        .into_iter()
        .map(vector_usable_coords)
        .filter(|h| !h.is_empty())
        .collect::<Vec<_>>();
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    match polygon.call1((shell, holes)) {
        Ok(p) => Ok(p.unbind()),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) => Ok(empty(py)?.unbind()),
        Err(e) => Err(e),
    }
}
#[pyfunction]
pub fn vector_footprint(
    py: Python<'_>,
    points: Vec<Point>,
    holes: Option<Vec<Vec<Point>>>,
) -> PyResult<Py<PyAny>> {
    let shell = vector_usable_coords(points);
    if shell.is_empty() {
        return Ok(empty(py)?.unbind());
    }
    let holes = holes
        .unwrap_or_default()
        .into_iter()
        .map(vector_usable_coords)
        .filter(|h| !h.is_empty())
        .collect::<Vec<_>>();
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    let base = match if holes.is_empty() {
        polygon.call1((shell,))
    } else {
        polygon.call1((shell, holes))
    } {
        Ok(p) => p,
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) => {
            return Ok(empty(py)?.unbind())
        }
        Err(e) => return Err(e),
    };
    if base.getattr("is_empty")?.is_truthy()? {
        return Ok(empty(py)?.unbind());
    }
    Ok(union_valid(py, &base.call_method1("buffer", (0,))?)?.unbind())
}
fn item<'py>(dict: &Bound<'py, PyDict>, id: i64) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(id)?
        .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(id))
}
fn subtree<'py>(
    py: Python<'py>,
    node: i64,
    by_id: &Bound<'py, PyDict>,
    subset: &HashSet<i64>,
    path: &mut HashSet<i64>,
) -> PyResult<Bound<'py, PyAny>> {
    if !path.insert(node) {
        return Err(pyo3::exceptions::PyRecursionError::new_err(
            "maximum recursion depth exceeded",
        ));
    }
    let polygon = item(by_id, node)?;
    let mut children = Vec::new();
    for &id in subset {
        if item(by_id, id)?
            .getattr("parent_id")?
            .extract::<Option<i64>>()?
            == Some(node)
        {
            children.push(id);
        }
    }
    children.sort();
    let mut interiors = Vec::new();
    let mut extra = Vec::new();
    for child in children {
        let polygon = item(by_id, child)?;
        if polygon.getattr("is_hole")?.is_truthy()? {
            let hole = vector_usable_coords(polygon.getattr("points")?.extract()?);
            if !hole.is_empty() {
                interiors.push(hole);
            }
            let mut nested = Vec::new();
            for &id in subset {
                if item(by_id, id)?
                    .getattr("parent_id")?
                    .extract::<Option<i64>>()?
                    == Some(child)
                {
                    nested.push(id);
                }
            }
            nested.sort();
            for id in nested {
                if item(by_id, id)?.getattr("is_hole")?.is_truthy()? {
                    continue;
                }
                let part = subtree(py, id, by_id, subset, path)?;
                if !part.getattr("is_empty")?.is_truthy()? {
                    extra.push(part);
                }
            }
        } else {
            let part = subtree(py, child, by_id, subset, path)?;
            if !part.getattr("is_empty")?.is_truthy()? {
                extra.push(part);
            }
        }
    }
    let result = if polygon.getattr("is_hole")?.is_truthy()? {
        union_valid(
            py,
            &vector_polygon(py, polygon.getattr("points")?.extract()?, None)?.into_bound(py),
        )?
    } else {
        let hull = vector_footprint(py, polygon.getattr("points")?.extract()?, Some(interiors))?
            .into_bound(py);
        if extra.is_empty() {
            union_valid(py, &hull)?
        } else {
            let mut parts = vec![hull];
            parts.extend(extra);
            let merged = py
                .import("shapely")?
                .getattr("unary_union")?
                .call1((parts,))?;
            union_valid(py, &merged)?
        }
    };
    path.remove(&node);
    Ok(result)
}
#[pyfunction]
pub fn vector_subtree(
    py: Python<'_>,
    node: i64,
    by_id: &Bound<'_, PyDict>,
    subset: HashSet<i64>,
    _quad_segs: i64,
) -> PyResult<Py<PyAny>> {
    Ok(subtree(py, node, by_id, &subset, &mut HashSet::new())?.unbind())
}
#[pyfunction]
pub fn vector_region(
    py: Python<'_>,
    by_id: &Bound<'_, PyDict>,
    ids: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let subset = ids
        .try_iter()?
        .map(|i| i?.extract::<i64>())
        .collect::<PyResult<HashSet<_>>>()?;
    let mut roots = Vec::new();
    for &id in &subset {
        let parent = item(by_id, id)?
            .getattr("parent_id")?
            .extract::<Option<i64>>()?;
        if parent.is_none_or(|p| !subset.contains(&p)) {
            roots.push(id);
        }
    }
    roots.sort();
    let mut parts = Vec::new();
    for root in roots {
        let part = subtree(py, root, by_id, &subset, &mut HashSet::new())?;
        if !part.getattr("is_empty")?.is_truthy()? {
            parts.push(part);
        }
    }
    let combined = if parts.is_empty() {
        empty(py)?
    } else {
        py.import("shapely")?
            .getattr("unary_union")?
            .call1((parts,))?
    };
    Ok(union_valid(py, &combined)?.unbind())
}
#[pyfunction]
pub fn vector_polygonal_union(py: Python<'_>, geom: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let geom = union_valid(py, geom)?;
    if geom.getattr("is_empty")?.is_truthy()? {
        return Ok(empty(py)?.unbind());
    }
    let mut stack = vec![geom];
    let mut parts = Vec::new();
    while let Some(g) = stack.pop() {
        let g = union_valid(py, &g)?;
        if g.getattr("is_empty")?.is_truthy()? {
            continue;
        }
        match g.getattr("geom_type")?.extract::<String>()?.as_str() {
            "Polygon" => parts.push(g),
            "MultiPolygon" => parts.extend(
                g.getattr("geoms")?
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            "GeometryCollection" => stack.extend(
                g.getattr("geoms")?
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            _ => {}
        }
    }
    Ok(if parts.is_empty() {
        empty(py)?
    } else {
        py.import("shapely")?
            .getattr("unary_union")?
            .call1((parts,))?
    }
    .unbind())
}
#[pyfunction]
pub fn vector_area_components(py: Python<'_>, geom: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let parts = vector_polygonal_union(py, geom)?.into_bound(py);
    if parts.getattr("is_empty")?.is_truthy()? {
        return Ok(PyList::empty(py).into_any().unbind());
    }
    let result = match parts.getattr("geom_type")?.extract::<String>()?.as_str() {
        "Polygon" => vec![parts],
        "MultiPolygon" => parts
            .getattr("geoms")?
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?,
        _ => Vec::new(),
    };
    Ok(PyList::new(py, result)?.into_any().unbind())
}
fn push_ring(
    py: Python<'_>,
    output: &Bound<'_, PyList>,
    coords: Vec<Point>,
    hole: bool,
    parent: Option<usize>,
) -> PyResult<Option<usize>> {
    let coords =
        crate::geometry::ring_collapse(super::finalize::integer_points(py, coords)?, true, 3);
    if !super::postprocess::pp_usable(coords.clone()) {
        return Ok(None);
    }
    let id = output.len() + 1;
    let (area, perimeter, bbox) = crate::geometry::polygon_metrics(coords.clone())?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("id", id)?;
    kwargs.set_item("points", coords)?;
    kwargs.set_item("is_hole", hole)?;
    kwargs.set_item("parent_id", parent)?;
    kwargs.set_item("area", area)?;
    kwargs.set_item("perimeter", perimeter)?;
    kwargs.set_item("bbox", bbox)?;
    output.append(
        py.import("contour.domain")?
            .getattr("PolygonData")?
            .call((), Some(&kwargs))?,
    )?;
    Ok(Some(id))
}
fn ring_coords(ring: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    let mut coords = ring
        .getattr("coords")?
        .try_iter()?
        .map(|p| p?.extract::<Point>())
        .collect::<PyResult<Vec<_>>>()?;
    coords.pop();
    Ok(coords)
}
fn push_polygon(
    py: Python<'_>,
    output: &Bound<'_, PyList>,
    polygon: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let coords = ring_coords(&polygon.getattr("exterior")?)?;
    let Some(id) = push_ring(py, output, coords, false, None)? else {
        return Ok(());
    };
    for ring in polygon.getattr("interiors")?.try_iter()? {
        push_ring(py, output, ring_coords(&ring?)?, true, Some(id))?;
    }
    Ok(())
}
fn walk(py: Python<'_>, output: &Bound<'_, PyList>, geom: &Bound<'_, PyAny>) -> PyResult<()> {
    let geom = union_valid(py, &vector_polygonal_union(py, geom)?.into_bound(py))?;
    match geom.getattr("geom_type")?.extract::<String>()?.as_str() {
        "Polygon" => push_polygon(py, output, &geom)?,
        "MultiPolygon" => {
            for part in geom.getattr("geoms")?.try_iter()? {
                push_polygon(py, output, &part?)?;
            }
        }
        "GeometryCollection" => {
            for child in geom.getattr("geoms")?.try_iter()? {
                walk(py, output, &child?)?;
            }
        }
        _ => {}
    }
    Ok(())
}
#[pyfunction]
pub fn vector_shapely_polygons(py: Python<'_>, result: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let output = PyList::empty(py);
    let geom = union_valid(py, &vector_polygonal_union(py, result)?.into_bound(py))?;
    if !geom.getattr("is_empty")?.is_truthy()? {
        walk(py, &output, &geom)?;
    }
    Ok(output.into_any().unbind())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_hit_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(vector_small_inner, m)?)?;
    m.add_function(wrap_pyfunction!(vector_ring_coords, m)?)?;
    m.add_function(wrap_pyfunction!(vector_ring_dedupe, m)?)?;
    m.add_function(wrap_pyfunction!(vector_signed_area, m)?)?;
    m.add_function(wrap_pyfunction!(vector_usable_coords, m)?)?;
    m.add_function(wrap_pyfunction!(vector_polygon, m)?)?;
    m.add_function(wrap_pyfunction!(vector_footprint, m)?)?;
    m.add_function(wrap_pyfunction!(vector_subtree, m)?)?;
    m.add_function(wrap_pyfunction!(vector_region, m)?)?;
    m.add_function(wrap_pyfunction!(vector_polygonal_union, m)?)?;
    m.add_function(wrap_pyfunction!(vector_area_components, m)?)?;
    m.add_function(wrap_pyfunction!(vector_shapely_polygons, m)?)?;
    Ok(())
}
fn small_parts(py: Python<'_>, geometry: &Bound<'_, PyAny>, min_area: f64) -> PyResult<bool> {
    let parts = vector_area_components(py, geometry)?.into_bound(py);
    if parts.len()? == 0 {
        return Ok(false);
    }
    for part in parts.try_iter()? {
        if part?
            .getattr("area")?
            .extract::<f64>()?
            .partial_cmp(&min_area)
            != Some(std::cmp::Ordering::Less)
        {
            return Ok(false);
        }
    }
    Ok(true)
}
#[pyfunction]
fn vector_small_inner(
    polygons: &Bound<'_, PyDict>,
    children: &Bound<'_, PyDict>,
    candidate: &Bound<'_, PyAny>,
    min_area: f64,
) -> PyResult<bool> {
    use std::collections::BTreeSet;
    let py = polygons.py();
    let shapely = py.import("shapely")?;
    let valid = shapely.getattr("make_valid")?;
    if candidate.getattr("is_empty")?.is_truthy()? {
        return Ok(false);
    }
    let components = vector_area_components(py, &valid.call1((candidate,))?)?.into_bound(py);
    if components.len()? == 0 {
        return Ok(false);
    }
    for component in components.try_iter()? {
        if component?.getattr("area")?.extract::<f64>()? >= min_area {
            return Ok(false);
        }
    }
    let candidate = shapely.call_method1("unary_union", (components,))?;
    let mut roots = vec![];
    for (id, p) in polygons.iter() {
        if !p.getattr("is_hole")?.is_truthy()?
            && p.getattr("parent_id")?.is_none()
            && !p.getattr("category")?.eq("via")?
            && !p.getattr("shape_hint")?.eq("box")?
            && p.getattr("points")?.len()? >= 3
        {
            roots.push(id.extract::<i64>()?);
        }
    }
    roots.sort_unstable();
    for root in roots {
        let mut family = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if !polygons.contains(id)? || !family.insert(id) {
                continue;
            }
            if let Some(ids) = children.get_item(id)? {
                pending.extend(
                    ids.try_iter()?
                        .map(|v| v?.extract::<i64>())
                        .collect::<PyResult<Vec<_>>>()?,
                );
            }
        }
        let family = PyList::new(py, family)?;
        let metal =
            match vector_region(py, polygons, family.as_any()).and_then(|g| valid.call1((g,))) {
                Ok(g) => g,
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) => {
                    py.import("logging")?
                        .call_method1("getLogger", ("contour.graphics.brush_vector",))?
                        .call_method1(
                            "debug",
                            ("Skipped invalid candidate region: %s", e.to_string()),
                        )?;
                    continue;
                }
                Err(e) => return Err(e),
            };
        if metal.getattr("is_empty")?.is_truthy()? {
            continue;
        }
        if metal
            .call_method1("intersects", (&candidate,))?
            .is_truthy()?
        {
            let carved = valid.call1((metal.call_method1("intersection", (&candidate,))?,))?;
            if small_parts(py, &carved, min_area)? {
                return Ok(true);
            }
        }
        let points = polygons
            .get_item(root)?
            .unwrap()
            .getattr("points")?
            .extract()?;
        let envelope = match vector_footprint(py, points, None).and_then(|g| valid.call1((g,))) {
            Ok(g) => g,
            Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                py.import("logging")?
                    .call_method1("getLogger", ("contour.graphics.brush_vector",))?
                    .call_method1(
                        "debug",
                        ("Skipped invalid candidate footprint: %s", e.to_string()),
                    )?;
                continue;
            }
            Err(e) => return Err(e),
        };
        if envelope.getattr("is_empty")?.is_truthy()? {
            continue;
        }
        let void = valid.call1((envelope.call_method1("difference", (&metal,))?,))?;
        if !void.getattr("is_empty")?.is_truthy()?
            && void
                .call_method1("intersects", (&candidate,))?
                .is_truthy()?
        {
            let touch = valid.call1((void.call_method1("intersection", (&candidate,))?,))?;
            if small_parts(py, &touch, min_area)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
#[pyfunction]
fn vector_hit_geometry(py: Python<'_>, points: Vec<Point>) -> PyResult<Bound<'_, PyAny>> {
    let polygon = py
        .import("shapely.geometry")?
        .call_method1("Polygon", (points,))?;
    py.import("shapely")?.call_method1("make_valid", (polygon,))
}
