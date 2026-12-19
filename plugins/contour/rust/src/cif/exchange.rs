//! Integer pixel conventions shared by CV records and the editor.
use super::{rounded, Point, Ring};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::collections::HashMap;

type Bounds = (f64, f64, f64, f64);
type PixelBox = (i64, i64, i64, i64);
type Item<'py> = Bound<'py, PyAny>;

#[pyfunction]
fn cv_box(bounds: Bounds) -> PyResult<PixelBox> {
    let (a, b, c, d) = bounds;
    let x = rounded(a)?;
    let y = rounded(b)?;
    let w = rounded(c)?.saturating_sub(x).max(1);
    let h = rounded(d)?.saturating_sub(y).max(1);
    Ok((x.saturating_add(w / 2), y.saturating_add(h / 2), w, h))
}

#[pyfunction]
fn pixel_bounds(center: f64, size: f64) -> PyResult<Point> {
    let extent = rounded(size)?.max(1);
    let start = rounded(center)?.saturating_sub(extent / 2);
    Ok((start as f64, start.saturating_add(extent) as f64))
}

#[pyfunction]
fn polygon_bounds(poly: &Item<'_>) -> PyResult<Bounds> {
    let points = poly.getattr("points")?.extract::<Ring>()?;
    if points.is_empty() {
        let (x, y, w, h) = poly.getattr("bbox")?.extract::<Bounds>()?;
        return Ok((x, y, x + w, y + h));
    }
    let (mut l, mut t) = points[0];
    let (mut r, mut b) = (l, t);
    for (x, y) in points {
        l = l.min(x);
        r = r.max(x);
        t = t.min(y);
        b = b.max(y);
    }
    Ok((l, t, r, b))
}

#[pyfunction]
fn cv_ring(points: Ring) -> PyResult<Vec<Vec<i64>>> {
    let mut ring = Vec::with_capacity(points.len() + 1);
    for (x, y) in points {
        ring.push(vec![rounded(x)?, rounded(y)?]);
    }
    if ring.first() != ring.last() {
        ring.push(ring[0].clone());
    }
    Ok(ring)
}

#[pyfunction]
fn cv_record<'py>(
    py: Python<'py>,
    p: &Item<'py>,
    holes: Vec<Item<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let via = p.getattr("category")?.eq("via")?;
    let is_box = via || p.getattr("shape_hint")?.eq("box")?;
    out.set_item("type", if is_box { "Point" } else { "Polygon" })?;
    out.set_item("id", p.getattr("id")?)?;
    if is_box {
        let bounds = polygon_bounds(p)?;
        if via {
            let (cx, cy, w, h) = cv_box(bounds)?;
            out.set_item("shape", "ellipse")?;
            out.set_item("center", vec![cx, cy])?;
            out.set_item("diagonals", vec![w, h])?;
        } else {
            let (l, t, r, b) = bounds;
            out.set_item("shape", "rectangle")?;
            out.set_item(
                "coordinates",
                vec![rounded(l)?, rounded(t)?, rounded(r)?, rounded(b)?],
            )?;
        }
    } else {
        let mut coords = vec![cv_ring(p.getattr("points")?.extract()?)?];
        for hole in holes {
            let ring = hole.getattr("points")?;
            if ring.len()? >= 3 {
                coords.push(cv_ring(ring.extract()?)?);
            }
        }
        out.set_item("coordinates", coords)?;
    }
    Ok(out)
}

type Members<'py> = Vec<(i64, Item<'py>)>;
struct Families<'py> {
    roots: Members<'py>,
    orphans: Members<'py>,
    holes: HashMap<i64, Members<'py>>,
}

fn families<'py>(polygons: &Item<'py>) -> PyResult<Families<'py>> {
    let mut roots = Vec::new();
    let mut orphans = Vec::new();
    let mut holes: HashMap<i64, Vec<(i64, Item<'py>)>> = HashMap::new();
    for p in polygons.try_iter()? {
        let poly = p?;
        let id = poly.getattr("id")?.extract::<i64>()?;
        if poly.getattr("is_hole")?.is_truthy()? {
            if let Some(parent) = poly.getattr("parent_id")?.extract::<Option<i64>>()? {
                holes.entry(parent).or_default().push((id, poly));
            } else {
                orphans.push((id, poly));
            }
        } else {
            roots.push((id, poly));
        }
    }
    roots.sort_by_key(|p| p.0);
    orphans.sort_by_key(|p| p.0);
    for family in holes.values_mut() {
        family.sort_by_key(|p| p.0);
    }
    Ok(Families {
        roots,
        orphans,
        holes,
    })
}

#[pyfunction]
fn cv_records<'py>(py: Python<'py>, polygons: &Item<'py>) -> PyResult<Bound<'py, PyList>> {
    let Families {
        roots,
        orphans,
        holes,
    } = families(polygons)?;
    let result = PyList::empty(py);
    for (id, poly) in roots {
        let children = holes
            .get(&id)
            .into_iter()
            .flatten()
            .map(|(_, h)| h.clone())
            .collect();
        result.append(cv_record(py, &poly, children)?)?;
    }
    for (_, poly) in orphans {
        result.append(cv_record(py, &poly, Vec::new())?)?;
    }
    Ok(result)
}

#[pyfunction]
fn translated_contour(contour: &Item<'_>, offset: Point) -> PyResult<Ring> {
    let pts = contour
        .call_method1("reshape", (-1, 2))?
        .call_method0("tolist")?
        .extract::<Ring>()?;
    Ok(pts
        .into_iter()
        .map(|(x, y)| (x + offset.0, y + offset.1))
        .collect())
}

#[pyfunction]
fn svg_ellipse(poly: &Item<'_>) -> PyResult<Bounds> {
    let (l, t, r, b) = polygon_bounds(poly)?;
    Ok((
        (l + r) / 2.,
        (t + b) / 2.,
        ((r - l) / 2.).max(0.5),
        ((b - t) / 2.).max(0.5),
    ))
}

#[pyfunction]
fn cif_body<'py>(
    py: Python<'py>,
    polygons: &Item<'py>,
    size: (i64, i64),
    window: i64,
    note_phase: &Item<'py>,
    note_target: &Item<'py>,
) -> PyResult<String> {
    let Families {
        roots,
        orphans,
        holes,
    } = families(polygons)?;
    let mut body = String::new();
    let mut emit = |points: Ring, is_box: bool| -> PyResult<()> {
        let line = super::cif_line(points, is_box, size.0, size.1)?;
        if !line.is_empty() {
            body.push_str(&line);
            body.push('\n');
        }
        Ok(())
    };
    for (id, poly) in roots {
        let is_box = poly.getattr("shape_hint")?.eq("box")?;
        let via = poly.getattr("category")?.eq("via")?;
        let Some(children) = holes.get(&id).filter(|_| !is_box && !via) else {
            emit(poly.getattr("points")?.extract()?, is_box)?;
            continue;
        };
        let children = PyList::new(py, children.iter().map(|(_, child)| child))?;
        for family in super::topology::cif_connected(py, poly, children)?.iter() {
            let (outer, holes): (Item<'py>, Bound<'py, PyList>) = family.extract()?;
            let mut points = outer.getattr("points")?.extract::<Ring>()?;
            if !holes.is_empty() {
                let holes = holes
                    .iter()
                    .map(|h| Ok((h.getattr("id")?.extract()?, h.getattr("points")?.extract()?)))
                    .collect::<PyResult<_>>()?;
                points = crate::geometry::normalize_ring(super::cif_encode_holes(
                    py,
                    points,
                    outer.getattr("id")?.extract()?,
                    holes,
                    window,
                    note_phase,
                    note_target,
                )?)?;
            }
            emit(points, false)?;
        }
    }
    for (_, orphan) in orphans {
        emit(
            orphan.getattr("points")?.extract()?,
            orphan.getattr("shape_hint")?.eq("box")?,
        )?;
    }
    Ok(body)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(svg_ellipse, m)?)?;
    m.add_function(wrap_pyfunction!(cif_body, m)?)?;
    m.add_function(wrap_pyfunction!(cv_record, m)?)?;
    m.add_function(wrap_pyfunction!(cv_records, m)?)?;
    m.add_function(wrap_pyfunction!(polygon_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(cv_box, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(cv_ring, m)?)?;
    m.add_function(wrap_pyfunction!(translated_contour, m)?)?;
    Ok(())
}
