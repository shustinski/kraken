//! Raster placement and family diagnosis. QPainter provides winding-fill
//! masks, preserving its exact pixel-coverage rule for keyhole boundaries.
use super::{duplicate, Ring};
use crate::geometry::integer_points;
use pyo3::{
    prelude::*,
    types::{PyInt, PyList, PySlice},
};
use std::collections::{HashMap, HashSet};

type Object<'py> = Bound<'py, PyAny>;
type Bbox = (i64, i64, i64, i64);
type Pixel = (i64, i64);
type Issue = (i64, Vec<i64>, usize);
type Analysis = (Vec<Issue>, usize, usize);
type Stats = (usize, usize, usize, usize, usize, usize, usize, bool);

#[pyfunction]
fn clean_ring<'py>(py: Python<'py>, points: &Object<'py>) -> PyResult<Bound<'py, PyList>> {
    if points.is_empty()? {
        return Ok(PyList::empty(py));
    }
    let first = points.get_item(0)?;
    let integer = first.get_item(0)?.is_instance_of::<PyInt>()
        && first.get_item(1)?.is_instance_of::<PyInt>();
    let mut ring = points.extract::<Ring>()?;
    if integer {
        for (x, y) in &mut ring {
            *x = x.trunc();
            *y = y.trunc();
        }
    }
    let ring = super::dedupe(ring);
    if integer {
        PyList::new(py, ring.into_iter().map(|(x, y)| (x as i64, y as i64)))
    } else {
        PyList::new(py, ring)
    }
}

#[pyfunction]
fn cif_retraces(ring: Ring) -> bool {
    ring.len() >= 3 && ring.last() == ring.get(1)
}
#[pyfunction]
fn cif_simple_hole(ring: Ring) -> bool {
    ring.len() >= 3 && ring.last() != ring.get(1) && !duplicate(&ring)
}

#[pyfunction]
fn repeated_coordinate(points: Ring) -> bool {
    duplicate(&points)
}

#[pyfunction]
fn local_vertices<'py>(
    py: Python<'py>,
    points: Ring,
    left: i64,
    top: i64,
) -> PyResult<Object<'py>> {
    let coords = points
        .into_iter()
        .map(|(x, y)| {
            (
                (x - left as f64).round_ties_even() as i64,
                (y - top as f64).round_ties_even() as i64,
            )
        })
        .collect::<Vec<_>>();
    let np = py.import("numpy")?;
    np.call_method1("array", (coords, np.getattr("int32")?))
}

#[pyfunction]
fn winding_path<'py>(py: Python<'py>, points: &Object<'py>) -> PyResult<(Vec<Pixel>, Bbox)> {
    let data = integer_points(py, clean_ring(py, points)?.as_any())?.extract::<Vec<Pixel>>()?;
    if data.len() < 3 {
        return Ok((vec![], (0, 0, 1, 1)));
    }
    let (mut left, mut top) = data[0];
    let (mut right, mut bottom) = data[0];
    for &(x, y) in &data {
        left = left.min(x);
        right = right.max(x);
        top = top.min(y);
        bottom = bottom.max(y);
    }
    let width = right.saturating_sub(left).saturating_add(1);
    let height = bottom.saturating_sub(top).saturating_add(1);
    if width > i32::MAX as i64 || height > i32::MAX as i64 {
        return Err(pyo3::exceptions::PyOverflowError::new_err(
            "CIF ring exceeds QImage dimensions",
        ));
    }
    let local = data.into_iter().map(|(x, y)| (x - left, y - top)).collect();
    Ok((local, (left, top, width, height)))
}

#[pyfunction]
fn stamp_winding<'py>(
    py: Python<'py>,
    mask: &Object<'py>,
    paint: &Object<'py>,
    offset: (isize, isize),
    value: i64,
) -> PyResult<()> {
    let shape = mask.getattr("shape")?;
    let (h, w) = paint.getattr("shape")?.extract::<(isize, isize)>()?;
    let (x, y) = offset;
    let a = x.max(0);
    let b = y.max(0);
    let r = x.saturating_add(w).min(shape.get_item(1)?.extract()?);
    let t = y.saturating_add(h).min(shape.get_item(0)?.extract()?);
    if a >= r || b >= t {
        return Ok(());
    }
    let span = |a, b| PySlice::new(py, a, b, 1);
    let target = mask.get_item((span(b, t), span(a, r)))?;
    let source = paint.get_item((span(b - y, t - y), span(a - x, r - x)))?;
    target.set_item(source.call_method1("__gt__", (0,))?, value)
}

#[pyfunction]
fn uses_authored_ring(py: Python<'_>, polygon: &Object<'_>) -> PyResult<bool> {
    if polygon.getattr("is_hole")?.is_truthy()? {
        return Ok(false);
    }
    let ring = polygon.getattr("cif_paint_ring")?;
    if ring.is_empty()? {
        return Ok(false);
    }
    integer_points(py, &ring)?.ne(integer_points(py, &polygon.getattr("points")?)?)
}

#[pyfunction]
fn winding_layer<'py>(
    py: Python<'py>,
    size: Pixel,
    polygons: &Object<'py>,
    paint: &Object<'py>,
) -> PyResult<Object<'py>> {
    let np = py.import("numpy")?;
    let mask = np.call_method1("zeros", ((size.1, size.0), np.getattr("uint8")?))?;
    for polygon in polygons.try_iter()? {
        let p = polygon?;
        if p.getattr("is_hole")?.is_truthy()? {
            continue;
        }
        let ring = if uses_authored_ring(py, &p)? {
            "cif_paint_ring"
        } else {
            "points"
        };
        let (local, x, y) = paint
            .call1((p.getattr(ring)?,))?
            .extract::<(Object<'_>, isize, isize)>()?;
        stamp_winding(py, &mask, &local, (x, y), 255)?;
    }
    Ok(mask)
}

#[pyfunction]
fn hole_center(bbox: Bbox) -> Pixel {
    let (x, y, w, h) = bbox;
    (
        (x as f64 + w as f64 / 2.).round_ties_even() as i64,
        (y as f64 + h as f64 / 2.).round_ties_even() as i64,
    )
}

#[pyfunction]
fn mask_sample(mask: &Object<'_>, origin: Pixel, point: Pixel) -> PyResult<bool> {
    let (x, y) = (
        point.0.saturating_sub(origin.0),
        point.1.saturating_sub(origin.1),
    );
    let (h, w) = mask.getattr("shape")?.extract::<Pixel>()?;
    if x < 0 || y < 0 || x >= w || y >= h {
        return Ok(false);
    }
    mask.get_item((y, x))?.gt(0)
}

#[pyfunction]
fn filled_hole_count(
    holes: &Object<'_>,
    cutout: &Object<'_>,
    paint: &Object<'_>,
) -> PyResult<usize> {
    let mut count = 0;
    for hole in holes.try_iter()? {
        let center = hole_center(hole?.getattr("bbox")?.extract()?);
        if !mask_sample(cutout, (0, 0), center)? && mask_sample(paint, (0, 0), center)? {
            count += 1;
        }
    }
    Ok(count)
}

#[pyfunction]
fn keyhole_slot(ring: &Object<'_>, holes: &Object<'_>, render: &Object<'_>) -> PyResult<bool> {
    if holes.len()? != 1 || ring.is_empty()? || !duplicate(&super::dedupe(ring.extract()?)) {
        return Ok(false);
    }
    let center = hole_center(holes.get_item(0)?.getattr("bbox")?.extract()?);
    let (mask, x, y) = render.call1((ring,))?.extract::<(Object<'_>, i64, i64)>()?;
    mask_sample(&mask, (x, y), center)
}

#[pyfunction]
fn analyze_families(
    py: Python<'_>,
    polygons: &Bound<'_, PyList>,
    render: &Object<'_>,
    render_family: &Object<'_>,
) -> PyResult<Analysis> {
    let mut families = HashMap::new();
    for p in polygons.iter() {
        if p.getattr("is_hole")?.is_truthy()? {
            if let Some(id) = p.getattr("parent_id")?.extract::<Option<i64>>()? {
                families
                    .entry(id)
                    .or_insert_with(|| PyList::empty(py))
                    .append(p)?;
            }
        }
    }
    let mut checked = 0;
    let mut skipped = 0;
    let mut issues = Vec::new();
    for outer in polygons.iter() {
        let id = outer.getattr("id")?.extract::<i64>()?;
        let Some(holes) = families.get(&id) else {
            continue;
        };
        if !uses_authored_ring(py, &outer)? {
            continue;
        }
        checked += 1;
        if keyhole_slot(&outer.getattr("cif_paint_ring")?, holes.as_any(), render)? {
            skipped += 1;
            continue;
        }
        let (cut, paint) = render_family
            .call1((outer, holes))?
            .extract::<(Object<'_>, Object<'_>)>()?;
        let count = filled_hole_count(holes.as_any(), &cut, &paint)?;
        if count > 0 {
            let ids = holes
                .iter()
                .map(|h| h.getattr("id")?.extract())
                .collect::<PyResult<Vec<i64>>>()?;
            issues.push((id, ids, count));
        }
    }
    Ok((issues, checked, skipped))
}

#[pyfunction]
fn apply_family_fixes<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyList>,
    ids: Vec<i64>,
) -> PyResult<(Bound<'py, PyList>, bool)> {
    let ids: HashSet<i64> = ids.into_iter().collect();
    let result = PyList::empty(py);
    let mut changed = false;
    for p in source.iter() {
        let clone = p.call_method0("clone")?;
        if ids.contains(&p.getattr("id")?.extract::<i64>()?) && uses_authored_ring(py, &p)? {
            clone.setattr("cif_paint_ring", p.getattr("points")?.call_method0("copy")?)?;
            changed = true;
        }
        result.append(clone)?;
    }
    Ok((result, changed))
}

/// Qt and synchronous callers share ordered progress, early cancellation
/// and counting. A completed frame need not be retained by the scheduler.
#[pyfunction]
#[pyo3(signature=(items,process,event,publish))]
fn repair_cif_batch(
    items: &Object<'_>,
    process: &Object<'_>,
    event: Option<&Object<'_>>,
    publish: Option<&Object<'_>>,
) -> PyResult<Stats> {
    let stopped = || event.map_or(Ok(false), |ev| ev.call_method0("is_set")?.is_truthy());
    let (mut done, mut checked, mut changed, mut families, mut holes, mut skipped) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut cancelled = false;
    for item in items.try_iter()? {
        if stopped()? {
            cancelled = true;
            break;
        }
        let row = process.call1((item?,))?;
        let n = |name: &str| row.getattr(name)?.extract::<usize>();
        done += 1;
        checked += n("checked_families")?;
        skipped += n("skipped_klayout_keyholes")?;
        if row.getattr("changed")?.is_truthy()? {
            changed += 1;
            families += n("fixed_families")?;
            holes += n("fixed_hole_regions")?;
        }
        if let Some(callback) = publish {
            callback.call1((done, row))?;
        }
    }
    Ok((
        done,
        checked,
        changed,
        families,
        holes,
        skipped,
        done - changed,
        cancelled || (publish.is_some() && stopped()?),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clean_ring, m)?)?;
    m.add_function(wrap_pyfunction!(cif_retraces, m)?)?;
    m.add_function(wrap_pyfunction!(cif_simple_hole, m)?)?;
    m.add_function(wrap_pyfunction!(repeated_coordinate, m)?)?;
    m.add_function(wrap_pyfunction!(local_vertices, m)?)?;
    m.add_function(wrap_pyfunction!(winding_path, m)?)?;
    m.add_function(wrap_pyfunction!(stamp_winding, m)?)?;
    m.add_function(wrap_pyfunction!(winding_layer, m)?)?;
    m.add_function(wrap_pyfunction!(uses_authored_ring, m)?)?;
    m.add_function(wrap_pyfunction!(hole_center, m)?)?;
    m.add_function(wrap_pyfunction!(mask_sample, m)?)?;
    m.add_function(wrap_pyfunction!(keyhole_slot, m)?)?;
    m.add_function(wrap_pyfunction!(filled_hole_count, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_families, m)?)?;
    m.add_function(wrap_pyfunction!(apply_family_fixes, m)?)?;
    m.add_function(wrap_pyfunction!(repair_cif_batch, m)?)
}
