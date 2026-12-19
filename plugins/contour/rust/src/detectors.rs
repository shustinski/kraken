mod evidence;
mod spatial;
mod terminals;
mod trace;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::HashMap;
type XY = (f64, f64);
fn axis(p: XY, a: usize) -> f64 {
    if a == 0 {
        p.0
    } else {
        p.1
    }
}
fn centers(d: &Bound<'_, PyDict>) -> PyResult<Vec<(i64, XY)>> {
    d.iter()
        .map(|(k, v)| Ok((k.extract()?, v.extract()?)))
        .collect()
}
#[pyfunction]
fn topology_rows(centres: &Bound<'_, PyDict>, a: usize, tolerance: f64) -> PyResult<Vec<Vec<i64>>> {
    if a > 1 {
        return Err(PyValueError::new_err("axis must be 0 or 1"));
    }
    let points = centers(centres)?;
    let lookup: HashMap<_, _> = points.iter().copied().collect();
    let mut order = points;
    order.sort_by(|x, y| {
        axis(x.1, 1 - a)
            .partial_cmp(&axis(y.1, 1 - a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rows = vec![];
    let mut row = vec![];
    let mut anchor = 0.;
    for (key, p) in order {
        let transverse = axis(p, 1 - a);
        if !row.is_empty() && transverse - anchor > tolerance {
            row.sort_by(|x, y| {
                axis(lookup[x], a)
                    .partial_cmp(&axis(lookup[y], a))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            rows.push(row);
            row = vec![];
        }
        if row.is_empty() {
            anchor = transverse;
        }
        row.push(key);
    }
    if !row.is_empty() {
        row.sort_by(|x, y| {
            axis(lookup[x], a)
                .partial_cmp(&axis(lookup[y], a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows.push(row);
    }
    Ok(rows)
}
#[pyfunction]
fn topology_surplus(
    row: Vec<i64>,
    projected: HashMap<i64, XY>,
    a: usize,
) -> PyResult<Vec<(i64, f64)>> {
    let mut out = vec![];
    for i in 2..row.len().saturating_sub(2) {
        let p: Vec<_> = row[i - 2..i + 3]
            .iter()
            .map(|k| {
                projected
                    .get(k)
                    .map(|p| axis(*p, a))
                    .ok_or_else(|| PyKeyError::new_err(*k))
            })
            .collect::<PyResult<_>>()?;
        let pitch = p[3] - p[1];
        if pitch > 0.
            && ((p[1] - p[0]) - pitch)
                .abs()
                .max(((p[4] - p[3]) - pitch).abs())
                < 0.075 * pitch
        {
            out.push((row[i], pitch));
        }
    }
    Ok(out)
}
#[pyfunction]
fn topology_array_sites(
    row: Vec<i64>,
    centres: HashMap<i64, XY>,
    projected: HashMap<i64, XY>,
    a: usize,
) -> PyResult<Vec<(XY, f64, usize, i64)>> {
    let positions: Vec<_> = row
        .iter()
        .map(|k| {
            projected
                .get(k)
                .map(|p| axis(*p, a))
                .ok_or_else(|| PyKeyError::new_err(*k))
        })
        .collect::<PyResult<_>>()?;
    let mut out = vec![];
    for (i, left) in row.iter().enumerate() {
        for j in [i + 1, i + 2] {
            if j >= row.len() {
                continue;
            }
            let pitch = (positions[j] - positions[i]) / 2.;
            if pitch <= 0. {
                continue;
            }
            let mut neighbors = vec![];
            if i > 0 {
                neighbors.push(positions[i] - positions[i - 1]);
            }
            if j + 1 < row.len() {
                neighbors.push(positions[j + 1] - positions[j]);
            }
            let support = neighbors
                .iter()
                .filter(|step| (**step - pitch).abs() <= 0.075 * pitch)
                .count();
            if support > 0 {
                let l = centres
                    .get(left)
                    .ok_or_else(|| PyKeyError::new_err(*left))?;
                let r = centres
                    .get(&row[j])
                    .ok_or_else(|| PyKeyError::new_err(row[j]))?;
                out.push((((l.0 + r.0) / 2., (l.1 + r.1) / 2.), pitch, support, *left));
            }
        }
    }
    Ok(out)
}
#[pyfunction]
fn trace_query<'py>(
    py: Python<'py>,
    index: &Bound<'py, PyAny>,
    layer: &str,
    geometry: Bound<'py, PyAny>,
    distance: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    if !distance.is_finite() || distance < 0. {
        return Err(PyValueError::new_err(
            "Query distance must be finite and nonnegative",
        ));
    }
    let mut out = vec![];
    if geometry.getattr("is_empty")?.is_truthy()? {
        return PyTuple::new(py, out);
    }
    let bounds = if distance == 0. {
        geometry.clone()
    } else {
        let (l, t, r, b): (f64, f64, f64, f64) = geometry.getattr("bounds")?.extract()?;
        py.import("shapely")?.getattr("box")?.call1((
            l - distance,
            t - distance,
            r + distance,
            b + distance,
        ))?
    };
    for obj in index
        .call_method1("_candidates", (layer, bounds))?
        .try_iter()?
    {
        let obj = obj?;
        let shape = obj.getattr("geometry")?;
        let hit = if distance == 0. {
            geometry.call_method1("intersects", (shape,))?
        } else {
            geometry.call_method1("dwithin", (shape, distance))?
        };
        if hit.is_truthy()? {
            out.push(obj);
        }
    }
    PyTuple::new(py, out)
}
#[pyfunction]
fn topology_parts<'py>(py: Python<'py>, shape: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    fn add(g: Bound<'_, PyAny>, out: &Bound<'_, PyList>) -> PyResult<()> {
        if g.getattr("geom_type")?.extract::<String>()? == "Polygon" {
            if !g.getattr("is_empty")?.is_truthy()? {
                out.append(g)?;
            }
        } else if g.hasattr("geoms")? {
            for part in g.getattr("geoms")?.try_iter()? {
                add(part?, out)?;
            }
        }
        Ok(())
    }
    let out = PyList::empty(py);
    add(shape, &out)?;
    Ok(out)
}
#[pyfunction]
fn topology_edges<'py>(
    py: Python<'py>,
    key: i64,
    polygon: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let simple = polygon.call_method1("simplify", (1e-7,))?;
    let edge = py.import("contour.topology_detectors")?.getattr("_Edge")?;
    let hypot = py.import("math")?.getattr("hypot")?;
    let mut rings = vec![simple.getattr("exterior")?];
    for r in simple.getattr("interiors")?.try_iter()? {
        rings.push(r?);
    }
    let result = PyList::empty(py);
    for (ri, ring) in rings.iter().enumerate() {
        let mut v: Vec<XY> = ring.getattr("coords")?.extract()?;
        v.pop();
        let side = if ring.getattr("is_ccw")?.is_truthy()? == (ri == 0) {
            1.
        } else {
            -1.
        };
        for i in 0..v.len() {
            let start = v[i];
            let end = v[(i + 1) % v.len()];
            let (dx, dy) = (end.0 - start.0, end.1 - start.1);
            let len: f64 = hypot.call1((dx, dy))?.extract()?;
            if len == 0. {
                continue;
            }
            let (ux, uy) = (dx / len, dy / len);
            let (nx, ny) = (side * uy, -side * ux);
            let prev = v[(i + v.len() - 1) % v.len()];
            let follow = v[(i + 2) % v.len()];
            let depth = ((start.0 - prev.0) * nx + (start.1 - prev.1) * ny)
                .min((end.0 - follow.0) * nx + (end.1 - follow.1) * ny);
            result.append(edge.call1((
                key,
                start,
                end,
                ux,
                uy,
                nx,
                ny,
                len,
                depth >= 1.15 * len,
            ))?)?;
        }
    }
    Ok(result)
}
#[pyfunction]
fn topology_gap<'py>(
    py: Python<'py>,
    layer: &str,
    tip: Bound<'py, PyAny>,
    facing: Bound<'py, PyAny>,
    max_gap: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let tid: i64 = tip.getattr("polygon_id")?.extract()?;
    let fid: i64 = facing.getattr("polygon_id")?.extract()?;
    let tx: f64 = tip.getattr("nx")?.extract()?;
    let ty: f64 = tip.getattr("ny")?.extract()?;
    let fx: f64 = facing.getattr("nx")?.extract()?;
    let fy: f64 = facing.getattr("ny")?.extract()?;
    if tid == fid || tx * fx + ty * fy > -0.96 {
        return Ok(None);
    }
    let mut points: Vec<XY> = vec![
        spatial::edge_project(&tip, facing.getattr("start")?.extract()?)?,
        spatial::edge_project(&tip, facing.getattr("end")?.extract()?)?,
    ];
    points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ((x1, y1), (x2, y2)) = (points[0], points[1]);
    let len: f64 = tip.getattr("length")?.extract()?;
    let (left, right) = (0f64.max(x1), len.min(x2));
    let overlap = (right - left) / len;
    if overlap < 0.75 || x2 == x1 {
        return Ok(None);
    }
    let slope = (y2 - y1) / (x2 - x1);
    let (near, far) = (y1 + slope * (left - x1), y1 + slope * (right - x1));
    if near.min(far) <= 0. || near.max(far) > max_gap {
        return Ok(None);
    }
    let flen: f64 = facing.getattr("length")?.extract()?;
    let kind = if facing.getattr("is_end")?.is_truthy()? && (right - left) / flen >= 0.75 {
        "collinear_gap"
    } else if x1 <= -0.2 * len && x2 >= 1.2 * len {
        "t_gap"
    } else {
        return Ok(None);
    };
    let epsilon = near.min(far).min(len) * 1e-7;
    let mut coords = vec![];
    for (a, b) in [
        (left, -epsilon),
        (right, -epsilon),
        (right, far + epsilon),
        (left, near + epsilon),
    ] {
        coords.push(spatial::edge_point(&tip, a, b)?);
    }
    let patch = py
        .import("shapely.geometry")?
        .getattr("Polygon")?
        .call1((coords,))?;
    let gap = (near + far) / 2.;
    let score = 0.66 + 0.19 * overlap + 0.12 * (1. - gap / max_gap);
    let evidence = PyDict::new(py);
    evidence.set_item("gap", gap)?;
    evidence.set_item("end_width", len)?;
    evidence.set_item("overlap_fraction", overlap)?;
    Ok(Some(
        py.import("contour.topology_detectors")?
            .getattr("TopologyFinding")?
            .call1((
                kind,
                layer,
                patch.getattr("centroid")?.getattr("coords")?.get_item(0)?,
                (tid.min(fid), tid.max(fid)),
                score,
                evidence,
                patch,
            ))?,
    ))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    spatial::register(m)?;
    trace::register(m)?;
    m.add_function(wrap_pyfunction!(terminals::terminal_transform, m)?)?;
    m.add_function(wrap_pyfunction!(terminals::terminal_mask, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::evidence_rotations, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::evidence_anchor_key, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::evidence_match, m)?)?;

    m.add_function(wrap_pyfunction!(trace::preview_change, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::peer_differences_iter, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::reference_differences_iter, m)?)?;
    m.add_function(wrap_pyfunction!(detect_topology, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::find_cell_instances, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::transfer_pins, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::evidence_groups, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::cell_matches, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::evidence_assess, m)?)?;

    m.add_function(wrap_pyfunction!(topology_vias, m)?)?;
    m.add_function(wrap_pyfunction!(topology_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(topology_array_coordinates, m)?)?;
    m.add_function(wrap_pyfunction!(topology_bridges, m)?)?;
    m.add_function(wrap_pyfunction!(topology_separate_bridge, m)?)?;
    m.add_function(wrap_pyfunction!(topology_wires, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::context_iou, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::orientations, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::indexed_hits, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::indexed_crop, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::mask_occupancy, m)?)?;
    m.add_function(wrap_pyfunction!(evidence::seam_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(terminals::terminal_predictions, m)?)?;
    m.add_function(wrap_pyfunction!(topology_rows, m)?)?;
    m.add_function(wrap_pyfunction!(topology_surplus, m)?)?;
    m.add_function(wrap_pyfunction!(topology_array_sites, m)?)?;
    m.add_function(wrap_pyfunction!(trace_query, m)?)?;
    m.add_function(wrap_pyfunction!(topology_parts, m)?)?;
    m.add_function(wrap_pyfunction!(topology_edges, m)?)?;
    m.add_function(wrap_pyfunction!(topology_gap, m)?)?;
    Ok(())
}

fn cancelled(callback: &Bound<'_, PyAny>) -> PyResult<()> {
    if callback.call0()?.is_truthy()? {
        return Err(PyErr::from_value(
            callback
                .py()
                .import("concurrent.futures")?
                .getattr("CancelledError")?
                .call0()?,
        ));
    }
    Ok(())
}
fn area(g: &Bound<'_, PyAny>) -> PyResult<f64> {
    g.getattr("area")?.extract()
}
fn buffer<'py>(g: &Bound<'py, PyAny>, distance: f64) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(g.py());
    kw.set_item("join_style", "mitre")?;
    g.call_method("buffer", (distance,), Some(&kw))
}
#[pyfunction]
fn topology_bridges<'py>(
    py: Python<'py>,
    layer: &str,
    key: i64,
    shape: Bound<'py, PyAny>,
    width: f64,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    let mut restored = vec![];
    for core in topology_parts(py, buffer(&shape, -width / 2.)?)?.iter() {
        if area(&core)? >= width * width {
            restored.push(buffer(&core, width / 2.)?.call_method1("intersection", (&shape,))?);
        }
    }
    if restored.len() < 2 {
        return Ok(out);
    }
    let shapely = py.import("shapely")?;
    let tree = shapely.getattr("STRtree")?.call1((&restored,))?;
    let remaining = shape.call_method1(
        "difference",
        (shapely.getattr("union_all")?.call1((restored,))?,),
    )?;
    let finding = py
        .import("contour.topology_detectors")?
        .getattr("TopologyFinding")?;
    let dist = py.import("math")?.getattr("dist")?;
    for neck in topology_parts(py, remaining)?.iter() {
        let kw = PyDict::new(py);
        kw.set_item("predicate", "dwithin")?;
        kw.set_item("distance", 1e-7 * width)?;
        if tree.call_method("query", (&neck,), Some(&kw))?.len()? < 2 {
            continue;
        }
        let rectangle = neck
            .getattr("minimum_rotated_rectangle")?
            .getattr("exterior")?
            .getattr("coords")?;
        let thickness = dist
            .call1((rectangle.get_item(0)?, rectangle.get_item(1)?))?
            .extract::<f64>()?
            .min(
                dist.call1((rectangle.get_item(1)?, rectangle.get_item(2)?))?
                    .extract()?,
            );
        if thickness > 0. && thickness <= width * (1. + 1e-7) {
            let evidence = PyDict::new(py);
            evidence.set_item("neck_width", thickness)?;
            out.append(
                finding.call1((
                    "narrow_bridge",
                    layer,
                    neck.call_method0("representative_point")?
                        .getattr("coords")?
                        .get_item(0)?,
                    (key,),
                    0.83 + 0.13 * (1. - thickness / width),
                    evidence,
                    neck,
                ))?,
            )?;
        }
    }
    Ok(out)
}
#[pyfunction]
fn topology_separate_bridge<'py>(
    py: Python<'py>,
    layer: &str,
    key: i64,
    part: Bound<'py, PyAny>,
    width: f64,
    neighbours: Vec<(i64, Bound<'py, PyAny>)>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    if neighbours.len() < 2
        || !buffer(&part, -width / 2.)?
            .getattr("is_empty")?
            .is_truthy()?
    {
        return Ok(out);
    }
    let clip = buffer(&part.getattr("envelope")?, 4. * width)?;
    let mut shapes = vec![part.clone()];
    for (_, s) in &neighbours {
        shapes.push(s.call_method1("intersection", (&clip,))?);
    }
    let material = py
        .import("shapely")?
        .getattr("union_all")?
        .call1((shapes,))?;
    for local in topology_parts(py, material)?.iter() {
        for finding in topology_bridges(py, layer, key, local, width)?.iter() {
            let patch = finding.getattr("patch")?;
            if !part.call_method1("covers", (&patch,))?.is_truthy()? {
                continue;
            }
            let mut occupied = false;
            for (_, s) in &neighbours {
                if area(&s.call_method1("intersection", (&patch,))?)? > 1e-8 * area(&patch)? {
                    occupied = true;
                    break;
                }
            }
            if !occupied {
                out.append(finding)?;
            }
        }
    }
    Ok(out)
}
#[pyfunction]
fn topology_wires<'py>(
    py: Python<'py>,
    layer: &str,
    metal: Bound<'py, PyAny>,
    max_gap: f64,
    width: f64,
    cancel: Bound<'py, PyAny>,
    terminal_edges: Option<Bound<'py, PyList>>,
) -> PyResult<Bound<'py, PyList>> {
    use pyo3::types::PySet;
    let out = PyList::empty(py);
    let ids: Vec<i64> = metal.getattr("ids")?.extract()?;
    let shapes: Vec<Bound<'py, PyAny>> = metal.getattr("shapes")?.extract()?;
    let mut edges = vec![];
    let finding = py
        .import("contour.topology_detectors")?
        .getattr("TopologyFinding")?;
    for (key, shape) in ids.iter().zip(shapes.iter()) {
        cancelled(&cancel)?;
        let mut neighbours = vec![];
        for pair in metal.call_method1("nearby", (shape,))?.try_iter()? {
            let pair = pair?;
            let other: i64 = pair.get_item(0)?.extract()?;
            if other != *key {
                neighbours.push((other, pair.get_item(1)?));
            }
        }
        for part in topology_parts(py, shape.clone())?.iter() {
            edges.extend(topology_edges(py, *key, part.clone())?.iter());
            out.call_method1(
                "extend",
                (topology_bridges(py, layer, *key, part.clone(), width)?,),
            )?;
            out.call_method1(
                "extend",
                (topology_separate_bridge(
                    py,
                    layer,
                    *key,
                    part,
                    width,
                    neighbours.clone(),
                )?,),
            )?;
        }
        for (other, geom) in &neighbours {
            if other <= key || !shape.call_method1("touches", (geom,))?.is_truthy()? {
                continue;
            }
            let contact = shape.call_method1("intersection", (geom,))?;
            let kind: String = contact.getattr("geom_type")?.extract()?;
            let points: Vec<_> = if kind == "Point" {
                vec![contact]
            } else if kind == "MultiPoint" {
                contact
                    .getattr("geoms")?
                    .try_iter()?
                    .collect::<PyResult<_>>()?
            } else {
                vec![]
            };
            for point in points {
                let evidence = PyDict::new(py);
                evidence.set_item("contact_area", 0.)?;
                out.append(finding.call1((
                    "point_touch",
                    layer,
                    point.getattr("coords")?.get_item(0)?,
                    (*key, *other),
                    0.95,
                    evidence,
                    point.call_method1("buffer", (width / 4.,))?,
                ))?)?;
            }
        }
    }
    let shapely = py.import("shapely")?;
    let mut lines = vec![];
    for edge in &edges {
        lines.push(
            shapely
                .getattr("LineString")?
                .call1((vec![edge.getattr("start")?, edge.getattr("end")?],))?,
        );
    }
    let tree = shapely.getattr("STRtree")?.call1((lines,))?;
    let found = PySet::empty(py)?;
    let round = py.import("builtins")?.getattr("round")?;
    for tip in &edges {
        if !tip.getattr("is_end")?.is_truthy()? {
            continue;
        }
        if let Some(ends) = &terminal_edges {
            ends.append(tip)?;
        }
        cancelled(&cancel)?;
        let window = shapely.getattr("Polygon")?.call1((vec![
            tip.getattr("start")?.extract::<XY>()?,
            tip.getattr("end")?.extract::<XY>()?,
            spatial::edge_point(tip, tip.getattr("length")?.extract()?, max_gap)?,
            spatial::edge_point(tip, 0., max_gap)?,
        ],))?;
        for index in tree.call_method1("query", (window,))?.try_iter()? {
            let i: usize = index?.extract()?;
            let Some(f) = topology_gap(py, layer, tip.clone(), edges[i].clone(), max_gap)? else {
                continue;
            };
            let polygon_ids = f.getattr("polygon_ids")?;
            let xy = f.getattr("xy")?;
            let site = (
                polygon_ids.clone(),
                round.call1((xy.get_item(0)?, 5))?,
                round.call1((xy.get_item(1)?, 5))?,
            );
            let site = site.into_pyobject(py)?;
            if found.contains(&site)? {
                continue;
            }
            let patch = f.getattr("patch")?;
            let mut blocked = false;
            for pair in metal.call_method1("nearby", (&patch,))?.try_iter()? {
                let pair = pair?;
                if !polygon_ids.contains(pair.get_item(0)?)?
                    && pair
                        .get_item(1)?
                        .call_method1("intersects", (&patch,))?
                        .is_truthy()?
                {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                found.add(site)?;
                out.append(f)?;
            }
        }
    }
    Ok(out)
}

#[pyfunction]
fn topology_coverage(patch: &Bound<'_, PyAny>, layers: Vec<Bound<'_, PyAny>>) -> PyResult<f64> {
    let mut coverage: Option<f64> = None;
    for layer in layers {
        let value = area(
            &layer
                .call_method1("local_metal", (patch,))?
                .call_method1("intersection", (patch,))?,
        )? / area(patch)?;
        coverage = Some(coverage.map_or(value, |v| v.min(value)));
    }
    Ok(coverage.unwrap_or(1.))
}
#[pyfunction]
fn topology_array_coordinates<'py>(
    py: Python<'py>,
    centres: Bound<'py, PyDict>,
    tree: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let kw = PyDict::new(py);
    kw.set_item("exclusive", true)?;
    kw.set_item("all_matches", false)?;
    let pairs = tree.call_method("query_nearest", (tree.getattr("geometries")?,), Some(&kw))?;
    let points = centers(&centres)?;
    let math = py.import("math")?;
    let mut angles = vec![];
    let mut counts: Vec<(i64, usize)> = vec![];
    for pair in pairs.getattr("T")?.try_iter()? {
        let pair = pair?;
        let i: usize = pair.get_item(0)?.extract()?;
        let j: usize = pair.get_item(1)?.extract()?;
        let (x, y) = points[i].1;
        let (dx, dy) = (points[j].1 .0 - x, points[j].1 .1 - y);
        let angle: f64 = math
            .getattr("degrees")?
            .call1((math.getattr("atan2")?.call1((dy, dx))?,))?
            .extract()?;
        let angle = angle.rem_euclid(90.);
        angles.push(angle);
        let direction = (angle.round_ties_even() as i64) % 90;
        if let Some(v) = counts.iter_mut().find(|v| v.0 == direction) {
            v.1 += 1;
        } else {
            counts.push((direction, 1));
        }
    }
    if counts.is_empty() {
        return Ok(centres);
    }
    let mut best = counts[0];
    for count in counts {
        if count.1 > best.1 {
            best = count;
        }
    }
    if best.1 < 2 || best.0 == 0 {
        return Ok(centres);
    }
    let matching: Vec<_> = angles
        .into_iter()
        .filter(|a| (*a).round_ties_even() as i64 % 90 == best.0)
        .collect();
    let median = py
        .import("statistics")?
        .getattr("median")?
        .call1((matching,))?;
    let radians = math.getattr("radians")?.call1((median,))?;
    let co: f64 = math.getattr("cos")?.call1((&radians,))?.extract()?;
    let si: f64 = math.getattr("sin")?.call1((radians,))?.extract()?;
    let out = PyDict::new(py);
    for (key, (x, y)) in points {
        out.set_item(key, (co * x + si * y, -si * x + co * y))?;
    }
    Ok(out)
}
#[pyfunction]
fn topology_vias<'py>(
    py: Python<'py>,
    layer_name: &str,
    vias: Bound<'py, PyDict>,
    layers: Vec<Bound<'py, PyAny>>,
    known_stack: bool,
    max_gap: f64,
    cancel: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    use std::collections::HashSet;
    let out = PyList::empty(py);
    if vias.is_empty() {
        return Ok(out);
    }
    let centres = PyDict::new(py);
    let mut diameters = vec![];
    let mut keys = vec![];
    let math = py.import("math")?;
    for (key, shape) in vias.iter() {
        let id: i64 = key.extract()?;
        keys.push(id);
        centres.set_item(
            id,
            shape.getattr("centroid")?.getattr("coords")?.get_item(0)?,
        )?;
        diameters.push(math.getattr("sqrt")?.call1((area(&shape)?,))?);
    }
    let diameter: f64 = py
        .import("statistics")?
        .getattr("median")?
        .call1((diameters,))?
        .extract()?;
    let shapely = py.import("shapely")?;
    let point = shapely.getattr("Point")?;
    let pts: Vec<_> = keys
        .iter()
        .map(|k| point.call1((centres.get_item(*k)?.unwrap(),)))
        .collect::<PyResult<_>>()?;
    let tree = shapely.getattr("STRtree")?.call1((pts,))?;
    let projected = topology_array_coordinates(py, centres.clone(), tree.clone())?;
    let center_map: HashMap<_, _> = centers(&centres)?.into_iter().collect();
    let projected_map: HashMap<_, _> = centers(&projected)?.into_iter().collect();
    let mut explained = HashSet::new();
    let mut accepted = HashSet::new();
    let finding = py
        .import("contour.topology_detectors")?
        .getattr("TopologyFinding")?;
    let translate = py.import("shapely.affinity")?.getattr("translate")?;
    for a in [0, 1] {
        for mut row in topology_rows(&projected, a, diameter * 0.35)? {
            cancelled(&cancel)?;
            let surplus = topology_surplus(row.clone(), projected_map.clone(), a)?;
            for (key, pitch) in &surplus {
                if explained.insert(*key) {
                    let ev = PyDict::new(py);
                    ev.set_item("pitch", pitch)?;
                    ev.set_item("supporting_intervals", 2.)?;
                    out.append(finding.call1((
                        "extra_via",
                        layer_name,
                        center_map[key],
                        (*key,),
                        0.79,
                        ev,
                        vias.get_item(*key)?.unwrap(),
                    ))?)?;
                }
            }
            row.retain(|k| !surplus.iter().any(|s| s.0 == *k));
            for (xy, pitch, support, reference) in
                topology_array_sites(row, center_map.clone(), projected_map.clone(), a)?
            {
                let bucket = (
                    (2. * xy.0 / diameter).round_ties_even() as i64,
                    (2. * xy.1 / diameter).round_ties_even() as i64,
                );
                if pitch <= diameter || accepted.contains(&bucket) {
                    continue;
                }
                let nearest = keys[tree
                    .call_method1("nearest", (point.call1((xy,))?,))?
                    .extract::<usize>()?];
                let distance: f64 = math
                    .getattr("dist")?
                    .call1((center_map[&nearest], xy))?
                    .extract()?;
                if distance < (diameter * 0.22).max(pitch * 0.07) {
                    continue;
                }
                let present = distance <= (pitch * 0.46).min(diameter * 1.4);
                if present && explained.contains(&nearest) {
                    continue;
                }
                let source = if present { nearest } else { reference };
                let kw = PyDict::new(py);
                kw.set_item("xoff", xy.0 - center_map[&source].0)?;
                kw.set_item("yoff", xy.1 - center_map[&source].1)?;
                let patch = translate.call((vias.get_item(source)?.unwrap(),), Some(&kw))?;
                let coverage = topology_coverage(&patch, layers.clone())?;
                if coverage < 1. - 1e-7 {
                    continue;
                }
                if present {
                    explained.insert(nearest);
                }
                accepted.insert(bucket);
                let ev = PyDict::new(py);
                ev.set_item("pitch", pitch)?;
                ev.set_item("supporting_intervals", support as f64)?;
                ev.set_item("known_adjacent_layers", layers.len() as f64)?;
                if !layers.is_empty() {
                    ev.set_item("pad_coverage", coverage)?;
                }
                let ids = if present { vec![nearest] } else { vec![] };
                let old = if present {
                    Some(center_map[&nearest])
                } else {
                    None
                };
                out.append(finding.call1((
                    if present {
                        "shifted_via"
                    } else {
                        "missing_via"
                    },
                    layer_name,
                    xy,
                    PyTuple::new(py, ids)?,
                    0.67 + 0.07 * support as f64 + 0.035 * layers.len() as f64,
                    ev,
                    patch,
                    old,
                ))?)?;
            }
        }
    }
    if !known_stack {
        return Ok(out);
    }
    for (key, shape) in vias.iter() {
        let key: i64 = key.extract()?;
        cancelled(&cancel)?;
        if explained.contains(&key) {
            continue;
        }
        let coverage = topology_coverage(&shape, layers.clone())?;
        if coverage >= 1. - 1e-7 {
            continue;
        }
        let ev = PyDict::new(py);
        ev.set_item("pad_coverage", coverage)?;
        ev.set_item("known_adjacent_layers", layers.len() as f64)?;
        if coverage == 0. {
            out.append(finding.call1((
                "extra_via",
                layer_name,
                center_map[&key],
                (key,),
                0.91,
                ev,
                shape,
            ))?)?;
            continue;
        }
        let region = layers[0]
            .call_method1("local_metal", (&shape, max_gap))?
            .call_method1(
                "intersection",
                (layers[1].call_method1("local_metal", (&shape, max_gap))?,),
            )?;
        let mut feasible = region.clone();
        let mut corners: Vec<XY> = shape
            .getattr("minimum_rotated_rectangle")?
            .getattr("exterior")?
            .getattr("coords")?
            .extract()?;
        corners.pop();
        for (x, y) in corners {
            let kw = PyDict::new(py);
            kw.set_item("xoff", center_map[&key].0 - x)?;
            kw.set_item("yoff", center_map[&key].1 - y)?;
            feasible =
                feasible.call_method1("intersection", (translate.call((&region,), Some(&kw))?,))?;
        }
        if !feasible.getattr("is_empty")?.is_truthy()? {
            let candidate: XY = shapely
                .getattr("shortest_line")?
                .call1((shape.getattr("centroid")?, feasible))?
                .getattr("coords")?
                .get_item(-1)?
                .extract()?;
            let kw = PyDict::new(py);
            kw.set_item("xoff", candidate.0 - center_map[&key].0)?;
            kw.set_item("yoff", candidate.1 - center_map[&key].1)?;
            let patch = translate.call((&shape,), Some(&kw))?;
            if math
                .getattr("dist")?
                .call1((center_map[&key], candidate))?
                .extract::<f64>()?
                <= max_gap
                && region.call_method1("covers", (&patch,))?.is_truthy()?
            {
                out.append(finding.call1((
                    "shifted_via",
                    layer_name,
                    candidate,
                    (key,),
                    0.85,
                    ev,
                    patch,
                    center_map[&key],
                ))?)?;
                continue;
            }
        }
        out.append(finding.call1((
            "extra_via",
            layer_name,
            center_map[&key],
            (key,),
            0.70,
            ev,
            shape,
        ))?)?;
    }
    Ok(out)
}

#[pyclass]
struct Coverage {
    layers: Vec<Py<PyAny>>,
}
#[pymethods]
impl Coverage {
    fn __call__(&self, py: Python<'_>, patch: &Bound<'_, PyAny>) -> PyResult<f64> {
        topology_coverage(
            patch,
            self.layers.iter().map(|p| p.bind(py).clone()).collect(),
        )
    }
}
#[pyclass]
struct CancelCheck {
    callback: Py<PyAny>,
}
#[pymethods]
impl CancelCheck {
    fn __call__(&self, py: Python<'_>) -> PyResult<()> {
        cancelled(self.callback.bind(py))
    }
}
#[pyfunction]
fn detect_topology<'py>(
    metal_layers: Bound<'py, PyAny>,
    vias: Bound<'py, PyDict>,
    via_layers: Option<(String, String)>,
    via_layer: &str,
    max_gap: f64,
    bridge_width: f64,
    cancel: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let py = metal_layers.py();
    if !max_gap.is_finite() || !bridge_width.is_finite() || max_gap <= 0. || bridge_width <= 0. {
        return Err(PyValueError::new_err(
            "max_gap and bridge_width must be finite and positive",
        ));
    }
    cancelled(&cancel)?;
    let module = py.import("contour.topology_detectors")?;
    let indices = PyDict::new(py);
    for pair in metal_layers.call_method0("items")?.try_iter()? {
        let pair = pair?;
        indices.set_item(
            pair.get_item(0)?,
            Py::new(py, spatial::TopologyLayer::new(&pair.get_item(1)?)?)?,
        )?;
    }
    let names: Vec<String> = via_layers.map(|v| vec![v.0, v.1]).unwrap_or_default();
    let ends = PyDict::new(py);
    for name in &names {
        if indices.contains(name)? && vias.len() >= 3 {
            ends.set_item(name, PyList::empty(py))?;
        }
    }
    let findings = PyList::empty(py);
    for (name, metal) in indices.iter() {
        let name: String = name.extract()?;
        let terminal = ends
            .get_item(&name)?
            .map(|v| v.cast_into::<PyList>())
            .transpose()?;
        findings.call_method1(
            "extend",
            (topology_wires(
                py,
                &name,
                metal,
                max_gap,
                bridge_width,
                cancel.clone(),
                terminal,
            )?,),
        )?;
    }
    let mut adjacent = vec![];
    for name in &names {
        if let Some(layer) = indices.get_item(name)? {
            adjacent.push(layer);
        }
    }
    findings.call_method1(
        "extend",
        (topology_vias(
            py,
            via_layer,
            vias.clone(),
            adjacent.clone(),
            adjacent.len() == 2,
            max_gap,
            cancel.clone(),
        )?,),
    )?;
    if ends.len() == 2 {
        let shapely = py.import("shapely")?;
        let mut existing = vec![];
        for f in findings.iter() {
            let kind: String = f.getattr("kind")?.extract()?;
            if matches!(kind.as_str(), "missing_via" | "shifted_via") {
                existing.push(f.getattr("patch")?);
            }
        }
        let occupied = shapely.getattr("STRtree")?.call1((existing,))?;
        let contacts = Bound::new(py, spatial::TopologyLayer::new(&vias)?)?.into_any();
        let mut proposed = vec![];
        let coverage = Py::new(
            py,
            Coverage {
                layers: adjacent.iter().map(|l| l.clone().unbind()).collect(),
            },
        )?;
        let check = Py::new(
            py,
            CancelCheck {
                callback: cancel.unbind(),
            },
        )?;
        let kw = PyDict::new(py);
        kw.set_item("predicate", "intersects")?;
        for (i, (_, tips)) in ends.iter().enumerate() {
            let tips = tips.extract()?;
            for prediction in terminals::terminal_predictions(
                py,
                tips,
                adjacent[i].clone(),
                adjacent[1 - i].clone(),
                contacts.clone(),
                coverage.bind(py).clone().into_any(),
                check.bind(py).clone().into_any(),
            )?
            .iter()
            {
                let patch = prediction.get_item(0)?;
                if occupied.call_method("query", (&patch,), Some(&kw))?.len()? != 0 {
                    continue;
                }
                let donors: f64 = prediction.get_item(1)?.extract()?;
                let total: f64 = prediction.get_item(2)?.extract()?;
                let width = prediction.get_item(3)?;
                let ev = PyDict::new(py);
                ev.set_item("matching_terminals", donors)?;
                ev.set_item("comparable_terminals", total)?;
                ev.set_item("end_width", width)?;
                ev.set_item("pad_coverage", 1.)?;
                ev.set_item("known_adjacent_layers", 2.)?;
                proposed.push(module.getattr("TopologyFinding")?.call1((
                    "missing_via",
                    via_layer,
                    patch.getattr("centroid")?.getattr("coords")?.get_item(0)?,
                    PyTuple::empty(py),
                    0.88,
                    ev,
                    patch,
                ))?);
            }
        }
        let mut patches = vec![];
        for f in &proposed {
            patches.push(f.getattr("patch")?);
        }
        let candidates = shapely.getattr("STRtree")?.call1((patches,))?;
        let mut seen = std::collections::HashSet::new();
        for (i, f) in proposed.iter().enumerate() {
            if !seen.contains(&i) {
                findings.append(f)?;
                for j in candidates
                    .call_method("query", (f.getattr("patch")?,), Some(&kw))?
                    .try_iter()?
                {
                    seen.insert(j?.extract::<usize>()?);
                }
            }
        }
    }
    let mut sorted = vec![];
    for f in findings.iter() {
        let score: f64 = f.getattr("score")?.extract()?;
        let layer: String = f.getattr("layer")?.extract()?;
        let xy: XY = f.getattr("xy")?.extract()?;
        let kind: String = f.getattr("kind")?.extract()?;
        let ids: Vec<i64> = f.getattr("polygon_ids")?.extract()?;
        sorted.push(((-score, layer, xy, kind, ids), f));
    }
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    PyList::new(py, sorted.into_iter().map(|v| v.1))
}
