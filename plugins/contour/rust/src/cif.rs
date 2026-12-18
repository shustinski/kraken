mod parser;
mod records;
mod stitch;
mod topology;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
type Point = (f64, f64);
fn distance(a: Point, b: Point) -> f64 {
    (a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)
}
fn dedupe(mut points: Vec<Point>) -> Vec<Point> {
    points.dedup();
    while points.len() > 1 && points.first() == points.last() {
        points.pop();
    }
    points
}
#[pyfunction]
fn cif_signed_area(points: Vec<Point>) -> f64 {
    if points.is_empty() {
        return 0.;
    }
    let mut area = 0.;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        area += a.0 * b.1 - b.0 * a.1;
    }
    area * 0.5
}
#[pyfunction]
fn cif_rightmost(points: Vec<Point>) -> PyResult<usize> {
    if points.is_empty() {
        return Err(PyValueError::new_err("max() arg is an empty sequence"));
    }
    let mut best = 0;
    for i in 1..points.len() {
        if points[i].0 > points[best].0
            || (points[i].0 == points[best].0 && points[i].1 < points[best].1)
        {
            best = i;
        }
    }
    Ok(best)
}
#[pyfunction]
fn cif_edge_parameter(start: Point, end: Point, point: Point) -> f64 {
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    if dx.abs() >= dy.abs() && dx.abs() > 1e-12 {
        (point.0 - start.0) / dx
    } else if dy.abs() > 1e-12 {
        (point.1 - start.1) / dy
    } else {
        0.
    }
}
#[pyfunction]
pub(crate) fn cif_spikes(points: Vec<Point>) -> Vec<Point> {
    if points.len() < 3 {
        return points;
    }
    let mut stack = Vec::new();
    for point in dedupe(points.clone()) {
        if stack.len() >= 2 && stack[stack.len() - 2] == point {
            stack.pop();
        } else {
            stack.push(point);
        }
    }
    while stack.len() >= 3 && stack.last() == stack.get(1) {
        stack.remove(0);
        stack.pop();
    }
    while stack.len() >= 3 && stack.first() == stack.get(stack.len() - 2) {
        stack.pop();
        stack.remove(0);
    }
    if stack.len() >= 3 {
        stack
    } else {
        points
    }
}
fn orientation(a: Point, b: Point, c: Point) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}
#[pyfunction]
fn cif_crosses(start: Point, end: Point, edges: Vec<(f64, f64, f64, f64)>) -> bool {
    edges.iter().any(|e| {
        let a = (e.0, e.1);
        let b = (e.2, e.3);
        let f = orientation(start, end, a);
        let s = orientation(start, end, b);
        let t = orientation(a, b, start);
        let q = orientation(a, b, end);
        f.abs() > 1e-9
            && s.abs() > 1e-9
            && t.abs() > 1e-9
            && q.abs() > 1e-9
            && (f > 0.) != (s > 0.)
            && (t > 0.) != (q > 0.)
    })
}
#[pyfunction]
fn cif_boundary_order(
    boundary: Vec<Point>,
    hole: Point,
    window: i64,
    prefer_side: bool,
) -> Vec<usize> {
    if boundary.len() < 3 {
        return vec![];
    }
    let mut order: Vec<usize> = (0..boundary.len()).collect();
    order.sort_by(|a, b| boundary[*a].0.total_cmp(&boundary[*b].0));
    let anchor = order.partition_point(|i| boundary[*i].0 < hole.0);
    let window = window.max(1) as usize;
    let selected = &order[anchor.saturating_sub(window)..(anchor + window + 1).min(order.len())];
    let mut in_window = vec![false; boundary.len()];
    for i in selected {
        in_window[*i] = true;
    }
    let mut groups = vec![
        selected.to_vec(),
        (0..boundary.len()).filter(|i| !in_window[*i]).collect(),
    ];
    for group in &mut groups {
        if prefer_side && group.iter().any(|i| boundary[*i].0 + 1e-9 >= hole.0) {
            group.retain(|i| boundary[*i].0 + 1e-9 >= hole.0);
        }
        group.sort_by(|a, b| distance(hole, boundary[*a]).total_cmp(&distance(hole, boundary[*b])));
    }
    groups.concat()
}
#[pyfunction]
fn cif_slit_candidates(
    ring: Vec<Point>,
    order: Vec<usize>,
    hole: Point,
    window: i64,
    best: Option<f64>,
) -> Vec<usize> {
    let anchor = order.partition_point(|i| ring[*i].0 < hole.0);
    let window = window.max(1) as usize;
    let selected = &order[anchor.saturating_sub(window)..(anchor + window + 1).min(order.len())];
    let mut ranks = vec![None; ring.len()];
    for (rank, i) in selected.iter().enumerate() {
        ranks[*i] = Some(rank);
    }
    let mut candidates: Vec<usize> = (0..ring.len())
        .filter(|i| best.is_none_or(|b| distance(hole, ring[*i]) < b))
        .collect();
    candidates.sort_by(|a, b| {
        distance(hole, ring[*a])
            .total_cmp(&distance(hole, ring[*b]))
            .then_with(|| ranks[*a].is_none().cmp(&ranks[*b].is_none()))
            .then_with(|| ranks[*a].unwrap_or(*a).cmp(&ranks[*b].unwrap_or(*b)))
    });
    candidates
}
fn rounded(v: f64) -> PyResult<i64> {
    if v.is_nan() {
        return Err(PyValueError::new_err("cannot convert float NaN to integer"));
    }
    if v.is_infinite() {
        return Err(PyOverflowError::new_err(
            "cannot convert float infinity to integer",
        ));
    }
    Ok(v.round_ties_even() as i64)
}
#[pyfunction]
fn cif_line(points: Vec<Point>, is_box: bool, width: i64, height: i64) -> PyResult<String> {
    if is_box {
        if points.len() < 4 {
            return Ok(String::new());
        }
        let left = rounded(points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min))?;
        let right = rounded(points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max))?;
        let top = rounded(points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min))?;
        let bottom = rounded(points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max))?;
        let w = (right - left).max(1);
        let h = (bottom - top).max(1);
        return Ok(format!(
            "B {} {} {} {};",
            w,
            h,
            (left + w / 2).min(width).max(0),
            (height - (top + h / 2)).min(height).max(0)
        ));
    }
    let mut converted = Vec::new();
    for p in points {
        converted.push((
            rounded(p.0)?.min(width).max(0),
            rounded(height as f64 - p.1)?.min(height).max(0),
        ));
    }
    if converted.len() < 3 {
        return Ok(String::new());
    }
    if converted.first() != converted.last() {
        converted.push(converted[0]);
    }
    Ok(format!(
        "P {};",
        converted
            .iter()
            .map(|p| format!("{} {}", p.0, p.1))
            .collect::<Vec<_>>()
            .join(" ")
    ))
}
#[pyfunction]
fn cif_rotated_box(
    width: f64,
    height: f64,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
) -> PyResult<Vec<(i64, i64)>> {
    let points = if rx >= 0. && ry == 0. {
        vec![
            (cx - width / 2., cy - height / 2.),
            (cx + width / 2., cy - height / 2.),
            (cx + width / 2., cy + height / 2.),
            (cx - width / 2., cy + height / 2.),
        ]
    } else {
        let norm = rx.hypot(ry);
        let xw = width * 0.5 * rx / norm;
        let yw = width * 0.5 * ry / norm;
        let xh = -height * 0.5 * ry / norm;
        let yh = height * 0.5 * rx / norm;
        vec![
            (cx - xw - xh, cy - yw - yh),
            (cx - xw + xh, cy - yw + yh),
            (cx + xw + xh, cy + yw + yh),
            (cx + xw - xh, cy + yw - yh),
        ]
    };
    points
        .into_iter()
        .map(|p| Ok((rounded(p.0)?, rounded(p.1)?)))
        .collect()
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    records::register(m)?;
    m.add_function(wrap_pyfunction!(cif_split_rings, m)?)?;
    m.add_function(wrap_pyfunction!(cif_trace_cycle, m)?)?;
    m.add_function(wrap_pyfunction!(cif_select_slit, m)?)?;
    m.add_function(wrap_pyfunction!(cif_encode_holes, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_family_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_footprint, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_punch, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_recover, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_polygons_from_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(topology::cif_connected, m)?)?;
    m.add_function(wrap_pyfunction!(stitch::cif_parse_stitch, m)?)?;
    m.add_function(wrap_pyfunction!(stitch::stitch_geometries, m)?)?;
    m.add_class::<CifBoundaryIndex>()?;
    m.add_class::<parser::CifTextStream>()?;
    m.add_function(wrap_pyfunction!(parser::cif_parse, m)?)?;
    m.add_function(wrap_pyfunction!(cif_signed_area, m)?)?;
    m.add_function(wrap_pyfunction!(cif_rightmost, m)?)?;
    m.add_function(wrap_pyfunction!(cif_edge_parameter, m)?)?;
    m.add_function(wrap_pyfunction!(cif_spikes, m)?)?;
    m.add_function(wrap_pyfunction!(cif_crosses, m)?)?;
    m.add_function(wrap_pyfunction!(cif_boundary_order, m)?)?;
    m.add_function(wrap_pyfunction!(cif_slit_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(cif_line, m)?)?;
    m.add_function(wrap_pyfunction!(cif_rotated_box, m)?)?;
    Ok(())
}

use std::collections::{HashMap, HashSet};
type Ring = Vec<Point>;
type Detour = (f64, Point, Ring, usize, usize);
type Detours = HashMap<i64, HashMap<usize, Vec<Detour>>>;
fn point_key(p: Point) -> (u64, u64) {
    (
        if p.0 == 0. { 0 } else { p.0.to_bits() },
        if p.1 == 0. { 0 } else { p.1.to_bits() },
    )
}
fn duplicate(points: &[Point]) -> bool {
    let mut seen = HashSet::new();
    points.iter().any(|p| !seen.insert(point_key(*p)))
}
#[pyfunction]
pub(crate) fn cif_split_rings(
    py: Python<'_>,
    points: Ring,
    metrics: &Bound<'_, PyAny>,
    collapse: &Bound<'_, PyAny>,
) -> PyResult<(Ring, Vec<Ring>)> {
    let open = dedupe(points);
    if !duplicate(&open) {
        return Ok((open, vec![]));
    }
    let n = open.len();
    let mut returns: HashMap<((u64, u64), (u64, u64)), Vec<usize>> = HashMap::new();
    for i in 1..n.saturating_sub(1) {
        returns
            .entry((point_key(open[i]), point_key(open[i + 1])))
            .or_default()
            .push(i);
    }
    let mut best: Option<(usize, Ring, Ring)> = None;
    for start in 0..n.saturating_sub(3) {
        let outer_anchor = open[start];
        let hole_anchor = open[start + 1];
        if outer_anchor == hole_anchor {
            continue;
        }
        if let Some(indices) = returns.get(&(point_key(hole_anchor), point_key(outer_anchor))) {
            for &ret in indices {
                if ret < start + 3 {
                    continue;
                }
                let span = ret - start;
                if best.as_ref().is_some_and(|b| span >= b.0) {
                    continue;
                }
                let mut hole = cif_spikes(dedupe(open[start + 1..ret + 1].to_vec()));
                let mut outer = vec![outer_anchor];
                outer.extend_from_slice(&open[ret + 2..]);
                outer.extend_from_slice(&open[..start + 1]);
                outer = dedupe(outer);
                if hole.len() < 3 || outer.len() < 3 {
                    continue;
                }
                let ha: f64 = metrics.call1((&hole,))?.get_item(0)?.extract()?;
                let oa: f64 = metrics.call1((&outer,))?.get_item(0)?.extract()?;
                if ha > oa {
                    std::mem::swap(&mut hole, &mut outer);
                }
                if hole.len() < 3 || hole.last() == hole.get(1) || duplicate(&hole) {
                    continue;
                }
                best = Some((span, hole, outer));
            }
        }
    }
    if let Some((_, hole, outer)) = best {
        let (base, remaining) = cif_split_rings(py, outer, metrics, collapse)?;
        let base = collapse.call1((base,))?.extract()?;
        let mut holes = vec![];
        for ring in std::iter::once(hole).chain(remaining) {
            holes.push(collapse.call1((ring,))?.extract()?);
        }
        Ok((base, holes))
    } else {
        Ok((open, vec![]))
    }
}
fn trace(
    path: &mut Ring,
    points: &Ring,
    hole: i64,
    start: usize,
    detours: &Detours,
    encoded: &[Ring],
) -> PyResult<()> {
    if points.is_empty() {
        return Ok(());
    }
    if start >= points.len() {
        return Err(PyValueError::new_err("Hole start vertex outside ring"));
    }
    for step in 0..points.len() {
        let edge = (start + step) % points.len();
        if let Some(items) = detours.get(&hole).and_then(|ring| ring.get(&edge)) {
            let mut items = items.clone();
            items.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, anchor, slit, child, vertex) in items {
                if path.last() != Some(&anchor) {
                    path.push(anchor);
                }
                let child_points = encoded
                    .get(child)
                    .ok_or_else(|| PyValueError::new_err("Hole detour references missing ring"))?;
                if vertex >= child_points.len() {
                    return Err(PyValueError::new_err(
                        "Hole detour references missing vertex",
                    ));
                }
                path.extend(slit.iter().skip(1));
                trace(path, child_points, child as i64, vertex, detours, encoded)?;
                path.push(child_points[vertex]);
                path.extend(slit[..slit.len().saturating_sub(1)].iter().rev());
            }
        }
        if step + 1 < points.len() {
            let next = points[(edge + 1) % points.len()];
            if path.last() != Some(&next) {
                path.push(next);
            }
        }
    }
    Ok(())
}
#[pyfunction]
fn cif_trace_cycle(
    mut path: Ring,
    points: Ring,
    hole: i64,
    start: usize,
    detours: Detours,
    encoded: Vec<Ring>,
) -> PyResult<Ring> {
    trace(&mut path, &points, hole, start, &detours, &encoded)?;
    Ok(path)
}

type Slit = (i64, Point, usize, usize, Ring);
#[pyfunction]
fn cif_select_slit(
    hole: Ring,
    targets: Vec<(i64, Ring)>,
    parent: &Bound<'_, PyAny>,
    boundary: &Bound<'_, PyAny>,
    line_string: &Bound<'_, PyAny>,
    window: i64,
) -> PyResult<Option<Slit>> {
    let anchor = cif_rightmost(hole.clone())?;
    let mut order = vec![anchor];
    order.extend((0..hole.len()).filter(|i| *i != anchor));
    let indexed: Vec<_> = targets
        .into_iter()
        .filter(|(_, ring)| ring.len() >= 3)
        .map(|(key, ring)| {
            let mut x: Vec<usize> = (0..ring.len()).collect();
            x.sort_by(|a, b| ring[*a].0.total_cmp(&ring[*b].0));
            (key, ring, x)
        })
        .collect();
    let mut best: Option<(f64, Slit)> = None;
    for hi in order {
        let hp = hole[hi];
        for (key, ring, x) in &indexed {
            let ranked = cif_slit_candidates(
                ring.clone(),
                x.clone(),
                hp,
                window,
                best.as_ref().map(|b| b.0),
            );
            for i in ranked {
                let target = ring[i];
                let dist = distance(hp, target);
                if best.as_ref().is_some_and(|b| dist >= b.0) {
                    break;
                }
                if boundary
                    .call_method1("crosses", (hp, target))?
                    .is_truthy()?
                {
                    continue;
                }
                let line = line_string.call1((vec![target, hp],))?;
                if !parent.call_method1("covers", (line,))?.is_truthy()? {
                    continue;
                }
                best = Some((dist, (*key, target, i, hi, vec![target, hp])));
                break;
            }
        }
    }
    Ok(best.map(|b| b.1))
}

fn oriented(points: Ring, positive: bool) -> Ring {
    let mut ring = dedupe(points);
    if ring.len() >= 3 && (cif_signed_area(ring.clone()) > 0.) != positive {
        ring.reverse();
    }
    ring
}
#[pyfunction]
fn cif_encode_holes(
    py: Python<'_>,
    points: Ring,
    parent_id: i64,
    holes: Vec<(i64, Ring)>,
    select: &Bound<'_, PyAny>,
    note_phase: &Bound<'_, PyAny>,
    note_target: &Bound<'_, PyAny>,
) -> PyResult<Ring> {
    use pyo3::types::PyDict;
    let timer = py.import("time")?.getattr("perf_counter")?;
    let started = timer.call0()?;
    let outer = oriented(points.clone(), true);
    if outer.len() < 3 {
        return Ok(points);
    }
    let mut holes: Vec<_> = holes
        .into_iter()
        .map(|(id, points)| (id, oriented(points, false)))
        .filter(|(_, p)| p.len() >= 3)
        .collect();
    holes.sort_by(|a, b| {
        let ax = a.1[cif_rightmost(a.1.clone()).unwrap()].0;
        let bx = b.1[cif_rightmost(b.1.clone()).unwrap()].0;
        bx.partial_cmp(&ax).unwrap_or(std::cmp::Ordering::Equal)
    });
    let encoded: Vec<Ring> = holes.iter().map(|h| h.1.clone()).collect();
    let shapely = py.import("shapely")?;
    let geometry = py.import("shapely.geometry")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("holes", &encoded)?;
    let solid = shapely.getattr("make_valid")?.call1((geometry
        .getattr("Polygon")?
        .call((&outer,), Some(&kwargs))?,))?;
    shapely.getattr("prepare")?.call1((&solid,))?;
    let mut detours: Detours = HashMap::new();
    let mut linked = Vec::new();
    for (i, (id, ring)) in holes.iter().enumerate() {
        let slit_start = timer.call0()?;
        let linked_rings: Vec<_> = linked
            .iter()
            .map(|idx: &usize| (*idx, encoded[*idx].clone()))
            .collect();
        let kwargs = PyDict::new(py);
        kwargs.set_item("outer", &outer)?;
        kwargs.set_item("linked_hole_rings", linked_rings)?;
        let selected: Option<Slit> = select.call((ring, &solid), Some(&kwargs))?.extract()?;
        note_phase.call1(("cif_hole_vertex_slit_search", slit_start))?;
        let (key, anchor, insert, vertex, slit) = selected.ok_or_else(|| {
            PyValueError::new_err(format!(
                "Cannot encode CIF hole {}: hole is disconnected from parent {}",
                id, parent_id
            ))
        })?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("neighbor_hole", key >= 0)?;
        note_target.call((), Some(&kwargs))?;
        let target = if key < 0 {
            &outer
        } else {
            &encoded[key as usize]
        };
        let edge = (insert + target.len() - 1) % target.len();
        let parameter = cif_edge_parameter(target[edge], target[(edge + 1) % target.len()], anchor);
        detours
            .entry(key)
            .or_default()
            .entry(edge)
            .or_default()
            .push((parameter, anchor, slit, i, vertex));
        linked.push(i);
    }
    let mut path = vec![outer[0]];
    let mut canonical = None;
    for edge in 0..outer.len() {
        if let Some(items) = detours.get(&-1).and_then(|d| d.get(&edge)) {
            let mut items = items.clone();
            items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, anchor, slit, child, vertex) in items {
                if path.last() != Some(&anchor) {
                    path.push(anchor);
                }
                let child_points = &encoded[child];
                path.extend(slit.iter().skip(1));
                trace(
                    &mut path,
                    child_points,
                    child as i64,
                    vertex,
                    &detours,
                    &encoded,
                )?;
                path.push(child_points[vertex]);
                path.extend(slit[..slit.len().saturating_sub(1)].iter().rev());
                if canonical.is_none() {
                    canonical = Some(path.len() - 1);
                }
            }
        }
        let end = outer[(edge + 1) % outer.len()];
        if path.last() != Some(&end) {
            path.push(end);
        }
    }
    if let Some(start) = canonical {
        if path.len() >= 2 && path.first() == path.last() {
            path.pop();
        }
        let n = path.len();
        if n > 0 {
            path.rotate_left(start.min(n));
        }
    }
    note_phase.call1(("cif_hole_link_encode", started))?;
    Ok(path)
}

#[pyclass]
pub struct CifBoundaryIndex {
    edges: Vec<(f64, f64, f64, f64)>,
    overflow: Vec<usize>,
    cells: HashMap<(i64, i64), Vec<usize>>,
}
fn cell_span(a: Point, b: Point) -> (i64, i64, i64, i64) {
    (
        (a.0.min(b.0) / 32.).floor() as i64,
        (a.0.max(b.0) / 32.).floor() as i64,
        (a.1.min(b.1) / 32.).floor() as i64,
        (a.1.max(b.1) / 32.).floor() as i64,
    )
}
fn boundary_lines(g: &Bound<'_, PyAny>, edges: &mut Vec<(f64, f64, f64, f64)>) -> PyResult<()> {
    let kind: String = g.getattr("geom_type")?.extract()?;
    if kind == "LineString" {
        let coords: Ring = g.getattr("coords")?.extract()?;
        for pair in coords.windows(2) {
            edges.push((pair[0].0, pair[0].1, pair[1].0, pair[1].1));
        }
    } else if kind == "MultiLineString" || kind == "GeometryCollection" {
        for child in g.getattr("geoms")?.try_iter()? {
            boundary_lines(&child?, edges)?;
        }
    }
    Ok(())
}
#[pymethods]
impl CifBoundaryIndex {
    #[new]
    fn new(geometry: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut result = Self {
            edges: vec![],
            overflow: vec![],
            cells: HashMap::new(),
        };
        if !geometry.hasattr("boundary")? {
            return Ok(result);
        }
        let boundary = geometry.getattr("boundary")?;
        if boundary.is_none() || boundary.getattr("is_empty")?.is_truthy()? {
            return Ok(result);
        }
        let mut edges = vec![];
        boundary_lines(&boundary, &mut edges)?;
        for (x1, y1, x2, y2) in edges {
            result._add_edge(x1, y1, x2, y2);
        }
        Ok(result)
    }
    #[getter]
    fn _edges(&self) -> Vec<(f64, f64, f64, f64)> {
        self.edges.clone()
    }
    fn _add_edge(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        let index = self.edges.len();
        self.edges.push((x1, y1, x2, y2));
        let (x0, x1, y0, y1) = cell_span((x1, y1), (x2, y2));
        let span = (x1 as i128 - x0 as i128 + 1).saturating_mul(y1 as i128 - y0 as i128 + 1);
        if span > 48 {
            self.overflow.push(index);
            return;
        }
        for x in x0..=x1 {
            for y in y0..=y1 {
                self.cells.entry((x, y)).or_default().push(index);
            }
        }
    }
    fn _candidate_edges(&self, start: Point, end: Point) -> Vec<usize> {
        let (x0, x1, y0, y1) = cell_span(start, end);
        let mut found = self.overflow.clone();
        if x0
            .abs_diff(x1)
            .saturating_add(1)
            .saturating_mul(y0.abs_diff(y1).saturating_add(1))
            > 4096
        {
            let mut occupied: Vec<_> = self
                .cells
                .iter()
                .filter(|&(&(x, y), _)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
                .collect();
            occupied.sort_unstable_by_key(|(cell, _)| **cell);
            for (_, items) in occupied {
                found.extend(items);
            }
            return found;
        }
        for x in x0..=x1 {
            for y in y0..=y1 {
                if let Some(items) = self.cells.get(&(x, y)) {
                    found.extend(items);
                }
            }
        }
        found
    }
    fn _crosses_many(&self, start: Point, end: Point, candidates: Vec<usize>) -> PyResult<bool> {
        let mut seen = HashSet::new();
        for index in candidates {
            if !seen.insert(index) {
                continue;
            }
            let edge = *self
                .edges
                .get(index)
                .ok_or_else(|| PyValueError::new_err("Boundary edge index out of range"))?;
            if cif_crosses(start, end, vec![edge]) {
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn crosses(&self, start: Point, end: Point) -> PyResult<bool> {
        self._crosses_many(start, end, self._candidate_edges(start, end))
    }
}
