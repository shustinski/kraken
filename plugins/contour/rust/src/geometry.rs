use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
type Point = (f64, f64);
type Bbox = (f64, f64, f64, f64);
const EPS: f64 = 1e-5;
const SEG: f64 = 1e-7;
fn equal(a: Point, b: Point) -> bool {
    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) < EPS * EPS
}
fn orient(a: Point, b: Point, c: Point) -> i32 {
    let v = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    if v > SEG {
        1
    } else if v < -SEG {
        -1
    } else {
        0
    }
}
fn on(p: Point, a: Point, b: Point) -> bool {
    orient(a, b, p) == 0
        && a.0.min(b.0) - SEG <= p.0
        && p.0 <= a.0.max(b.0) + SEG
        && a.1.min(b.1) - SEG <= p.1
        && p.1 <= a.1.max(b.1) + SEG
}
fn forbidden(a: Point, b: Point, c: Point, d: Point) -> bool {
    if [a, b]
        .iter()
        .flat_map(|u| [c, d].map(|v| equal(*u, v)))
        .filter(|v| *v)
        .count()
        == 1
    {
        return false;
    }
    let (o1, o2, o3, o4) = (
        orient(a, b, c),
        orient(a, b, d),
        orient(c, d, a),
        orient(c, d, b),
    );
    if o1 != 0 && o2 != 0 && o1 != o2 && o3 != 0 && o4 != 0 && o3 != o4 {
        return true;
    }
    for (o, p, u, v) in [(o1, c, a, b), (o2, d, a, b), (o3, a, c, d), (o4, b, c, d)] {
        if o == 0 && on(p, u, v) {
            return !(equal(p, u) || equal(p, v));
        }
    }
    o1 == 0
        && o2 == 0
        && o3 == 0
        && o4 == 0
        && a.0.min(b.0).max(c.0.min(d.0)) <= a.0.max(b.0).min(c.0.max(d.0)) + SEG
        && a.1.min(b.1).max(c.1.min(d.1)) <= a.1.max(b.1).min(c.1.max(d.1)) + SEG
}
fn adjacent(n: usize, i: usize, j: usize) -> bool {
    i == j || (i + 1) % n == j || (j + 1) % n == i
}
// Float bits preserve the rounded bucket identity without saturating large coordinates.
fn key(p: Point) -> (u64, u64) {
    fn component(value: f64) -> u64 {
        let rounded = (value * (1.0 / EPS)).round_ties_even();
        if rounded == 0.0 {
            0
        } else {
            rounded.to_bits()
        }
    }
    (component(p.0), component(p.1))
}
#[pyfunction]
pub(crate) fn polygon_metrics(points: Vec<Point>) -> PyResult<(f64, f64, (i64, i64, i64, i64))> {
    if points.is_empty() {
        return Ok((0., 0., (0, 0, 0, 0)));
    }
    for &(x, y) in &points {
        if !x.is_finite() || !y.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cannot convert non-finite coordinate to integer",
            ));
        }
    }
    let n = points.len();
    let (mut minx, mut miny) = points[0];
    let (mut maxx, mut maxy) = points[0];
    let (mut area, mut perimeter) = (0., 0.);
    for (i, &(x, y)) in points.iter().enumerate() {
        minx = minx.min(x);
        miny = miny.min(y);
        maxx = maxx.max(x);
        maxy = maxy.max(y);
        let (u, v) = points[(i + 1) % n];
        area += x * v - u * y;
        perimeter += (u - x).hypot(v - y);
    }
    let (x, y) = (minx.floor() as i64, miny.floor() as i64);
    let extra = if n >= 3 { 1 } else { 0 };
    Ok((
        area.abs() / 2.,
        perimeter,
        (
            x,
            y,
            (maxx.ceil() as i64 - x + extra).max(1),
            (maxy.ceil() as i64 - y + extra).max(1),
        ),
    ))
}
#[pyfunction]
fn ring_repeated(mut points: Vec<Point>) -> bool {
    if points.len() > 1 && equal(points[0], *points.last().unwrap()) {
        points.pop();
    }
    let mut seen = HashSet::new();
    points.into_iter().any(|p| !seen.insert(key(p)))
}
#[pyfunction]
pub(crate) fn ring_valid_small(points: Vec<Point>) -> bool {
    let n = points.len();
    if n < 3 {
        return true;
    }
    let mut buckets: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    for (i, &p) in points.iter().enumerate() {
        let bucket = buckets.entry(key(p)).or_default();
        for &j in bucket.iter() {
            if equal(p, points[j]) && j + 1 != i && !(j == 0 && i == n - 1) {
                return false;
            }
        }
        bucket.push(i);
    }
    for i in 0..n {
        for j in i + 1..n {
            if !adjacent(n, i, j)
                && forbidden(
                    points[i],
                    points[(i + 1) % n],
                    points[j],
                    points[(j + 1) % n],
                )
            {
                return false;
            }
        }
    }
    true
}
fn touched_valid(points: &[Point], touched: &[usize]) -> bool {
    let n = points.len();
    for &i in touched {
        for j in 0..n {
            if !touched.contains(&j)
                && !adjacent(n, i, j)
                && forbidden(
                    points[i],
                    points[(i + 1) % n],
                    points[j],
                    points[(j + 1) % n],
                )
            {
                return false;
            }
        }
    }
    true
}
#[pyfunction]
pub(crate) fn ring_vertex_move(mut points: Vec<Point>, vertex_index: isize) -> bool {
    if vertex_index < 0 || vertex_index as usize >= points.len() {
        return false;
    }
    let mut i = vertex_index as usize;
    if points.len() > 3 && equal(points[0], *points.last().unwrap()) {
        if i == points.len() - 1 {
            i = 0;
        }
        points.pop();
    }
    let n = points.len();
    if n < 3 {
        return true;
    }
    let prev = (i + n - 1) % n;
    let next = (i + 1) % n;
    for (j, &p) in points.iter().enumerate() {
        if j != i && j != prev && j != next && equal(points[i], p) {
            return false;
        }
    }
    touched_valid(&points, &[prev, i])
}
#[pyfunction]
pub(crate) fn ring_edge_move(points: Vec<Point>, edge_index: isize) -> bool {
    let n = points.len();
    if edge_index < 0 || edge_index as usize >= n {
        return false;
    }
    if n < 3 {
        return true;
    }
    let i = edge_index as usize;
    let end = (i + 1) % n;
    let mut moved = vec![i, end];
    if n > 3 && equal(points[0], points[n - 1]) && (moved.contains(&0) || moved.contains(&(n - 1)))
    {
        moved.extend([0, n - 1]);
    }
    for (j, &p) in points.iter().enumerate() {
        if !moved.contains(&j) && moved.iter().any(|&m| equal(points[m], p)) {
            return false;
        }
    }
    touched_valid(&points, &[(i + n - 1) % n, i, end])
}
#[pyfunction]
fn ring_open_last(points: Vec<Point>) -> bool {
    let n = points.len();
    if n < 3 {
        return true;
    }
    !(0..n - 3).any(|i| forbidden(points[n - 2], points[n - 1], points[i], points[i + 1]))
}
fn dedupe(points: Vec<Point>, closed: bool) -> Vec<Point> {
    let mut clean = Vec::new();
    for p in points {
        if clean.last().is_none_or(|&q| !equal(p, q)) {
            clean.push(p);
        }
    }
    if closed && clean.len() > 1 && equal(clean[0], *clean.last().unwrap()) {
        clean.pop();
    }
    clean
}
#[pyfunction]
pub(crate) fn ring_collapse(points: Vec<Point>, closed: bool, min_vertices: isize) -> Vec<Point> {
    let mut pts = dedupe(points, closed);
    while pts.len() > min_vertices.max(0) as usize {
        let n = pts.len();
        if n < 3 {
            break;
        }
        let range = if closed { 0..n } else { 1..n - 1 };
        let kill = range.into_iter().find(|&i| {
            let (a, b, c) = (pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n]);
            (closed && equal(a, b))
                || ((a.0 - b.0).abs() < EPS && (b.0 - c.0).abs() < EPS)
                || ((a.1 - b.1).abs() < EPS && (b.1 - c.1).abs() < EPS)
        });
        if let Some(i) = kill {
            pts.remove(i);
            pts = dedupe(pts, closed);
        } else {
            break;
        }
    }
    pts
}
/// A polygon may be much larger than the viewport. Retain a single span
/// for wide entries and scan existing spans for wide queries. Never walk a
/// rectangle of unbounded size just because a file contains large coordinates.
#[derive(Clone, Copy)]
struct CellSpan {
    left: i64,
    top: i64,
    right: i64,
    bottom: i64,
}
impl CellSpan {
    fn wide(self) -> bool {
        self.right
            .abs_diff(self.left)
            .saturating_add(1)
            .saturating_mul(self.bottom.abs_diff(self.top).saturating_add(1))
            > 4096
    }
    fn intersects(self, other: Self) -> bool {
        self.left <= other.right
            && self.right >= other.left
            && self.top <= other.bottom
            && self.bottom >= other.top
    }
    fn cells(self) -> impl Iterator<Item = (i64, i64)> {
        (self.top..=self.bottom).flat_map(move |y| (self.left..=self.right).map(move |x| (x, y)))
    }
}

#[pyclass]
struct PolygonSpatialIndex {
    cell_size: f64,
    cells: HashMap<(i64, i64), HashSet<i64>>,
    spans: HashMap<i64, CellSpan>,
    wide: HashSet<i64>,
}
impl PolygonSpatialIndex {
    fn span(&self, bbox: Bbox, padding: f64) -> CellSpan {
        let (x, y, w, h) = bbox;
        let p = padding.max(0.);
        let cell = |v: f64| (v / self.cell_size).floor() as i64;
        CellSpan {
            left: cell(x - p),
            top: cell(y - p),
            right: cell(x + w + p),
            bottom: cell(y + h + p),
        }
    }
}
#[pymethods]
impl PolygonSpatialIndex {
    #[new]
    fn new(cell_size: f64) -> Self {
        Self {
            cell_size: cell_size.max(1.),
            cells: HashMap::new(),
            spans: HashMap::new(),
            wide: HashSet::new(),
        }
    }
    fn clear(&mut self) {
        self.cells.clear();
        self.spans.clear();
        self.wide.clear();
    }
    fn upsert(&mut self, polygon_id: i64, bbox: Bbox) {
        self.remove(polygon_id);
        let span = self.span(bbox, 0.);
        if span.left > span.right || span.top > span.bottom {
            return;
        }
        self.spans.insert(polygon_id, span);
        if span.wide() {
            self.wide.insert(polygon_id);
            return;
        }
        for cell in span.cells() {
            self.cells.entry(cell).or_default().insert(polygon_id);
        }
    }
    fn remove(&mut self, polygon_id: i64) {
        let Some(span) = self.spans.remove(&polygon_id) else {
            return;
        };
        if self.wide.remove(&polygon_id) {
            return;
        }
        for cell in span.cells() {
            if let Some(ids) = self.cells.get_mut(&cell) {
                ids.remove(&polygon_id);
                if ids.is_empty() {
                    self.cells.remove(&cell);
                }
            }
        }
    }
    fn query_bbox(&self, bbox: Bbox, padding: f64) -> HashSet<i64> {
        let span = self.span(bbox, padding);
        if span.left > span.right || span.top > span.bottom {
            return HashSet::new();
        }
        if span.wide() {
            return self
                .spans
                .iter()
                .filter_map(|(&id, &other)| span.intersects(other).then_some(id))
                .collect();
        }
        let mut out = HashSet::new();
        for cell in span.cells() {
            if let Some(ids) = self.cells.get(&cell) {
                out.extend(ids);
            }
        }
        out.extend(
            self.wide
                .iter()
                .copied()
                .filter(|id| span.intersects(self.spans[id])),
        );
        out
    }
    fn query_point(&self, x: f64, y: f64, padding: f64) -> HashSet<i64> {
        let p = padding.max(0.);
        self.query_bbox(
            (
                (x - p).floor(),
                (y - p).floor(),
                (p * 2.).ceil().max(1.),
                (p * 2.).ceil().max(1.),
            ),
            0.,
        )
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(polygon_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(ring_repeated, m)?)?;
    m.add_function(wrap_pyfunction!(ring_valid_small, m)?)?;
    m.add_function(wrap_pyfunction!(ring_vertex_move, m)?)?;
    m.add_function(wrap_pyfunction!(ring_edge_move, m)?)?;
    m.add_function(wrap_pyfunction!(ring_open_last, m)?)?;
    m.add_function(wrap_pyfunction!(ring_collapse, m)?)?;
    m.add_function(wrap_pyfunction!(ring_valid_geos, m)?)?;
    m.add_function(wrap_pyfunction!(buffer_ring, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_hover, m)?)?;
    m.add_function(wrap_pyfunction!(offset_conductors, m)?)?;
    m.add_function(wrap_pyfunction!(integer_points, m)?)?;
    m.add_class::<PolygonSpatialIndex>()?;
    m.add_class::<ContactSpatialIndex>()?;
    Ok(())
}

fn normalized(rect: Bbox) -> Bbox {
    let (x, y, w, h) = rect;
    (x.min(x + w), y.min(y + h), w.abs(), h.abs())
}
fn intersects(a: Bbox, b: Bbox) -> bool {
    let (x, y, w, h) = normalized(a);
    let (u, v, s, t) = normalized(b);
    w > 0. && h > 0. && s > 0. && t > 0. && x < u + s && u < x + w && y < v + t && v < y + h
}
#[pyclass]
struct ContactSpatialIndex {
    minimum_distance: f64,
    entries: Vec<(f64, f64, Bbox)>,
    grid: PolygonSpatialIndex,
}
#[pymethods]
impl ContactSpatialIndex {
    #[new]
    fn new(minimum_distance: f64, cell_size: f64) -> Self {
        Self {
            minimum_distance: minimum_distance.max(0.),
            entries: Vec::new(),
            grid: PolygonSpatialIndex::new(cell_size),
        }
    }
    fn add(&mut self, x: f64, y: f64, rect: Bbox) {
        let id = self.entries.len() as i64;
        self.entries.push((x, y, rect));
        self.grid.upsert(id, normalized(rect));
    }
    fn conflicts(&self, x: f64, y: f64, rect: Bbox) -> bool {
        let mut search = normalized(rect);
        let r = self.minimum_distance;
        if r > 0. {
            let (a, b, w, h) = search;
            let left = a.min(x - r);
            let top = b.min(y - r);
            search = (
                left,
                top,
                (a + w).max(x + r) - left,
                (b + h).max(y + r) - top,
            );
        }
        self.grid.query_bbox(search, 0.).iter().any(|&i| {
            let (ex, ey, existing) = self.entries[i as usize];
            intersects(rect, existing) || (r > 0. && (x - ex).powi(2) + (y - ey).powi(2) < r * r)
        })
    }
}

#[pyfunction]
pub(crate) fn ring_valid_geos(py: Python<'_>, points: Vec<Point>) -> PyResult<bool> {
    let shapely = py.import("shapely")?;
    let polygon = shapely.call_method1("polygons", (points,))?;
    Ok(shapely.call_method1("is_valid", (&polygon,))?.is_truthy()?
        && !shapely.call_method1("is_empty", (&polygon,))?.is_truthy()?
        && shapely
            .call_method1("area", (&polygon,))?
            .extract::<f64>()?
            > SEG)
}
#[pyfunction]
fn buffer_ring(py: Python<'_>, points: Vec<Point>, distance: f64) -> PyResult<Option<Vec<Point>>> {
    use pyo3::types::PyDict;
    let geometry_module = py.import("shapely.geometry")?;
    let polygon_type = geometry_module.getattr("Polygon")?;
    let mut geometry = polygon_type.call1((points,))?;
    if !geometry.getattr("is_valid")?.is_truthy()? {
        geometry = geometry.call_method1("buffer", (0.,))?;
    }
    if geometry.getattr("is_empty")?.is_truthy()? {
        return Ok(None);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("join_style", 2)?;
    kwargs.set_item("mitre_limit", 5.)?;
    let buffered = geometry.call_method("buffer", (distance,), Some(&kwargs))?;
    if buffered.getattr("is_empty")?.is_truthy()? {
        return Ok(None);
    }
    let chosen = if buffered.is_instance(&polygon_type)? {
        Some(buffered)
    } else if buffered.is_instance(&geometry_module.getattr("MultiPolygon")?)? {
        let mut best = None;
        let mut best_area = f64::NEG_INFINITY;
        for part in buffered.getattr("geoms")?.try_iter()? {
            let part = part?;
            if part.is_instance(&polygon_type)? && !part.getattr("is_empty")?.is_truthy()? {
                let area = part.getattr("area")?.extract::<f64>()?;
                if area > best_area {
                    best_area = area;
                    best = Some(part);
                }
            }
        }
        best
    } else {
        None
    };
    let Some(chosen) = chosen else {
        return Ok(None);
    };
    if chosen.getattr("is_empty")?.is_truthy()? {
        return Ok(None);
    }
    let exterior = chosen.getattr("exterior")?;
    if exterior.is_none() {
        return Ok(None);
    }
    let mut coords: Vec<Point> = exterior
        .getattr("coords")?
        .try_iter()?
        .map(|p| p?.extract())
        .collect::<PyResult<_>>()?;
    if coords.len() >= 2 && coords[0] == *coords.last().unwrap() {
        coords.pop();
    }
    Ok(if coords.len() < 3 { None } else { Some(coords) })
}

pub(crate) fn contains_polygon(
    py: Python<'_>,
    polygon: &Bound<'_, PyAny>,
    point: Point,
    contours: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<bool> {
    use pyo3::types::PyDict;
    let id = polygon.getattr("id")?;
    let contour = if let Some(contour) = contours
        .map(|c| c.get_item(&id))
        .transpose()?
        .flatten()
        .filter(|c| !c.is_none())
    {
        contour
    } else {
        let np = py.import("numpy")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", np.getattr("float32")?)?;
        np.call_method("asarray", (polygon.getattr("points")?,), Some(&kwargs))?
    };
    if contour.getattr("shape")?.get_item(0)?.extract::<usize>()? < 3 {
        return Ok(false);
    }
    let contour = contour.call_method1("reshape", ((-1, 1, 2),))?;
    Ok(py
        .import("cv2")?
        .call_method1("pointPolygonTest", (contour, point, false))?
        .extract::<f64>()?
        >= 0.)
}
#[pyfunction]
fn resolve_hover(
    py: Python<'_>,
    polygons: &Bound<'_, pyo3::types::PyDict>,
    holes: &Bound<'_, pyo3::types::PyDict>,
    x: f64,
    y: f64,
    contours: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Option<i64>> {
    let mut candidates = Vec::new();
    let mut hole_ids = Vec::new();
    for (id, polygon) in polygons.iter() {
        if !contains_polygon(py, &polygon, (x, y), contours)? {
            continue;
        }
        let pid = id.extract::<i64>()?;
        if polygon.getattr("is_hole")?.is_truthy()? {
            hole_ids.push(pid);
            continue;
        }
        let mut blocked = false;
        if let Some(children) = holes.get_item(&id)? {
            for hole in children.try_iter()? {
                if contains_polygon(py, &hole?, (x, y), contours)? {
                    blocked = true;
                    break;
                }
            }
        }
        if !blocked {
            candidates.push(pid);
        }
    }
    candidates.extend(hole_ids);
    let mut chosen = None;
    let mut area = f64::INFINITY;
    for id in candidates {
        let value = polygons
            .get_item(id)?
            .unwrap()
            .getattr("area")?
            .extract::<f64>()?;
        if chosen.is_none() || value < area {
            chosen = Some(id);
            area = value;
        }
    }
    Ok(chosen)
}

#[pyfunction]
fn offset_conductors<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, pyo3::types::PyList>,
    distance: f64,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let result = pyo3::types::PyList::empty(py);
    for polygon in polygons.iter() {
        let category = polygon.getattr("category")?.str()?.to_str()?.to_owned();
        if distance.abs() < 1e-9
            || polygon.getattr("is_hole")?.is_truthy()?
            || !["conductor", "metal_border", "metal_wide_gradient"].contains(&category.as_str())
            || polygon.getattr("points")?.len()? < 3
        {
            result.append(polygon.call_method0("clone")?)?;
            continue;
        }
        let Some(points) = buffer_ring(py, polygon.getattr("points")?.extract()?, distance)? else {
            continue;
        };
        let clone = polygon.call_method0("clone")?;
        let normalized = integer_points(py, &pyo3::types::PyList::new(py, points)?.into_any())?;
        let metrics = polygon_metrics(normalized.extract()?)?;
        clone.setattr("points", normalized)?;
        clone.setattr("area", metrics.0)?;
        clone.setattr("perimeter", metrics.1)?;
        clone.setattr("bbox", metrics.2)?;
        result.append(clone)?;
    }
    Ok(result)
}

#[pyfunction]
pub(crate) fn integer_points<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyFloat, PyInt, PyList, PyTuple};
    let builtins = py.import("builtins")?;
    let round = builtins.getattr("round")?;
    let int = builtins.getattr("int")?;
    let float = builtins.getattr("float")?;
    let pairs: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> = points
        .try_iter()?
        .map(|p| p?.extract())
        .collect::<PyResult<_>>()?;
    let mut all_integer = true;
    for (x, y) in &pairs {
        for c in [x, y] {
            if c.is_instance_of::<PyInt>() {
                continue;
            }
            if c.is_instance_of::<PyFloat>() {
                let rounded = round.call1((c,))?;
                let value = c.extract::<f64>()?;
                if rounded.eq(c)? || (value - rounded.extract::<f64>()?).abs() < 1e-9 {
                    continue;
                }
            }
            all_integer = false;
            break;
        }
        if !all_integer {
            break;
        }
    }
    let result = PyList::empty(py);
    for (x, y) in pairs {
        let both_int = x.is_instance_of::<PyInt>() && y.is_instance_of::<PyInt>();
        let mut values = Vec::new();
        for c in [x, y] {
            values.push(if all_integer {
                int.call1((c,))?
            } else if both_int {
                c
            } else {
                round.call1((float.call1((c,))?,))?
            });
        }
        result.append(PyTuple::new(py, values)?)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_polygons_use_bounded_index_storage() {
        let mut grid = PolygonSpatialIndex::new(1.);
        grid.upsert(7, (-50., 0., 260., 260.));
        assert!(
            grid.cells.len() <= 4096,
            "one polygon used {} cells",
            grid.cells.len()
        );
        assert!(grid.query_point(-3., 2., 0.).contains(&7));
        assert!(!grid.query_point(245., 2., 0.).contains(&7));
        grid.upsert(7, (1., 2., 1., 1.));
        assert!(!grid.query_point(-3., 2., 0.).contains(&7));
        assert!(grid
            .query_bbox((-100., -100., 1000., 1000.), 0.)
            .contains(&7));
        grid.remove(7);
        assert!(grid.query_point(1., 2., 0.).is_empty());
    }

    #[test]
    fn via_touching_is_distinct_from_overlap() {
        let mut index = ContactSpatialIndex::new(0., 8.);
        index.add(-1., 1., (-2., 0., 2., 2.));
        assert!(!index.conflicts(1., 1., (0., 0., 2., 2.)));
        assert!(index.conflicts(0.99, 1., (-0.01, 0., 2., 2.)));
    }
}
