use super::*;
use pyo3::exceptions::PyKeyError;

#[pyfunction]
pub fn pp_centroid(points: Vec<Point>) -> Point {
    if points.is_empty() {
        return (0., 0.);
    }
    let mut x = 0.;
    let mut y = 0.;
    for p in &points {
        x += p.0;
        y += p.1;
    }
    (x / points.len() as f64, y / points.len() as f64)
}
#[pyfunction]
pub fn pp_stamp(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let reference = objects(reference)?;
    for p in objects(target)? {
        let c = pp_centroid(p.getattr("points")?.extract()?);
        let mut best = None;
        let mut best_area = f64::INFINITY;
        for candidate in &reference {
            if hole(candidate)? != hole(&p)? || candidate.getattr("points")?.len()? == 0 {
                continue;
            }
            let (x, y, w, h) = candidate.getattr("bbox")?.extract::<Bbox>()?;
            if !(x as f64 <= c.0
                && c.0 <= (x + w) as f64
                && y as f64 <= c.1
                && c.1 <= (y + h) as f64)
            {
                continue;
            }
            if pp_contains(py, candidate, c)? {
                let area = candidate.getattr("area")?.extract::<f64>()?.abs();
                if best.is_none() || area < best_area {
                    best = Some(candidate);
                    best_area = area;
                }
            }
        }
        if let Some(best) = best {
            for name in ["category", "shape_hint", "reject_reason"] {
                p.setattr(name, best.getattr(name)?.str()?)?;
            }
        }
    }
    Ok(())
}
#[pyfunction]
pub fn pp_relabel(py: Python<'_>, polygons: &Bound<'_, PyAny>, start: i64) -> PyResult<Py<PyAny>> {
    let polys = objects(polygons)?;
    let mut ids = HashMap::new();
    let mut next = start.max(1);
    for p in &polys {
        ids.entry(id(p)?).or_insert_with(|| {
            let n = next;
            next += 1;
            n
        });
    }
    let mut out = Vec::new();
    for p in polys {
        let q = p.call_method0("clone")?;
        q.setattr("id", ids[&id(&p)?])?;
        if let Some(pid) = parent(&q)? {
            q.setattr("parent_id", ids.get(&pid).copied())?;
        }
        out.push(q);
    }
    list(py, out)
}
#[pyfunction]
pub fn pp_next_id(polygons: &Bound<'_, PyAny>) -> PyResult<i64> {
    let ids = objects(polygons)?
        .iter()
        .map(id)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(ids.into_iter().max().map_or(1, |i| i + 1))
}
#[pyclass(name = "PostprocessUnionFind", module = "contour._native.backend")]
struct UnionFind {
    parent: HashMap<i64, i64>,
}
#[pymethods]
impl UnionFind {
    #[new]
    fn new(items: Vec<i64>) -> Self {
        Self {
            parent: items.into_iter().map(|i| (i, i)).collect(),
        }
    }
    fn find(&mut self, mut item: i64) -> PyResult<i64> {
        let mut root = item;
        while *self
            .parent
            .get(&root)
            .ok_or_else(|| PyKeyError::new_err(root))?
            != root
        {
            root = self.parent[&root];
        }
        while item != root {
            let next = self.parent[&item];
            self.parent.insert(item, root);
            item = next;
        }
        Ok(root)
    }
    fn union(&mut self, a: i64, b: i64) -> PyResult<()> {
        let a = self.find(a)?;
        let b = self.find(b)?;
        if a != b {
            self.parent.insert(b, a);
        }
        Ok(())
    }
}
#[pyfunction]
pub fn pp_children(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    for p in objects(polygons)? {
        if let Some(pid) = parent(&p)? {
            if let Some(children) = out.get_item(pid)? {
                children.call_method1("append", (id(&p)?,))?;
            } else {
                out.set_item(pid, vec![id(&p)?])?;
            }
        }
    }
    Ok(out.unbind())
}
#[pyfunction]
pub fn pp_pad(bbox: Bbox, padding: i64) -> Bbox {
    let (x, y, w, h) = bbox;
    (x - padding, y - padding, w + 2 * padding, h + 2 * padding)
}
#[pyfunction]
pub fn pp_root_map(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    let polys = objects(polygons)?;
    let mut by_id = HashMap::new();
    for p in &polys {
        by_id.insert(id(p)?, parent(p)?);
    }
    let roots = PyDict::new(py);
    let mut cache = HashMap::new();
    for polygon in polys {
        let original = id(&polygon)?;
        if cache.contains_key(&original) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut chain = Vec::new();
        let mut current = original;
        let root = loop {
            let Some(parent) = by_id.get(&current) else {
                break original;
            };
            if let Some(root) = cache.get(&current) {
                break *root;
            }
            if !seen.insert(current) {
                break current;
            }
            chain.push(current);
            let Some(parent) = parent else {
                break current;
            };
            current = *parent;
        };
        for node in chain {
            cache.insert(node, root);
            roots.set_item(node, root)?;
        }
    }
    Ok(roots.unbind())
}
pub fn union_boxes(boxes: &[Bbox]) -> Bbox {
    let x = boxes.iter().map(|b| b.0).min().unwrap();
    let y = boxes.iter().map(|b| b.1).min().unwrap();
    let r = boxes.iter().map(|b| b.0 + b.2).max().unwrap();
    let b = boxes.iter().map(|b| b.1 + b.3).max().unwrap();
    (x, y, (r - x).max(1), (b - y).max(1))
}
#[pyfunction]
pub fn pp_root_boxes(py: Python<'_>, polygons: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    let root_map = pp_root_map(py, polygons)?.into_bound(py);
    let roots = PySet::empty(py)?;
    let polys = objects(polygons)?;
    for p in &polys {
        if parent(p)?.is_none() && !hole(p)? && !pp_via(p)? {
            roots.add(id(p)?)?;
        }
    }
    let mut grouped: HashMap<i64, Vec<Bbox>> = HashMap::new();
    for p in &polys {
        let Some(root) = root_map.get_item(id(p)?)? else {
            continue;
        };
        let root = root.extract::<i64>()?;
        let bbox = p.getattr("bbox")?;
        if roots.contains(root)? && !bbox.is_none() {
            grouped.entry(root).or_default().push(bbox.extract()?);
        }
    }
    let out = PyDict::new(py);
    for root in roots.try_iter()? {
        let root = root?.extract::<i64>()?;
        let boxes = grouped.get(&root);
        let b = if let Some(b) = boxes.filter(|b| !b.is_empty()) {
            pp_pad(union_boxes(b), 2)
        } else {
            (0, 0, 1, 1)
        };
        out.set_item(root, b)?;
    }
    Ok(out.unbind())
}
#[pyfunction]
pub fn pp_collect(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    root: i64,
    by_id: &Bound<'_, PyAny>,
    children: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let by_id = if by_id.is_truthy()? {
        by_id.clone()
    } else {
        let map = PyDict::new(py);
        for p in objects(polygons)? {
            map.set_item(id(&p)?, p)?;
        }
        map.into_any()
    };
    let children = if children.is_truthy()? {
        children.clone()
    } else {
        pp_children(py, polygons)?.into_bound(py).into_any()
    };
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    while let Some(pid) = pending.pop() {
        if seen.contains(&pid) || !by_id.contains(pid)? {
            continue;
        }
        seen.insert(pid);
        out.push(by_id.get_item(pid)?);
        let values = children
            .call_method1("get", (pid, Vec::<i64>::new()))?
            .extract::<Vec<i64>>()?;
        pending.extend(values);
    }
    list(py, out)
}
#[pyfunction]
pub fn pp_family_box(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    root: i64,
    by_id: &Bound<'_, PyAny>,
    children: &Bound<'_, PyAny>,
    root_boxes: &Bound<'_, PyAny>,
) -> PyResult<Bbox> {
    if !root_boxes.is_none() {
        let cached = root_boxes.call_method1("get", (root,))?;
        if !cached.is_none() {
            return cached.extract();
        }
    }
    let family = pp_collect(py, polygons, root, by_id, children)?.into_bound(py);
    let mut boxes = Vec::new();
    for p in objects(&family)? {
        let bbox = p.getattr("bbox")?;
        if !bbox.is_none() {
            boxes.push(bbox.extract()?);
        }
    }
    Ok(if boxes.is_empty() {
        (0, 0, 1, 1)
    } else {
        pp_pad(union_boxes(&boxes), 2)
    })
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UnionFind>()?;
    m.add_function(wrap_pyfunction!(pp_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(pp_stamp, m)?)?;
    m.add_function(wrap_pyfunction!(pp_relabel, m)?)?;
    m.add_function(wrap_pyfunction!(pp_next_id, m)?)?;
    m.add_function(wrap_pyfunction!(pp_children, m)?)?;
    m.add_function(wrap_pyfunction!(pp_pad, m)?)?;
    m.add_function(wrap_pyfunction!(pp_root_map, m)?)?;
    m.add_function(wrap_pyfunction!(pp_root_boxes, m)?)?;
    m.add_function(wrap_pyfunction!(pp_collect, m)?)?;
    m.add_function(wrap_pyfunction!(pp_family_box, m)?)?;
    Ok(())
}
