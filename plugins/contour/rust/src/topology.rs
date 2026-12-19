//! Incremental traversal keeps the candidate iterator in place on pause.
//! GEOS supplies the exact predicates through the existing Shapely runtime.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyIterator};
use std::collections::{HashSet, VecDeque};

type Key = (String, String, i64);

#[pyclass(module = "contour._native.backend")]
struct TraceCursor {
    index: Py<PyAny>,
    pending: Option<Py<PyAny>>,
    current: Option<Py<PyAny>>,
    candidates: Option<Py<PyIterator>>,
    queue: VecDeque<Py<PyAny>>,
    seen: HashSet<Key>,
    complete: bool,
}

#[pymethods]
impl TraceCursor {
    #[new]
    fn new(index: Py<PyAny>, seed: Py<PyAny>) -> Self {
        Self {
            index,
            pending: Some(seed),
            current: None,
            candidates: None,
            queue: VecDeque::new(),
            seen: HashSet::new(),
            complete: false,
        }
    }

    #[pyo3(signature=(limit=None,cancelled=None))]
    fn advance(
        &mut self,
        py: Python<'_>,
        limit: Option<i64>,
        cancelled: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(HashSet<Key>, bool, bool)> {
        let target = limit.unwrap_or(self.seen.len() as i64 + 1000);
        if target <= 0 {
            return Err(PyValueError::new_err("Trace limit must be positive"));
        }
        let index = self.index.bind(py);
        let vias = index.getattr("via_layers")?;
        while !self.complete {
            if let Some(stop) = cancelled {
                if stop.call0()?.is_truthy()? {
                    return Ok((self.seen.clone(), false, true));
                }
            }
            if let Some(obj) = &self.pending {
                if self.seen.len() >= target as usize {
                    break;
                }
                self.seen.insert(obj.bind(py).getattr("key")?.extract()?);
                self.queue.push_back(self.pending.take().unwrap());
            }
            let next = self
                .candidates
                .as_ref()
                .and_then(|it| it.bind(py).clone().next())
                .transpose()?;
            let Some(candidate) = next else {
                let Some(current) = self.queue.pop_front() else {
                    self.complete = true;
                    break;
                };
                self.candidates = Some(
                    index
                        .call_method1("_adjacent_candidates", (current.bind(py),))?
                        .try_iter()?
                        .unbind(),
                );
                self.current = Some(current);
                continue;
            };
            let key: Key = candidate.getattr("key")?.extract()?;
            if self.seen.contains(&key)
                || (candidate.getattr("is_via")?.is_truthy()? && !vias.contains(&key.0)?)
            {
                continue;
            }
            let current = self
                .current
                .as_ref()
                .expect("candidate iterator has a source")
                .bind(py);
            let a = candidate.getattr("geometry")?;
            let b = current.getattr("geometry")?;
            let connected = if current.getattr("key")?.get_item(0)?.eq(&key.0)? {
                a.call_method1("intersects", (b,))?
            } else {
                // A via must overlap the metal interior, not just touch an edge.
                a.call_method1("relate_pattern", (b, "T********"))?
            };
            if connected.is_truthy()? {
                self.pending = Some(candidate.unbind());
            }
        }
        Ok((self.seen.clone(), self.complete, false))
    }
}

#[pyfunction]
fn observation_mask<'py>(data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let white = data.call_method1("__eq__", (255,))?;
    if !white
        .call_method1("__or__", (data.call_method1("__eq__", (0,))?,))?
        .call_method0("all")?
        .is_truthy()?
    {
        return Err(PyValueError::new_err(
            "В маске допустимы только значения 0 и 255",
        ));
    }
    Ok(white)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(observation_mask, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_geometry_layers, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_compare, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_local_context, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_wire_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_neighbor_transform, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_project_layers, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_context_summary, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(inspection_signature, m)?)?;
    m.add_class::<TraceCursor>()
}
#[pyfunction]
fn inspection_geometry_layers<'py>(
    polygons: &Bound<'py, PyAny>,
    conductor: &str,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::{PyDict, PyList};
    let py = polygons.py();
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    let items = polygons.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut roots = HashSet::new();
    let holes = PyDict::new(py);
    for item in &items {
        if !item.getattr("is_hole")?.is_truthy()? {
            roots.insert(item.getattr("id")?.extract::<i64>()?);
        }
    }
    for item in &items {
        if item.getattr("is_hole")?.is_truthy()? {
            let parent = item.getattr("parent_id")?.extract::<Option<i64>>()?;
            if !parent.is_some_and(|v| roots.contains(&v)) {
                return Err(PyValueError::new_err(format!(
                    "Вырез {} без родительского полигона",
                    item.getattr("id")?
                )));
            }
            let parent = parent.unwrap();
            if !holes.contains(parent)? {
                holes.set_item(parent, PyList::empty(py))?;
            }
            holes
                .get_item(parent)?
                .unwrap()
                .call_method1("append", (item.getattr("points")?,))?;
        }
    }
    let layers = PyDict::new(py);
    layers.set_item(conductor, PyDict::new(py))?;
    layers.set_item("via", PyDict::new(py))?;
    for item in &items {
        if !item.getattr("is_hole")?.is_truthy()? {
            let id = item.getattr("id")?;
            let inner = holes
                .get_item(&id)?
                .unwrap_or_else(|| PyList::empty(py).into_any());
            let shape = polygon.call1((item.getattr("points")?, inner))?;
            if shape.getattr("is_empty")?.is_truthy()? || !shape.getattr("is_valid")?.is_truthy()? {
                return Err(PyValueError::new_err(format!(
                    "Проверьте контур объекта {id}: некорректная геометрия"
                )));
            }
            let via =
                item.getattr("category")?.eq("via")? || item.getattr("shape_hint")?.eq("box")?;
            layers
                .get_item(if via { "via" } else { conductor })?
                .unwrap()
                .set_item(id, shape)?;
        }
    }
    Ok(layers)
}
#[pyfunction]
fn inspection_compare<'py>(
    snapshot: &Bound<'py, PyAny>,
    finding: &Bound<'py, PyAny>,
    limit: i64,
    stop: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::types::{PyList, PyTuple};
    let py = snapshot.py();
    let shapely = py.import("shapely")?;
    let patch = finding.getattr("patch")?;
    let index = snapshot.getattr("index")?;
    let frame = snapshot.getattr("frame")?;
    let layer = finding.getattr("layer")?;
    let ids = finding.getattr("polygon_ids")?;
    let mut bounds = patch.getattr("envelope")?;
    let old_site = finding
        .getattr("old_xy")
        .or_else(|e| {
            if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) {
                Ok(py.None().into_bound(py))
            } else {
                Err(e)
            }
        })?
        .is_truthy()?;
    if old_site {
        let old = index
            .getattr("objects")?
            .get_item((&layer, &frame, ids.get_item(0)?))?;
        bounds = bounds
            .call_method1("union", (old.getattr("geometry")?,))?
            .getattr("envelope")?;
    }
    let (left, top, right, bottom): (f64, f64, f64, f64) = bounds.getattr("bounds")?.extract()?;
    let margin = 4f64.max((right - left).max(bottom - top) * 0.6);
    let clip = shapely.call_method1(
        "box",
        (left - margin, top - margin, right + margin, bottom + margin),
    )?;
    let before = PyList::empty(py);
    let after = PyList::empty(py);
    let kind: String = finding.getattr("kind")?.extract()?;
    let removed = matches!(
        kind.as_str(),
        "extra_metal" | "narrow_bridge" | "point_touch" | "extra_via"
    );
    for object in index.call_method1("query", (&layer, &clip))?.try_iter()? {
        if stop.call_method0("is_set")?.is_truthy()? {
            return Ok(py.None().into_bound(py));
        }
        let object = object?;
        let mut fragment = object
            .getattr("geometry")?
            .call_method1("intersection", (&clip,))?;
        before.append(&fragment)?;
        let key = object.getattr("key")?;
        if key.get_item(1)?.eq(&frame)? && ids.contains(key.get_item(2)?)? {
            if old_site {
                continue;
            }
            if removed {
                fragment = fragment.call_method1("difference", (&patch,))?;
            }
        }
        after.append(fragment)?;
    }
    if !removed {
        after.append(patch.call_method1("intersection", (&clip,))?)?;
    }
    let message = py.import("contour.topology_trace")?.call_method1(
        "preview_change",
        (index, frame, finding, limit, stop.getattr("is_set")?),
    )?;
    Ok(PyTuple::new(
        py,
        [
            message,
            clip.getattr("bounds")?,
            shapely.call_method1("union_all", (before,))?,
            shapely.call_method1("union_all", (after,))?,
        ],
    )?
    .into_any())
}
#[pyfunction]
fn inspection_local_context(
    findings: &Bound<'_, PyAny>,
    extent: (f64, f64, f64, f64),
    max_gap: f64,
) -> PyResult<Vec<(i64, String)>> {
    use pyo3::types::{PyDict, PyList, PyTuple};
    let py = findings.py();
    let shapely = py.import("shapely")?;
    let border = shapely.call_method1("box", extent)?.getattr("boundary")?;
    let groups = PyDict::new(py);
    let signatures = PyDict::new(py);
    let items = findings.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let round = py.import("builtins")?.getattr("round")?;
    for (i, f) in items.iter().enumerate() {
        let kind = f.getattr("kind")?;
        if !kind.eq("collinear_gap")? && !kind.eq("t_gap")? {
            continue;
        }
        let measurement = f.getattr("evidence")?;
        let signature = PyTuple::new(
            py,
            [
                f.getattr("layer")?,
                kind,
                round.call1((measurement.get_item("end_width")?, 1))?,
                round.call1((measurement.get_item("gap")?, 1))?,
            ],
        )?;
        signatures.set_item(i, &signature)?;
        if !groups.contains(&signature)? {
            groups.set_item(&signature, PyList::empty(py))?;
        }
        groups
            .get_item(&signature)?
            .unwrap()
            .call_method1("append", (f.getattr("patch")?.getattr("centroid")?,))?;
    }
    let trees = PyDict::new(py);
    for (s, sites) in groups.iter() {
        if sites.len()? >= 3 {
            trees.set_item(s, shapely.call_method1("STRtree", (sites,))?)?;
        }
    }
    let mut result = vec![];
    for (i, f) in items.iter().enumerate() {
        let mut notes = vec![];
        let patch = f.getattr("patch")?;
        if patch
            .call_method1("distance", (&border,))?
            .extract::<f64>()?
            <= max_gap
        {
            notes.push("У границы наблюдаемого кадра".to_string());
        }
        if let Some(signature) = signatures.get_item(i)? {
            if let Some(tree) = trees.get_item(signature)? {
                let kw = PyDict::new(py);
                kw.set_item("predicate", "dwithin")?;
                kw.set_item(
                    "distance",
                    12. * max_gap.max(
                        f.getattr("evidence")?
                            .get_item("end_width")?
                            .extract::<f64>()?,
                    ),
                )?;
                let count = tree
                    .call_method("query", (patch.getattr("centroid")?,), Some(&kw))?
                    .len()?;
                if count >= 3 {
                    notes.push(format!(
                        "Похожие окончания повторяются в окрестности: {count}"
                    ));
                }
            }
        }
        result.push((-(notes.len() as i64), notes.join(". ")));
    }
    Ok(result)
}
#[pyfunction]
fn inspection_wire_candidates<'py>(
    frame: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    shapes: &Bound<'py, pyo3::types::PyDict>,
    limits: (f64, f64),
    previous: &Bound<'py, PyAny>,
    cancelled: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::types::{PyDict, PyList, PyTuple};
    let py = frame.py();
    let module = py.import("contour.application.topology_inspection")?;
    let old = if previous.is_truthy()? && previous.getattr("frame")?.eq(frame)? {
        previous.getattr("wire_cache")?
    } else {
        py.None().into_bound(py)
    };
    let mut region = None;
    let retained = PyList::empty(py);
    let max = limits.0.max(limits.1);
    if old.is_truthy()? && old.getattr("limits")?.extract::<(f64, f64)>()? == limits {
        let metal = old.getattr("metal")?;
        let changed = PyList::empty(py);
        let keys = metal
            .call_method0("keys")?
            .call_method1("__or__", (shapes.call_method0("keys")?,))?;
        for key in keys.try_iter()? {
            let key = key?;
            let a = metal.call_method1("get", (&key,))?;
            let b = shapes.call_method1("get", (&key,))?;
            if !a.eq(&b)? {
                if !a.is_none() {
                    changed.append(a)?;
                }
                if !b.is_none() {
                    changed.append(b)?;
                }
            }
        }
        if changed.is_empty() {
            return Ok(old);
        }
        let shapely = py.import("shapely")?;
        let bounds = shapely
            .call_method1("total_bounds", (changed,))?
            .extract::<Vec<f64>>()?;
        let bounds = (bounds[0], bounds[1], bounds[2], bounds[3]);
        let kw = PyDict::new(py);
        kw.set_item("join_style", "mitre")?;
        let r = shapely
            .call_method1("box", bounds)?
            .call_method("buffer", (max,), Some(&kw))?;
        for f in old.getattr("findings")?.try_iter()? {
            let f = f?;
            if !r
                .call_method1("intersects", (f.getattr("patch")?,))?
                .is_truthy()?
            {
                retained.append(f)?;
            }
        }
        region = Some(r);
    }
    let local = if let Some(r) = &region {
        let local = PyDict::new(py);
        for obj in index.call_method1("query", ("M1", r, max))?.try_iter()? {
            let obj = obj?;
            let key = obj.getattr("key")?;
            if key.get_item(1)?.eq(frame)? {
                local.set_item(key.get_item(2)?, obj.getattr("geometry")?)?;
            }
        }
        local
    } else {
        shapes.clone()
    };
    let metal = PyDict::new(py);
    metal.set_item("M1", local)?;
    let kw = PyDict::new(py);
    kw.set_item("max_gap", limits.0)?;
    kw.set_item("bridge_width", limits.1)?;
    kw.set_item("cancelled", cancelled)?;
    let found = py.import("contour.topology_detectors")?.call_method(
        "detect_topology",
        (metal, PyDict::new(py)),
        Some(&kw),
    )?;
    let found = if let Some(r) = region {
        for f in found.try_iter()? {
            let f = f?;
            if r.call_method1("intersects", (f.getattr("patch")?,))?
                .is_truthy()?
            {
                retained.append(f)?;
            }
        }
        let ranked = PyList::empty(py);
        for (i, f) in retained.iter().enumerate() {
            let key = PyTuple::new(
                py,
                [
                    f.getattr("score")?.call_method0("__neg__")?,
                    f.getattr("layer")?,
                    f.getattr("xy")?,
                    f.getattr("kind")?,
                    f.getattr("polygon_ids")?,
                ],
            )?;
            ranked.append((key, i, f))?;
        }
        ranked.call_method0("sort")?;
        PyList::new(
            py,
            ranked
                .iter()
                .map(|v| v.get_item(2))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any()
    } else {
        found
    };
    module.getattr("WireCache")?.call1((
        shapes,
        limits,
        PyTuple::new(py, found.try_iter()?.collect::<PyResult<Vec<_>>>()?)?,
    ))
}
type NeighborTransform<'py> = (Vec<f64>, Bound<'py, PyAny>);
#[pyfunction]
fn inspection_neighbor_transform<'py>(
    active: &Bound<'py, PyAny>,
    neighbor: &Bound<'py, PyAny>,
    size: (usize, usize),
) -> PyResult<NeighborTransform<'py>> {
    let py = active.py();
    let inverse = active;
    let matrix = inverse.call_method1("__matmul__", (neighbor,))?;
    let indices = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)];
    let transform = indices
        .iter()
        .map(|&key| matrix.get_item(key)?.extract::<f64>())
        .collect::<PyResult<Vec<_>>>()?;
    let footprint = py.import("shapely.affinity")?.call_method1(
        "affine_transform",
        (
            py.import("shapely")?.call_method1(
                "box",
                (-0.5, -0.5, size.0 as f64 - 0.5, size.1 as f64 - 0.5),
            )?,
            transform.clone(),
        ),
    )?;
    Ok((transform, footprint))
}
#[pyfunction]
fn inspection_project_layers<'py>(
    layers: &Bound<'py, pyo3::types::PyDict>,
    transform: Vec<f64>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use pyo3::types::PyDict;
    let py = layers.py();
    let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
    let result = PyDict::new(py);
    for (key, items) in layers.iter() {
        let out = PyDict::new(py);
        for (id, shape) in items.cast::<PyDict>()?.iter() {
            out.set_item(id, affine.call1((shape, transform.clone()))?)?;
        }
        result.set_item(key, out)?;
    }
    Ok(result)
}

#[pyfunction]
fn inspection_inverse<'py>(matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    matrix
        .py()
        .import("numpy")?
        .getattr("linalg")?
        .call_method1("inv", (matrix,))
}
type ContextSummary<'py> = (i64, i64, Option<(String, Bound<'py, PyAny>)>, i64);
#[pyfunction]
fn inspection_context_summary<'py>(
    sources: &Bound<'py, PyAny>,
    cells: &Bound<'py, pyo3::types::PyDict>,
    patch: &Bound<'py, PyAny>,
    pins: bool,
) -> PyResult<ContextSummary<'py>> {
    let (mut support, mut contradictions) = (0, 0);
    let mut nearest = None;
    let mut nearest_distance = f64::INFINITY;
    for source in sources.try_iter()? {
        let source = source?;
        if source.get_item("vote")?.eq("support")? {
            support += 1;
        }
        if source.get_item("vote")?.eq("contradiction")? {
            contradictions += 1;
        }
        if source.get_item("source_type")?.eq("cell")? {
            let name = source.get_item("source")?;
            if let Some(cell) = cells.get_item(&name)? {
                let distance = cell.call_method1("distance", (patch,))?.extract::<f64>()?;
                if nearest.is_none() || distance < nearest_distance {
                    nearest = Some((name.extract()?, cell));
                    nearest_distance = distance;
                }
            }
        }
    }
    Ok((
        support,
        contradictions,
        nearest,
        3 * (support - contradictions) - i64::from(pins),
    ))
}
#[pyfunction]
fn inspection_overlap(bounds: &Bound<'_, PyAny>, footprint: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(bounds
        .call_method1("intersection", (footprint,))?
        .getattr("area")?
        .extract::<f64>()?
        > 0.)
}
#[pyfunction]
fn inspection_signature<'py>(
    finding: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((
        finding.getattr("layer")?,
        finding
            .getattr("patch")?
            .call_method0("normalize")?
            .getattr("wkb")?,
    ))
}
