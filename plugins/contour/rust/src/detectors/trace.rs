use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet};
use std::collections::HashSet;
type Key = (String, String, i64);
fn fresh(index: &Bound<'_, PyAny>, layer: &str, frame: &str, serial: &mut i64) -> PyResult<Key> {
    loop {
        let key = (layer.to_string(), frame.to_string(), *serial);
        *serial -= 1;
        if index.call_method1("_lookup", (&key,))?.is_none() {
            return Ok(key);
        }
    }
}
#[pyfunction]
pub fn preview_change(
    py: Python<'_>,
    index: Bound<'_, PyAny>,
    frame: &str,
    finding: Bound<'_, PyAny>,
    limit: i64,
    cancel: Option<Bound<'_, PyAny>>,
) -> PyResult<String> {
    let layer: String = finding.getattr("layer")?.extract()?;
    let kind: String = finding.getattr("kind")?.extract()?;
    let patch = finding.getattr("patch")?;
    let via = kind.ends_with("_via");
    let via_layers = index.getattr("via_layers")?;
    if via && !via_layers.contains(&layer)? {
        return Ok("Не задана пара слоёв перехода для проверки достижимости".into());
    }
    let objects = index.getattr("objects")?;
    let mut originals = vec![];
    for id in finding.getattr("polygon_ids")?.try_iter()? {
        originals.push(objects.get_item((&layer, frame, id?))?);
    }
    let removed = PySet::empty(py)?;
    let added = PyList::empty(py);
    let mut terminals: Vec<(Key, Key)> = vec![];
    let mut serial = -1;
    let constructor = py
        .import("contour.topology_trace")?
        .getattr("TraceObject")?;
    if via {
        let mut footprints = vec![patch.clone()];
        for obj in &originals {
            footprints.push(obj.getattr("geometry")?);
        }
        for metal in via_layers.get_item(&layer)?.try_iter()? {
            let metal = metal?;
            let mut contacts = HashSet::<Key>::new();
            for footprint in &footprints {
                for obj in index
                    .call_method1("query", (&metal, footprint))?
                    .try_iter()?
                {
                    let obj = obj?;
                    if obj
                        .getattr("geometry")?
                        .call_method1("relate_pattern", (footprint, "T********"))?
                        .is_truthy()?
                    {
                        contacts.insert(obj.getattr("key")?.extract()?);
                    }
                }
            }
            let mut contacts: Vec<_> = contacts.into_iter().collect();
            contacts.sort();
            for key in contacts {
                terminals.push((key.clone(), key));
            }
        }
    }
    if matches!(
        kind.as_str(),
        "missing_via" | "shifted_via" | "missing_metal" | "collinear_gap" | "t_gap"
    ) {
        if kind == "shifted_via" {
            if originals.len() != 1 {
                return Err(PyValueError::new_err(
                    "A shifted via must identify exactly one original contact",
                ));
            }
            let key = originals[0].getattr("key")?;
            removed.add(&key)?;
            added.append(constructor.call1((key, &patch, true))?)?;
        } else {
            added.append(constructor.call1((
                fresh(&index, &layer, frame, &mut serial)?,
                &patch,
                via,
            ))?)?;
        }
        if !via {
            let mut keys = vec![];
            for obj in index.call_method1("query", (&layer, &patch))?.try_iter()? {
                keys.push(obj?.getattr("key")?.extract::<Key>()?);
            }
            keys.sort();
            for key in keys {
                terminals.push((key.clone(), key));
            }
        }
    } else if matches!(
        kind.as_str(),
        "extra_metal" | "extra_via" | "narrow_bridge" | "point_touch"
    ) {
        for obj in &originals {
            let geometry = obj.getattr("geometry")?;
            let remaining = geometry.call_method1("difference", (&patch,))?;
            if remaining
                .call_method1("equals", (&geometry,))?
                .is_truthy()?
            {
                continue;
            }
            let key: Key = obj.getattr("key")?.extract()?;
            removed.add(&key)?;
            let pieces = if remaining.getattr("geom_type")?.eq("Polygon")? {
                vec![remaining]
            } else {
                remaining
                    .getattr("geoms")?
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()?
            };
            for geom in pieces {
                if !geom.getattr("geom_type")?.eq("Polygon")?
                    || geom.getattr("is_empty")?.is_truthy()?
                {
                    continue;
                }
                let new_key = fresh(&index, &layer, frame, &mut serial)?;
                added.append(constructor.call1((&new_key, geom, via))?)?;
                if !via {
                    terminals.push((key.clone(), new_key));
                }
            }
        }
        if !via && terminals.len() < 2 {
            let mut neighbors = HashSet::<Key>::new();
            for obj in &originals {
                for other in index
                    .call_method1("_adjacent_candidates", (obj,))?
                    .try_iter()?
                {
                    let other = other?;
                    let key: Key = other.getattr("key")?.extract()?;
                    if !removed.contains(&key)?
                        && other
                            .getattr("geometry")?
                            .call_method1("intersects", (obj.getattr("geometry")?,))?
                            .is_truthy()?
                    {
                        neighbors.insert(key);
                    }
                }
            }
            let mut neighbors: Vec<_> = neighbors.into_iter().collect();
            neighbors.sort();
            for key in neighbors {
                terminals.push((key.clone(), key));
            }
        }
    } else {
        return Err(PyValueError::new_err(format!(
            "Unknown topology edit {}",
            finding.getattr("kind")?.repr()?.to_str()?
        )));
    }
    if terminals.len() < 2 {
        return Ok("Недостаточно локальных контактов для сравнения достижимости".into());
    }
    let kw = PyDict::new(py);
    kw.set_item("removed", removed)?;
    kw.set_item("added", added)?;
    let preview = index.call_method("with_patch", (), Some(&kw))?;
    let before = index
        .call_method1("start", (&terminals[0].0,))?
        .call_method1("advance", (limit, &cancel))?;
    let after = preview
        .call_method1("start", (&terminals[0].1,))?
        .call_method1("advance", (limit, &cancel))?;
    if before.getattr("cancelled")?.is_truthy()? || after.getattr("cancelled")?.is_truthy()? {
        return Ok("Сравнение остановлено".into());
    }
    let mut previous = HashSet::new();
    let mut current = HashSet::new();
    for (i, (a, b)) in terminals.iter().enumerate() {
        if before.getattr("keys")?.contains(a)? {
            previous.insert(i);
        }
        if after.getattr("keys")?.contains(b)? {
            current.insert(i);
        }
    }
    let message = format!(
        "Достижимые контакты в загруженной области: {} → {} из {}",
        previous.len(),
        current.len(),
        terminals.len()
    );
    if !(before.getattr("complete")?.is_truthy()? && after.getattr("complete")?.is_truthy()?) {
        return Ok(message + " · достигнут лимит, показаны только посещённые контакты");
    }
    Ok(format!(
        "{} (+{} / −{})",
        message,
        current.difference(&previous).count(),
        previous.difference(&current).count()
    ))
}
#[pyfunction]
fn trace_index_init(
    index: &Bound<'_, PyAny>,
    objects: &Bound<'_, PyAny>,
    vias: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let py = index.py();
    let mapping = py.import("types")?.getattr("MappingProxyType")?;
    let reverse = PyDict::new(py);
    for (via, pair) in vias.iter() {
        let (lower, upper): (String, String) = pair.extract()?;
        if lower == upper || vias.contains(&lower)? || vias.contains(&upper)? {
            return Err(PyValueError::new_err(format!(
                "Via layer {:?} must connect two different metal layers",
                via.extract::<String>()?
            )));
        }
        for metal in [lower, upper] {
            if !reverse.contains(&metal)? {
                reverse.set_item(&metal, PyList::empty(py))?;
            }
            reverse
                .get_item(metal)?
                .unwrap()
                .call_method1("append", (&via,))?;
        }
    }
    let local = PyDict::new(py);
    let layers = PyDict::new(py);
    let shapely = py.import("shapely")?;
    let polygon = shapely.getattr("Polygon")?;
    for obj in objects.try_iter()? {
        let obj = obj?;
        let key = obj.getattr("key")?;
        if local.contains(&key)? {
            return Err(PyValueError::new_err(format!(
                "Duplicate trace object {}",
                key.repr()?
            )));
        }
        let shape = obj.getattr("geometry")?;
        if !shape.is_instance(&polygon)?
            || shape.getattr("is_empty")?.is_truthy()?
            || !shape.getattr("is_valid")?.is_truthy()?
        {
            return Err(PyValueError::new_err(format!(
                "Trace object {} requires one valid, nonempty polygon",
                key.repr()?
            )));
        }
        local.set_item(&key, &obj)?;
        let layer = key.get_item(0)?;
        if !layers.contains(&layer)? {
            layers.set_item(&layer, PyList::empty(py))?;
        }
        layers
            .get_item(layer)?
            .unwrap()
            .call_method1("append", (obj,))?;
    }
    let trees = PyDict::new(py);
    for (layer, items) in layers.iter() {
        let geometries = items
            .try_iter()?
            .map(|o| o?.getattr("geometry"))
            .collect::<PyResult<Vec<_>>>()?;
        trees.set_item(layer, shapely.call_method1("STRtree", (geometries,))?)?;
    }
    index.setattr("via_layers", mapping.call1((vias.copy()?,))?)?;
    index.setattr("_vias_by_metal", reverse)?;
    index.setattr("_base", py.None())?;
    index.setattr("_removed", pyo3::types::PyFrozenSet::empty(py)?)?;
    index.setattr("_local", local)?;
    index.setattr("_layers", layers)?;
    index.setattr("_trees", trees)
}
#[pyfunction]
fn trace_index_lookup<'py>(
    index: &Bound<'py, PyAny>,
    key: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut current = index.clone();
    loop {
        let value = current.getattr("_local")?.call_method1("get", (key,))?;
        if !value.is_none() {
            return Ok(value);
        }
        let base = current.getattr("_base")?;
        if base.is_none() || current.getattr("_removed")?.contains(key)? {
            return Ok(index.py().None().into_bound(index.py()));
        }
        current = base;
    }
}
#[pyfunction]
fn trace_index_objects<'py>(index: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = index.py();
    let base = index.getattr("_base")?;
    let values = if base.is_none() {
        index.getattr("_local")?
    } else {
        let dict = py
            .import("builtins")?
            .getattr("dict")?
            .call1((trace_index_objects(&base)?,))?;
        for key in index.getattr("_removed")?.try_iter()? {
            dict.del_item(key?)?;
        }
        dict.call_method1("update", (index.getattr("_local")?,))?;
        dict
    };
    py.import("types")?
        .getattr("MappingProxyType")?
        .call1((values,))
}
struct IndexFrame {
    index: Py<PyAny>,
    removed: HashSet<Key>,
}
#[pyclass]
struct TraceCandidateIterator {
    index: Py<PyAny>,
    layers: std::collections::VecDeque<String>,
    bounds: Py<PyAny>,
    frames: Vec<IndexFrame>,
    cursor: Option<Py<pyo3::types::PyIterator>>,
    objects: Option<Py<PyAny>>,
    removed: HashSet<Key>,
    layer: String,
}
#[pymethods]
impl TraceCandidateIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        loop {
            if let Some(cursor) = &self.cursor {
                if let Some(i) = cursor.bind(py).clone().next() {
                    let object = self.objects.as_ref().unwrap().bind(py).get_item(i?)?;
                    if !self
                        .removed
                        .contains(&object.getattr("key")?.extract::<Key>()?)
                    {
                        return Ok(Some(object.unbind()));
                    }
                    continue;
                }
                self.cursor = None;
                self.objects = None;
            }
            if let Some(frame) = self.frames.pop() {
                let index = frame.index.bind(py);
                let trees = index.getattr("_trees")?;
                let tree = trees.call_method1("get", (&self.layer,))?;
                if tree.is_none() {
                    continue;
                }
                self.objects = Some(index.getattr("_layers")?.get_item(&self.layer)?.unbind());
                self.removed = frame.removed;
                self.cursor = Some(
                    tree.call_method1("query", (self.bounds.bind(py),))?
                        .try_iter()?
                        .unbind(),
                );
                continue;
            }
            let Some(layer) = self.layers.pop_front() else {
                return Ok(None);
            };
            self.layer = layer;
            let mut current = self.index.bind(py).clone();
            let mut removed = HashSet::new();
            while !current.is_none() {
                self.frames.push(IndexFrame {
                    index: current.clone().unbind(),
                    removed: removed.clone(),
                });
                removed.extend(current.getattr("_removed")?.extract::<HashSet<Key>>()?);
                current = current.getattr("_base")?;
            }
        }
    }
}
fn candidates(
    index: &Bound<'_, PyAny>,
    layers: Vec<String>,
    bounds: &Bound<'_, PyAny>,
) -> TraceCandidateIterator {
    TraceCandidateIterator {
        index: index.clone().unbind(),
        layers: layers.into(),
        bounds: bounds.clone().unbind(),
        frames: vec![],
        cursor: None,
        objects: None,
        removed: HashSet::new(),
        layer: String::new(),
    }
}
#[pyfunction]
fn trace_index_candidates(
    index: &Bound<'_, PyAny>,
    layer: String,
    bounds: &Bound<'_, PyAny>,
) -> TraceCandidateIterator {
    candidates(index, vec![layer], bounds)
}
#[pyfunction]
fn trace_index_adjacent(
    index: &Bound<'_, PyAny>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<TraceCandidateIterator> {
    let layer: String = obj.getattr("key")?.get_item(0)?.extract()?;
    let vias = index.getattr("via_layers")?;
    let layers = if vias.contains(&layer)? {
        vias.get_item(&layer)?.extract()?
    } else if obj.getattr("is_via")?.is_truthy()? {
        vec![]
    } else {
        let mut layers = vec![layer.clone()];
        let reverse = index.getattr("_vias_by_metal")?;
        let others = reverse.call_method1("get", (&layer, PyList::empty(index.py())))?;
        layers.extend(others.extract::<Vec<String>>()?);
        layers
    };
    Ok(candidates(index, layers, &obj.getattr("geometry")?))
}
#[pyfunction]
fn trace_index_patch<'py>(
    index: &Bound<'py, PyAny>,
    removed: &Bound<'py, PyAny>,
    added: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = index.py();
    let removed =
        pyo3::types::PyFrozenSet::new(py, removed.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
    for key in removed.iter() {
        if trace_index_lookup(index, &key)?.is_none() {
            return Err(pyo3::exceptions::PyKeyError::new_err(key.unbind()));
        }
    }
    let kw = PyDict::new(py);
    kw.set_item("via_layers", index.getattr("via_layers")?)?;
    let overlay = py
        .import("contour.topology_trace")?
        .getattr("TraceIndex")?
        .call((added,), Some(&kw))?;
    for key in overlay.getattr("_local")?.try_iter()? {
        let key = key?;
        if !removed.contains(&key)? && !trace_index_lookup(index, &key)?.is_none() {
            return Err(PyValueError::new_err(format!(
                "Adding {} would overwrite an existing trace object",
                key.repr()?
            )));
        }
    }
    overlay.setattr("_base", index)?;
    overlay.setattr("_removed", removed)?;
    Ok(overlay)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TraceCandidateIterator>()?;
    m.add_function(wrap_pyfunction!(trace_index_init, m)?)?;
    m.add_function(wrap_pyfunction!(trace_index_lookup, m)?)?;
    m.add_function(wrap_pyfunction!(trace_index_objects, m)?)?;
    m.add_function(wrap_pyfunction!(trace_index_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(trace_index_adjacent, m)?)?;
    m.add_function(wrap_pyfunction!(trace_index_patch, m)?)?;
    Ok(())
}
