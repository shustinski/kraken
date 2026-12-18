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
