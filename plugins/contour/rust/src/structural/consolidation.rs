use super::{cast, i32_array};
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyDict, PySlice, PyTuple},
};
use std::collections::{BTreeSet, HashMap, HashSet};
fn find(parent: &[std::cell::Cell<i32>], item: usize) -> PyResult<usize> {
    if item >= parent.len() {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "Parent index outside array",
        ));
    }
    let mut root = item;
    let mut depth = 0;
    while parent[root].get() != root as i32 {
        let next = parent[root].get();
        if next < 0 || next as usize >= parent.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "Parent index outside array",
            ));
        }
        root = next as usize;
        depth += 1;
        if depth > parent.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cyclic parent links",
            ));
        }
    }
    let mut cursor = item;
    while parent[cursor].get() != cursor as i32 {
        let next = parent[cursor].get() as usize;
        parent[cursor].set(root as i32);
        cursor = next;
    }
    Ok(root)
}
#[pyfunction]
pub(super) fn structural_find(
    py: Python<'_>,
    parent: &Bound<'_, PyAny>,
    item: usize,
) -> PyResult<usize> {
    let buffer = PyBuffer::<i32>::get(parent)?;
    let cells = buffer.as_mut_slice(py).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("Expected writable contiguous int32 parents")
    })?;
    find(cells, item)
}
#[pyfunction]
pub(super) fn structural_union(
    py: Python<'_>,
    parent: &Bound<'_, PyAny>,
    left: usize,
    right: usize,
) -> PyResult<()> {
    let buffer = PyBuffer::<i32>::get(parent)?;
    let cells = buffer.as_mut_slice(py).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("Expected writable contiguous int32 parents")
    })?;
    let a = find(cells, left)?;
    let b = find(cells, right)?;
    if a != b {
        cells[b].set(a as i32);
    }
    Ok(())
}
fn compact(values: &[i32]) -> Vec<i32> {
    let ids: BTreeSet<i32> = values.iter().copied().filter(|&v| v > 0).collect();
    let map: HashMap<i32, i32> = ids
        .into_iter()
        .enumerate()
        .map(|(i, v)| (v, (i + 1) as i32))
        .collect();
    values.iter().map(|v| *map.get(v).unwrap_or(&0)).collect()
}
#[pyfunction]
pub(super) fn structural_compact<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let contiguous = np.call_method1("ascontiguousarray", (labels,))?;
    let buffer = PyBuffer::<i32>::get(&contiguous)?;
    let values = buffer.to_vec(py)?;
    let out = i32_array(py, &compact(&values), None)?;
    out.call_method1("reshape", (labels.getattr("shape")?,))
}
#[pyfunction]
pub(super) fn structural_remap<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    parent: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let contiguous = np.call_method1("ascontiguousarray", (labels,))?;
    let lb = PyBuffer::<i32>::get(&contiguous)?;
    let pb = PyBuffer::<i32>::get(parent)?;
    let p = pb.as_mut_slice(py).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("Expected writable contiguous parents")
    })?;
    let mut roots = vec![0i32; p.len()];
    for (i, root) in roots.iter_mut().enumerate().skip(1) {
        *root = find(p, i)? as i32;
    }
    let mut values = lb.to_vec(py)?;
    for v in &mut values {
        if *v > 0 {
            *v = *roots.get(*v as usize).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err("Label outside parents array")
            })?;
        } else {
            *v = 0;
        }
    }
    i32_array(py, &compact(&values), None)?.call_method1("reshape", (labels.getattr("shape")?,))
}
#[pyfunction]
pub(super) fn structural_farthest<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = points.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    if n <= 2 {
        return Ok(points.clone());
    }
    let np = py.import("numpy")?;
    let coords = np.call_method1("ascontiguousarray", (cast(&np, points, "float32")?,))?;
    let b = PyBuffer::<f32>::get(&coords)?;
    let values = b.to_vec(py)?;
    let dims = points.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let mut best = f32::NEG_INFINITY;
    let (mut a, mut c) = (0, 0);
    for i in 0..n {
        for j in 0..n {
            let mut distance = 0f32;
            for k in 0..dims {
                let d = values[i * dims + k] - values[j * dims + k];
                distance += d * d;
            }
            if distance > best {
                best = distance;
                a = i;
                c = j;
            }
        }
    }
    points.get_item(((a, c), PySlice::new(py, 0, isize::MAX, 1)))
}
type Key = (i64, i64);
fn keys(link: &Bound<'_, PyAny>) -> PyResult<(Key, Key)> {
    Ok((
        (
            link.getattr("fragment_a")?.extract()?,
            link.getattr("endpoint_a")?.extract()?,
        ),
        (
            link.getattr("fragment_b")?.extract()?,
            link.getattr("endpoint_b")?.extract()?,
        ),
    ))
}
fn pair(a: Key, b: Key) -> (Key, Key) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}
#[pyfunction]
pub(super) fn structural_mutual<'py>(
    py: Python<'py>,
    scored: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
    let links: Vec<Bound<'py, PyAny>> = scored.try_iter()?.collect::<PyResult<_>>()?;
    let reasons = PyDict::new(py);
    let increment = |s: &str| -> PyResult<()> {
        let n = reasons
            .get_item(s)?
            .map(|v| v.extract::<usize>())
            .unwrap_or(Ok(0))?;
        reasons.set_item(s, n + 1)
    };
    let mut rejected = Vec::new();
    let mut endpoint_order = Vec::new();
    let mut eligible: HashMap<Key, Vec<usize>> = HashMap::new();
    let mut scores = Vec::new();
    let mut endpoints = Vec::new();
    for (i, l) in links.iter().enumerate() {
        let score = l.getattr("score")?.extract::<f64>()?;
        scores.push(score);
        let (a, b) = keys(l)?;
        endpoints.push((a, b));
        let reason = l.getattr("reason")?.extract::<String>()?;
        if !reason.is_empty() {
            increment(&reason)?;
            if score >= 0.35 || reason == "boundary_veto" {
                rejected.push(l.clone());
            }
            continue;
        }
        for key in [a, b] {
            if !eligible.contains_key(&key) {
                endpoint_order.push(key);
            }
            eligible.entry(key).or_default().push(i);
        }
    }
    let mut best = HashMap::new();
    let mut ambiguous = HashSet::new();
    for key in &endpoint_order {
        let ranked = eligible.get_mut(key).unwrap();
        ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        if ranked.len() >= 2
            && scores[ranked[1]] >= 0.90 * scores[ranked[0]].max(1e-6)
            && scores[ranked[1]] >= 0.55
        {
            ambiguous.insert(*key);
            increment("ambiguous_competing_candidate")?;
            let kw = PyDict::new(py);
            kw.set_item("reason", "ambiguous_competing_candidate")?;
            for &i in &ranked[..2] {
                rejected.push(py.import("dataclasses")?.call_method(
                    "replace",
                    (&links[i],),
                    Some(&kw),
                )?);
            }
            continue;
        }
        best.insert(*key, ranked[0]);
    }
    let mut accepted = Vec::new();
    let mut used = HashSet::new();
    let mut seen = HashSet::new();
    for key in endpoint_order {
        let Some(&index) = best.get(&key) else {
            continue;
        };
        let (a, b) = endpoints[index];
        let other = if key == a { b } else { a };
        if ambiguous.contains(&key) || ambiguous.contains(&other) {
            continue;
        }
        let Some(&partner) = best.get(&other) else {
            continue;
        };
        if pair(endpoints[partner].0, endpoints[partner].1) != pair(a, b)
            || used.contains(&key)
            || used.contains(&other)
        {
            continue;
        }
        let fragments = (a.0.min(b.0), a.0.max(b.0));
        if !seen.insert(fragments) {
            continue;
        }
        accepted.push(links[index].clone());
        used.insert(key);
        used.insert(other);
    }
    Ok((
        PyTuple::new(py, accepted)?,
        PyTuple::new(py, rejected)?,
        reasons,
    ))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_find, m)?)?;
    m.add_function(wrap_pyfunction!(structural_union, m)?)?;
    m.add_function(wrap_pyfunction!(structural_compact, m)?)?;
    m.add_function(wrap_pyfunction!(structural_remap, m)?)?;
    m.add_function(wrap_pyfunction!(structural_farthest, m)?)?;
    m.add_function(wrap_pyfunction!(structural_mutual, m)?)?;
    Ok(())
}
