use super::{array, data, Dsu};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
fn getf(p: &Bound<'_, PyAny>, key: &str, default: f64) -> PyResult<f64> {
    p.py()
        .import("builtins")?
        .getattr("float")?
        .call1((p.call_method1("get", (key, default))?,))?
        .extract()
}
fn bool_array<'py>(
    py: Python<'py>,
    values: &[u8],
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    array(py, values, shape, "uint8")?.call_method1("astype", ("bool",))
}
#[pyfunction]
pub fn separator_project<'py>(
    py: Python<'py>,
    labels: Bound<'py, PyAny>,
    separator: Bound<'py, PyAny>,
    probability: Bound<'py, PyAny>,
    features: Bound<'py, PyAny>,
    confidence: Bound<'py, PyAny>,
    parameters: Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, usize)> {
    let (h, w): (usize, usize) = labels.getattr("shape")?.extract()?;
    let zeros = || bool_array(py, &vec![0u8; h * w], vec![h, w]);
    if !parameters
        .call_method1("get", ("separator_projection_enabled", true))?
        .is_truthy()?
    {
        return Ok((labels, zeros()?, 0));
    }
    let values = data::<i32>(py, &labels, "int32")?;
    let maximum = *values.iter().max().ok_or_else(|| {
        PyValueError::new_err(
            "zero-size array to reduction operation maximum which has no identity",
        )
    })?;
    let radius = py
        .import("builtins")?
        .getattr("int")?
        .call1((parameters.call_method1("get", ("separator_projection_radius", 1))?,))?
        .extract::<i64>()?
        .max(0);
    if maximum <= 0 || radius == 0 {
        return Ok((labels, zeros()?, 0));
    }
    if values.iter().any(|v| *v < 0) {
        return Err(PyValueError::new_err(
            "Separator ownership requires nonnegative region labels",
        ));
    }
    let count = maximum as usize + 1;
    let conf = data::<f32>(py, &confidence, "float32")?;
    let threshold = getf(&parameters, "minimum_metal_confidence", 0.52)? as f32;
    let mut metal = vec![false; count];
    for i in 1..count.min(conf.len()) {
        metal[i] = conf[i] >= threshold;
    }
    let sep = data::<u8>(py, &separator, "uint8")?;
    let core = data::<f32>(py, &features.getattr("core_evidence")?, "float32")?;
    let substrate = data::<f32>(py, &features.getattr("substrate_evidence")?, "float32")?;
    let probability = data::<f32>(py, &probability, "float32")?;
    if [sep.len(), core.len(), substrate.len(), probability.len()]
        .iter()
        .any(|n| *n != values.len())
    {
        return Err(PyValueError::new_err("Separator feature dimensions differ"));
    }
    let minimum = getf(&parameters, "separator_projection_min_core_evidence", 0.25)? as f32;
    let margin = getf(&parameters, "separator_projection_core_margin", 0.25)? as f32;
    let fillable: Vec<bool> = (0..values.len())
        .map(|i| sep[i] != 0 && core[i] >= minimum && core[i] >= substrate[i] + margin)
        .collect();
    if !fillable.iter().any(|v| *v) || !metal.iter().any(|v| *v) {
        return Ok((labels, zeros()?, 0));
    }
    let weak = getf(&parameters, "metal_merge_max_separator_confidence", 0.7)? as f32;
    let offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];
    let mut owners = values;
    let mut dsu = Dsu::new(count);
    let mut merges = 0;
    for _ in 0..radius {
        let mut targets = vec![];
        for i in 0..owners.len() {
            if !fillable[i] || owners[i] != 0 {
                continue;
            }
            let (y, x) = (i / w, i % w);
            let mut best = 0;
            for (dy, dx) in offsets {
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    let candidate = owners[yy as usize * w + xx as usize];
                    if candidate > 0 && metal[candidate as usize] && (best == 0 || candidate < best)
                    {
                        best = candidate;
                    }
                }
            }
            if best > 0 {
                targets.push((i, best));
            }
        }
        if targets.is_empty() {
            break;
        }
        for (dy, dx) in offsets {
            let mut pairs = std::collections::BTreeSet::new();
            for (i, best) in &targets {
                if probability[*i].is_nan() || weak.is_nan() || probability[*i] > weak {
                    continue;
                }
                let (y, x) = (i / w, i % w);
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    let candidate = owners[yy as usize * w + xx as usize];
                    if candidate > 0 && metal[candidate as usize] && candidate != *best {
                        pairs.insert((candidate.min(*best), candidate.max(*best)));
                    }
                }
            }
            for (a, b) in pairs {
                let (a, b) = (dsu.find(a as usize), dsu.find(b as usize));
                if a != b {
                    dsu.parent[a.max(b)] = a.min(b);
                    merges += 1;
                }
            }
        }
        for (i, value) in targets {
            owners[i] = value;
        }
    }
    for value in &mut owners {
        if *value > 0 {
            *value = dsu.find(*value as usize) as i32;
        }
    }
    let mut unique = owners
        .iter()
        .copied()
        .filter(|v| *v > 0)
        .collect::<Vec<_>>();
    unique.sort_unstable();
    unique.dedup();
    let mut remap = vec![0i32; count];
    for (i, label) in unique.iter().enumerate() {
        remap[*label as usize] = i as i32 + 1;
    }
    for v in &mut owners {
        if *v > 0 {
            *v = remap[*v as usize];
        }
    }
    let projected: Vec<u8> = owners
        .iter()
        .enumerate()
        .map(|(i, v)| u8::from(sep[i] != 0 && *v > 0))
        .collect();
    Ok((
        array(py, &owners, vec![h, w], "int32")?,
        bool_array(py, &projected, vec![h, w])?,
        merges,
    ))
}
