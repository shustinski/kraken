//! Saved-state equality ignores polygon order and object IDs but retains hole
//! parents, multiplicity, category and the original millionth-pixel precision.
use pyo3::{
    prelude::*,
    types::{PyDict, PyInt, PyList, PyTuple},
};
type Value<'py> = Bound<'py, PyAny>;
const SCALE: i64 = 1_000_000;

fn scaled<'py>(value: Value<'py>, integer_pair: bool) -> PyResult<Value<'py>> {
    let py = value.py();
    if integer_pair {
        if let Ok(i) = value.extract::<i64>() {
            return Ok((i as i128 * SCALE as i128).into_pyobject(py)?.into_any());
        }
        return value.call_method1("__mul__", (SCALE,));
    }
    let v = value.extract::<f64>()? * SCALE as f64;
    py.get_type::<PyInt>().call1((v.round_ties_even(),))
}
fn signature<'py>(p: Value<'py>) -> PyResult<Value<'py>> {
    let py = p.py();
    let coords = p.getattr("points")?;
    let mut points = Vec::with_capacity(coords.len()?);
    for pair in coords.try_iter()? {
        let pair = pair?;
        let (x, y) = (pair.get_item(0)?, pair.get_item(1)?);
        let both = x.is_instance_of::<PyInt>() && y.is_instance_of::<PyInt>();
        points.push((scaled(x, both)?, scaled(y, both)?));
    }
    let parent = p.getattr("parent_id")?;
    let parent_key = if parent.is_none() {
        (0, 0i64.into_pyobject(py)?.into_any())
    } else {
        (1, py.get_type::<PyInt>().call1((parent,))?)
    };
    Ok((
        p.getattr("is_hole")?.is_truthy()?,
        parent_key,
        p.getattr("category")?.str()?,
        p.getattr("shape_hint")?.str()?,
        PyTuple::new(py, points)?,
    )
        .into_pyobject(py)?
        .into_any())
}
fn matches(a: &Value<'_>, b: &Value<'_>) -> PyResult<bool> {
    Ok(
        a.getattr("is_hole")?.is_truthy()? == b.getattr("is_hole")?.is_truthy()?
            && a.getattr("parent_id")?.eq(b.getattr("parent_id")?)?
            && a.getattr("category")?
                .str()?
                .as_any()
                .eq(b.getattr("category")?.str()?)?
            && a.getattr("shape_hint")?
                .str()?
                .as_any()
                .eq(b.getattr("shape_hint")?.str()?)?
            && a.getattr("points")?.eq(b.getattr("points")?)?,
    )
}
#[pyfunction]
fn workspace_equal<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyList>,
    second: &Bound<'py, PyList>,
) -> PyResult<bool> {
    if first.len() != second.len() {
        return Ok(false);
    }
    for (a, b) in first.iter().zip(second.iter()) {
        if !matches(&a, &b)? {
            // Only allocate normalized keys on a mismatch. Count instead of
            // sorting two entire lists of temporary signatures.
            let counts = PyDict::new(py);
            for obj in first.iter() {
                let key = signature(obj)?;
                let count = counts
                    .get_item(&key)?
                    .map(|v| v.extract::<usize>())
                    .transpose()?
                    .unwrap_or_default();
                counts.set_item(key, count + 1)?;
            }
            for obj in second.iter() {
                let key = signature(obj)?;
                let Some(count) = counts.get_item(&key)? else {
                    return Ok(false);
                };
                let n = count.extract::<usize>()?;
                if n == 1 {
                    counts.del_item(key)?;
                } else {
                    counts.set_item(key, n - 1)?;
                }
            }
            return Ok(true);
        }
    }
    Ok(true)
}

fn optional<'py>(p: &Value<'py>, name: &str) -> PyResult<Value<'py>> {
    match p.getattr(name) {
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(p.py()) => {
            Ok(p.py().None().into_bound(p.py()))
        }
        other => other,
    }
}
#[pyfunction]
fn editor_same_holes<'py>(
    py: Python<'py>,
    editor: &Bound<'py, PyList>,
    polygons: &Bound<'py, PyList>,
) -> PyResult<bool> {
    if polygons.len() != editor.len() {
        return Ok(false);
    }
    let by_id = PyDict::new(py);
    for p in editor.iter() {
        by_id.set_item(optional(&p, "id")?, p)?;
    }
    if by_id.len() != polygons.len() {
        return Ok(false);
    }
    for p in polygons.iter() {
        let Some(old) = by_id.get_item(optional(&p, "id")?)? else {
            return Ok(false);
        };
        if optional(&old, "is_hole")?.is_truthy()? != optional(&p, "is_hole")?.is_truthy()?
            || optional(&old, "parent_id")?.ne(optional(&p, "parent_id")?)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}
#[pyfunction]
fn editor_geometry_key<'py>(
    py: Python<'py>,
    polygons: &Value<'py>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut keys = Vec::with_capacity(polygons.len()?);
    for p in polygons.try_iter()? {
        let p = p?;
        let points = optional(&p, "points")?;
        let count = if points.is_none() { 0 } else { points.len()? };
        let (first, last) = if count == 0 {
            (py.None().into_bound(py), py.None().into_bound(py))
        } else {
            (points.get_item(0)?, points.get_item(count - 1)?)
        };
        keys.push((
            optional(&p, "id")?,
            count,
            optional(&p, "bbox")?,
            first,
            last,
            optional(&p, "category")?,
            optional(&p, "shape_hint")?,
            optional(&p, "is_hole")?.is_truthy()?,
            optional(&p, "parent_id")?,
        ));
    }
    PyTuple::new(py, keys)
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(workspace_equal, m)?)?;
    m.add_function(wrap_pyfunction!(editor_geometry_key, m)?)?;
    m.add_function(wrap_pyfunction!(editor_same_holes, m)?)
}
