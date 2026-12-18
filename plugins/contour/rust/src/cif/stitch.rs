use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
fn error(
    py: Python<'_>,
    code: &str,
    detail: &str,
    polygon: Option<usize>,
    command: usize,
) -> PyResult<PyErr> {
    let kw = PyDict::new(py);
    kw.set_item("polygon_id", polygon)?;
    kw.set_item("command_index", command)?;
    Ok(PyErr::from_value(
        py.import("contour.infrastructure.stitch_cif")?
            .getattr("CifStitchError")?
            .call((code, detail), Some(&kw))?,
    ))
}
#[pyfunction]
pub fn cif_parse_stitch<'py>(
    py: Python<'py>,
    text: &str,
    image_size: (i64, i64),
    max_vertices: usize,
) -> PyResult<(Bound<'py, PyList>, Vec<usize>)> {
    let re = py.import("re")?;
    let matches = re
        .getattr("finditer")?
        .call1((r"\([^()]*\)\s*;?|[^();]+;|\bE\s*$", text))?;
    let chars: Vec<char> = text.chars().collect();
    let primitives = PyList::empty(py);
    let classes = py.import("contour.infrastructure.cif_primitives")?;
    let integer = py.import("builtins")?.getattr("int")?;
    let mut layers = vec![];
    let mut sizes = vec![];
    let (mut position, mut vertices) = (0usize, 0usize);
    let (mut definition, mut finished, mut ended) = (false, false, false);
    let mut body = vec![];
    for (idx, item) in matches.try_iter()?.enumerate() {
        let command_index = idx + 1;
        let m = item?;
        let start: usize = m.call_method0("start")?.extract()?;
        if chars[position..start].iter().any(|c| !c.is_whitespace()) {
            return Err(PyValueError::new_err("Unsupported or malformed CIF syntax"));
        }
        position = m.call_method0("end")?.extract()?;
        let raw: String = m.call_method0("group")?.extract()?;
        let command = raw.trim().trim_end_matches(';').trim();
        if ended {
            return Err(PyValueError::new_err("CIF contains commands after E"));
        }
        if command.starts_with('(') {
            let end = command.rfind(')').unwrap_or(0);
            let content = command[1..end].trim();
            let tokens: Vec<&str> = content.split_whitespace().collect();
            if tokens.first() == Some(&"S") {
                if tokens.len() != 3 {
                    return Err(PyValueError::new_err("Malformed CIF image dimensions"));
                }
                let a = integer.call1((tokens[1],))?;
                let b = integer.call1((tokens[2],))?;
                sizes.push((a, b));
            }
            primitives.append(
                classes
                    .getattr("CifComment")?
                    .call1((format!("( {} )", content),))?,
            )?;
            continue;
        }
        let tokens: Vec<&str> = command.split_whitespace().collect();
        if tokens == ["L"] {
            return Err(error(
                py,
                "empty_layer",
                "CIF layer name is empty",
                None,
                command_index,
            )?);
        }
        if tokens == ["DS", "1", "1", "1"] && !definition && !finished {
            definition = true;
        } else if tokens == ["DF"] && definition && !finished {
            finished = true;
        } else if tokens == ["E"] && finished {
            ended = true;
        } else if tokens.first() == Some(&"L") && tokens.len() == 2 && definition && !finished {
            layers.push(tokens[1].to_string());
        } else if matches!(tokens.first(), Some(&"P") | Some(&"B"))
            && definition
            && !finished
            && !layers.is_empty()
        {
            if tokens[0] == "P" && vertices + (tokens.len() - 1) / 2 > max_vertices {
                return Err(PyValueError::new_err("CIF exceeds its vertex budget"));
            }
            let values: Vec<_> = tokens[1..]
                .iter()
                .map(|v| integer.call1((*v,)))
                .collect::<PyResult<_>>()?;
            if tokens[0] == "P" {
                if values.len() < 6 || values.len() % 2 != 0 {
                    return Err(error(
                        py,
                        "malformed_polygon",
                        "Expected at least three coordinate pairs",
                        None,
                        command_index,
                    )?);
                }
                vertices += values.len() / 2;
                let mut points = vec![];
                for pair in values.chunks_exact(2) {
                    points.push(PyTuple::new(py, pair)?);
                }
                let points = PyTuple::new(py, points)?;
                if py
                    .import("builtins")?
                    .getattr("set")?
                    .call1((&points,))?
                    .len()?
                    < 3
                {
                    return Err(error(
                        py,
                        "degenerate_polygon",
                        "At least three distinct vertices are required",
                        Some(body.len() + 1),
                        command_index,
                    )?);
                }
                primitives.append(classes.getattr("CifPolygon")?.call1((points,))?)?;
            } else if matches!(values.len(), 4 | 6)
                && values[0].gt(0)?
                && values[1].gt(0)?
                && (values.len() == 4 || values[4].is_truthy()? || values[5].is_truthy()?)
            {
                let mut values = values;
                if values.len() == 4 {
                    values.push(1i64.into_pyobject(py)?.into_any());
                    values.push(0i64.into_pyobject(py)?.into_any());
                }
                primitives.append(
                    classes
                        .getattr("CifBox")?
                        .call(PyTuple::new(py, values)?, None)?,
                )?;
                vertices += 4;
            } else {
                return Err(PyValueError::new_err("Malformed CIF box"));
            }
            if vertices > max_vertices {
                return Err(PyValueError::new_err("CIF exceeds its vertex budget"));
            }
            body.push(command_index);
        } else {
            return Err(PyValueError::new_err(
                "Unsupported CIF exchange command; no partial vector result was produced",
            ));
        }
    }
    let sizes_match =
        sizes.len() == 1 && sizes[0].0.eq(image_size.0)? && sizes[0].1.eq(image_size.1)?;
    if chars[position..].iter().any(|c| !c.is_whitespace())
        || !ended
        || layers.len() != 1
        || !sizes_match
    {
        return Err(PyValueError::new_err(
            "CIF requires one layer, exact calibrated dimensions and a complete definition",
        ));
    }
    Ok((primitives, body))
}

/// Only repair the explicit doubled bridge used to author CIF holes.
/// Arbitrary crossings must remain errors in physically registered data.
#[pyfunction]
pub fn stitch_geometries<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyAny>,
    commands: Vec<usize>,
    split: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let shapely = py.import("shapely")?;
    let polygon = shapely.getattr("Polygon")?;
    let shape_error = py.import("shapely.errors")?.getattr("ShapelyError")?;
    let output = PyList::empty(py);
    if polygons.len()? != commands.len() {
        return Err(PyValueError::new_err("CIF polygon/command count mismatch"));
    }
    for item in polygons.try_iter()? {
        let item = item?;
        let id = item.getattr("id")?.extract::<usize>()?;
        let command = id
            .checked_sub(1)
            .and_then(|i| commands.get(i))
            .copied()
            .ok_or_else(|| PyValueError::new_err("Invalid CIF polygon id"))?;
        let convert = |err: PyErr| -> PyErr {
            if !err.is_instance_of::<PyValueError>(py)
                && !err.value(py).is_instance(&shape_error).unwrap_or(false)
            {
                return err;
            }
            let detail = err.value(py).to_string();
            let wrapped =
                error(py, "degenerate_polygon", &detail, Some(id), command).unwrap_or_else(|e| e);
            wrapped.set_cause(py, Some(err));
            wrapped
        };
        let raw = item.getattr("points")?;
        let mut shape = polygon.call1((&raw,)).map_err(&convert)?;
        if !shape.getattr("is_valid")?.is_truthy()? {
            let mut points = raw.extract::<Vec<(f64, f64)>>()?;
            if points.first() == points.last() {
                points.pop();
            }
            // A bridge may cross the closing edge. Rotate to a unique vertex.
            let mut counts = std::collections::HashMap::new();
            let key = |p: &(f64, f64)| ((p.0 + 0.).to_bits(), (p.1 + 0.).to_bits());
            for p in &points {
                *counts.entry(key(p)).or_insert(0usize) += 1;
            }
            if let Some(start) = points.iter().position(|p| counts[&key(p)] == 1) {
                points.rotate_left(start);
            }
            let rings = split.call1((points,))?;
            shape = polygon
                .call1((rings.get_item(0)?, rings.get_item(1)?))
                .map_err(convert)?;
        }
        if !shape.getattr("is_valid")?.is_truthy()?
            || shape.getattr("is_empty")?.is_truthy()?
            || shape.getattr("area")?.extract::<f64>()? <= 0.
        {
            let reason = shapely
                .call_method1("is_valid_reason", (&shape,))?
                .extract::<String>()?;
            return Err(error(
                py,
                "ambiguous_topology",
                &format!("CIF polygon topology is invalid or ambiguous: {reason}"),
                Some(id),
                command,
            )?);
        }
        output.append((item.getattr("category")?, shape))?;
    }
    Ok(output)
}
