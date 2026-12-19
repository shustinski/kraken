type StitchedWindow<'py> = ((i64, i64), (i64, i64), Bound<'py, PyAny>);
type StitchedDelta<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PySet>,
    Bound<'py, PyDict>,
);
use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PySet, PySlice, PyTuple},
};
fn via(record: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(record.getattr("category")?.eq("via")? || record.getattr("shape_hint")?.eq("box")?)
}
#[pyfunction]
fn stitched_project<'py>(
    py: Python<'py>,
    shape: &Bound<'py, PyAny>,
    matrix: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let coefficients = PyTuple::new(
        py,
        [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]
            .into_iter()
            .map(|index| matrix.get_item(index))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    py.import("shapely.affinity")?
        .call_method1("affine_transform", (shape, coefficients))
}
#[pyfunction]
fn stitched_families<'py>(
    py: Python<'py>,
    records: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let records: Vec<Bound<'py, PyAny>> = records.try_iter()?.collect::<PyResult<_>>()?;
    let roots = PySet::empty(py)?;
    for r in &records {
        if !r.getattr("is_hole")?.is_truthy()? {
            roots.add(r.getattr("id")?)?;
        }
    }
    let holes = PyDict::new(py);
    for r in &records {
        if r.getattr("is_hole")?.is_truthy()? {
            let parent = r.getattr("parent_id")?;
            if !roots.contains(&parent)? {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Вырез без родительского полигона: {}",
                    r.getattr("id")?.str()?.to_str()?
                )));
            }
            if let Some(list) = holes.get_item(&parent)? {
                list.call_method1("append", (r.getattr("points")?,))?;
            } else {
                holes.set_item(parent, PyList::new(py, [r.getattr("points")?])?)?;
            }
        }
    }
    let result = PyDict::new(py);
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    for r in records {
        if r.getattr("is_hole")?.is_truthy()? || via(&r)? {
            continue;
        }
        let id = r.getattr("id")?;
        let inner = holes
            .get_item(&id)?
            .unwrap_or_else(|| PyList::empty(py).into_any());
        let geometry = polygon.call1((r.getattr("points")?, inner))?;
        if !geometry.getattr("is_valid")?.is_truthy()?
            || geometry.getattr("is_empty")?.is_truthy()?
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Некорректный контур металла: {}",
                id.str()?.to_str()?
            )));
        }
        result.set_item(id, geometry)?;
    }
    Ok(result)
}
#[pyfunction]
fn stitched_via_record<'py>(
    py: Python<'py>,
    key: i64,
    shape: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let list = py
        .import("builtins")?
        .getattr("list")?
        .call1((shape.getattr("exterior")?.getattr("coords")?,))?;
    let points = list.get_item(PySlice::new(py, 0, -1, 1))?;
    let metrics = py
        .import("contour._native.backend")?
        .call_method1("polygon_metrics", (&points,))?;
    let kw = PyDict::new(py);
    kw.set_item("id", key)?;
    kw.set_item("points", points)?;
    kw.set_item("shape_hint", "box")?;
    kw.set_item("category", "via")?;
    kw.set_item("area", metrics.get_item(0)?)?;
    kw.set_item("perimeter", metrics.get_item(1)?)?;
    kw.set_item("bbox", metrics.get_item(2)?)?;
    kw.set_item("_points_normalized", true)?;
    py.import("contour.domain")?
        .getattr("PolygonData")?
        .call((), Some(&kw))
}
#[pyfunction]
fn stitched_exact_box<'py>(
    py: Python<'py>,
    shape: &Bound<'py, PyAny>,
    catalog_xy: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let round = py.import("builtins")?.getattr("round")?;
    let mut bounds = Vec::new();
    for v in shape.getattr("bounds")?.try_iter()? {
        bounds.push(round.call1((v?,))?);
    }
    let rectangle = py
        .import("shapely")?
        .getattr("box")?
        .call1(PyTuple::new(py, bounds)?)?;
    let area = rectangle.getattr("area")?.extract::<f64>()?;
    if area == 0.
        || shape
            .call_method1("hausdorff_distance", (&rectangle,))?
            .extract::<f64>()?
            > 1e-6
        || (shape.getattr("area")?.extract::<f64>()? - area).abs() > 1e-6
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!("Кадр {}: CIF B требует целочисленный прямоугольник по осям кадра; часть площадки после поворота или обрезки не представима без искажения.",catalog_xy.str()?.to_str()?)));
    }
    Ok(rectangle)
}
#[pyfunction]
fn stitched_apply<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    added: &Bound<'py, PyAny>,
    removed: &Bound<'py, PyAny>,
    removed_vias: &Bound<'py, PyAny>,
    via_pieces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let inverse = py
        .import("numpy")?
        .getattr("linalg")?
        .call_method1("inv", (source.getattr("matrix")?,))?;
    let footprint = source.getattr("footprint")?;
    let addition = stitched_project(
        py,
        &added.call_method1("intersection", (&footprint,))?,
        &inverse,
    )?;
    let removal = stitched_project(
        py,
        &removed.call_method1("intersection", (&footprint,))?,
        &inverse,
    )?;
    let families = source.getattr("families")?.cast_into::<PyDict>()?;
    let changed = PySet::empty(py)?;
    for (key, shape) in families.iter() {
        if addition
            .call_method1("intersects", (&shape,))?
            .is_truthy()?
            || removal
                .call_method1("intersection", (&shape,))?
                .getattr("area")?
                .extract::<f64>()?
                > 0.
        {
            changed.add(key)?;
        }
    }
    let obsolete = PySet::empty(py)?;
    let ids = source.getattr("via_ids")?.cast_into::<PyDict>()?;
    for (key, id) in ids.iter() {
        if removed_vias.contains(id)? {
            obsolete.add(key)?;
        }
    }
    obsolete.call_method1("update", (&changed,))?;
    let records = source.getattr("records")?;
    let result = PyList::empty(py);
    let mut maxid = None;
    for r in records.try_iter()? {
        let r = r?;
        let id = r.getattr("id")?;
        let integer = id.extract::<i64>()?;
        maxid = Some(maxid.map_or(integer, |m: i64| m.max(integer)));
        if !obsolete.contains(&id)? && !changed.contains(r.getattr("parent_id")?)? {
            result.append(r)?;
        }
    }
    let shapes = PyList::new(py, [addition])?;
    for key in changed.iter() {
        let shape = families
            .get_item(key)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Changed polygon missing"))?;
        shapes.append(shape.call_method1("difference", (&removal,))?)?;
    }
    let new = py.import("shapely")?.call_method1("union_all", (shapes,))?;
    let replacements = py
        .import("contour.graphics.brush_vector")?
        .call_method1("shapely_to_polygon_data_list", (new,))?;
    let mut offset = maxid.unwrap_or(0);
    for item in replacements.try_iter()? {
        let item = item?;
        item.setattr("id", item.getattr("id")?.extract::<i64>()? + offset)?;
        let parent = item.getattr("parent_id")?;
        if !parent.is_none() {
            item.setattr("parent_id", parent.extract::<i64>()? + offset)?;
        }
        result.append(item)?;
    }
    offset += replacements.len()? as i64;
    for (i, shape) in via_pieces.try_iter()?.enumerate() {
        result.append(stitched_via_record(py, offset + i as i64 + 1, &shape?)?)?;
    }
    Ok(result)
}
#[pyfunction]
fn stitched_accumulate(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    matrix: &Bound<'_, PyAny>,
    origin: (i64, i64),
    size: (i64, i64),
    sums: &Bound<'_, PyAny>,
    counts: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let all = PySlice::new(py, 0, isize::MAX, 1);
    let matrix = matrix
        .get_item((PySlice::new(py, 0, 2, 1), &all))?
        .call_method0("copy")?;
    let translation = matrix.get_item((&all, 2))?;
    matrix.set_item(
        (&all, 2),
        np.call_method1("subtract", (translation, origin))?,
    )?;
    let kw = PyDict::new(py);
    kw.set_item("borderMode", cv.getattr("BORDER_REPLICATE")?)?;
    let warped = cv.call_method("warpAffine", (data, &matrix, size), Some(&kw))?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    let mask = np.call_method(
        "ones",
        (data.getattr("shape")?.get_item(PySlice::new(py, 0, 2, 1))?,),
        Some(&kw),
    )?;
    let kw = PyDict::new(py);
    kw.set_item("flags", cv.getattr("INTER_NEAREST")?)?;
    let mask = np.call_method1(
        "not_equal",
        (
            cv.call_method("warpAffine", (mask, &matrix, size), Some(&kw))?,
            0,
        ),
    )?;
    sums.set_item(
        &mask,
        np.call_method1("add", (sums.get_item(&mask)?, warped.get_item(&mask)?))?,
    )?;
    counts.set_item(&mask, np.call_method1("add", (counts.get_item(&mask)?, 1))?)?;
    Ok(())
}
#[pyfunction]
fn stitched_raster_result<'py>(
    py: Python<'py>,
    sums: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let expanded = np.call_method1("expand_dims", (counts, -1))?;
    np.call_method1(
        "rint",
        (np.call_method1("divide", (sums, np.call_method1("maximum", (expanded, 1))?))?,),
    )?
    .call_method1("astype", (np.getattr("uint8")?,))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stitched_removed_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_validate_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_window, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_clip_families, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_initial, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_delta, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_via_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_project, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_families, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_via_record, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_exact_box, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_apply, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_accumulate, m)?)?;
    m.add_function(wrap_pyfunction!(stitched_raster_result, m)?)?;
    Ok(())
}
#[pyfunction]
fn stitched_validate_matrix(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
    let np = py.import("numpy")?;
    if !np
        .call_method1("isfinite", (matrix,))?
        .call_method0("all")?
        .is_truthy()?
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Вырожденное преобразование кадра",
        ));
    }
    let first = PySlice::new(py, 0, 2, 1);
    if np
        .getattr("linalg")?
        .call_method1("cond", (matrix.get_item((&first, &first))?,))?
        .extract::<f64>()?
        > 1e6
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Вырожденное преобразование кадра",
        ));
    }
    Ok(())
}
#[pyfunction]
fn stitched_window<'py>(
    py: Python<'py>,
    poses: &Bound<'py, PyDict>,
    active: &Bound<'py, PyAny>,
    neighbor: Option<&Bound<'py, PyAny>>,
    window_size: i64,
) -> PyResult<StitchedWindow<'py>> {
    let active_shape = poses
        .get_item(active)?
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "Для межкадровой правки нужны текущий и соседний кадры в плане",
            )
        })?
        .get_item(2)?;
    let chosen = if let Some(key) = neighbor {
        key.clone()
    } else {
        let mut best: Option<Bound<'py, PyTuple>> = None;
        let mut best_key: Option<Bound<'py, PyAny>> = None;
        for (key, value) in poses.iter() {
            if key.eq(active)? {
                continue;
            }
            let shape = value.get_item(2)?;
            let rank = (
                active_shape.call_method1("distance", (&shape,))?,
                active_shape
                    .getattr("centroid")?
                    .call_method1("distance", (shape.getattr("centroid")?,))?,
                key.clone(),
            )
                .into_pyobject(py)?;
            let better = if let Some(ref old) = best {
                rank.lt(old)?
            } else {
                true
            };
            if better {
                best = Some(rank);
                best_key = Some(key);
            }
        }
        best_key.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "Для межкадровой правки нужны текущий и соседний кадры в плане",
            )
        })?
    };
    if chosen.eq(active)? || !poses.contains(&chosen)? {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Соседний кадр отсутствует в плане",
        ));
    }
    let neighbor = poses.get_item(&chosen)?.unwrap().get_item(2)?;
    let seam = active_shape.call_method1("intersection", (&neighbor,))?;
    let center = if !seam.getattr("is_empty")?.is_truthy()? {
        seam.getattr("centroid")?
    } else {
        py.import("shapely")?
            .call_method1("shortest_line", (&active_shape, &neighbor))?
            .getattr("centroid")?
    };
    let (x1, y1, x2, y2) = active_shape
        .call_method1("union", (neighbor,))?
        .getattr("bounds")?
        .extract::<(f64, f64, f64, f64)>()?;
    let left = x1
        .floor()
        .max((center.getattr("x")?.extract::<f64>()? - window_size as f64 / 2.).floor())
        as i64;
    let top = y1
        .floor()
        .max((center.getattr("y")?.extract::<f64>()? - window_size as f64 / 2.).floor())
        as i64;
    let right = (x2.ceil() as i64).min(left + window_size);
    let bottom = (y2.ceil() as i64).min(top + window_size);
    let window = py
        .import("shapely")?
        .call_method1("box", (left, top, right, bottom))?;
    Ok(((left, top), (right - left, bottom - top), window))
}
#[pyfunction]
fn stitched_clip_families<'py>(
    py: Python<'py>,
    families: &Bound<'py, PyDict>,
    matrix: &Bound<'py, PyAny>,
    window: &Bound<'py, PyAny>,
    origin: (i64, i64),
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    let kw = PyDict::new(py);
    kw.set_item("xoff", -origin.0)?;
    kw.set_item("yoff", -origin.1)?;
    let affinity = py.import("shapely.affinity")?;
    for (_, shape) in families.iter() {
        let clipped =
            stitched_project(py, &shape, matrix)?.call_method1("intersection", (window,))?;
        if clipped.getattr("area")?.is_truthy()? {
            out.append(affinity.call_method("translate", (clipped,), Some(&kw))?)?;
        }
    }
    Ok(out)
}
#[pyfunction]
fn stitched_initial<'py>(
    py: Python<'py>,
    local: &Bound<'py, PyAny>,
    sources: &Bound<'py, PyAny>,
    window: &Bound<'py, PyAny>,
    origin: (i64, i64),
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let geometry = py.import("shapely")?.call_method1("union_all", (local,))?;
    let initial = py
        .import("contour.graphics.brush_vector")?
        .call_method1("shapely_to_polygon_data_list", (geometry,))?
        .cast_into::<PyList>()?;
    let families = stitched_families(py, initial.as_any())?;
    let baseline = py
        .import("shapely")?
        .call_method1("union_all", (families.values(),))?;
    let vias = PyDict::new(py);
    let visible = PyDict::new(py);
    let mut next = None;
    for p in initial.iter() {
        let id = p.getattr("id")?.extract::<i64>()?;
        next = Some(next.map_or(id, |n: i64| n.max(id)));
    }
    let mut next = next.unwrap_or(0) + 1;
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    let translate = py.import("shapely.affinity")?.getattr("translate")?;
    let kw = PyDict::new(py);
    kw.set_item("xoff", -origin.0)?;
    kw.set_item("yoff", -origin.1)?;
    for source in sources.try_iter()? {
        let source = source?;
        let matrix = source.getattr("matrix")?;
        for r in source.getattr("records")?.try_iter()? {
            let r = r?;
            if !via(&r)? {
                continue;
            }
            let global = stitched_project(py, &polygon.call1((r.getattr("points")?,))?, &matrix)?;
            if global
                .call_method1("intersection", (window,))?
                .getattr("area")?
                .extract::<f64>()?
                == 0.
            {
                continue;
            }
            let signature = global.call_method0("normalize")?.getattr("wkb")?;
            let key = if let Some(value) = visible.get_item(&signature)? {
                value.extract::<i64>()?
            } else {
                let key = next;
                next += 1;
                visible.set_item(signature, key)?;
                let local = translate.call((global,), Some(&kw))?;
                initial.append(stitched_via_record(py, key, &local)?)?;
                vias.set_item(key, local)?;
                key
            };
            source.getattr("via_ids")?.set_item(r.getattr("id")?, key)?;
        }
    }
    Ok((initial, baseline, vias))
}
#[pyfunction]
fn stitched_delta<'py>(
    py: Python<'py>,
    polygons: &Bound<'py, PyAny>,
    baseline: &Bound<'py, PyAny>,
    baseline_vias: &Bound<'py, PyDict>,
    origin: (i64, i64),
    sources: &Bound<'py, PyAny>,
) -> PyResult<StitchedDelta<'py>> {
    let shapely = py.import("shapely")?;
    let affinity = py.import("shapely.affinity")?;
    let edited = shapely.call_method1("union_all", (stitched_families(py, polygons)?.values(),))?;
    let kw = PyDict::new(py);
    kw.set_item("xoff", origin.0)?;
    kw.set_item("yoff", origin.1)?;
    let added = affinity.call_method(
        "translate",
        (edited.call_method1("difference", (baseline,))?,),
        Some(&kw),
    )?;
    let removed = affinity.call_method(
        "translate",
        (baseline.call_method1("difference", (&edited,))?,),
        Some(&kw),
    )?;
    let delta = added.call_method1("union", (&removed,))?;
    let vias = PyDict::new(py);
    let polygon = py.import("shapely.geometry")?.getattr("Polygon")?;
    for p in polygons.try_iter()? {
        let p = p?;
        if via(&p)? {
            vias.set_item(p.getattr("id")?, polygon.call1((p.getattr("points")?,))?)?;
        }
    }
    for (_, shape) in vias.iter() {
        if shape.getattr("is_empty")?.is_truthy()? || !shape.getattr("is_valid")?.is_truthy()? {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Некорректная геометрия перехода",
            ));
        }
    }
    let removed_vias = PySet::empty(py)?;
    for (key, shape) in baseline_vias.iter() {
        let changed = if let Some(current) = vias.get_item(&key)? {
            !shape.call_method1("equals", (current,))?.is_truthy()?
        } else {
            true
        };
        if changed {
            removed_vias.add(key)?;
        }
    }
    let added_vias = PyDict::new(py);
    for (key, shape) in vias.iter() {
        if !baseline_vias.contains(&key)? || removed_vias.contains(&key)? {
            added_vias.set_item(key, affinity.call_method("translate", (shape,), Some(&kw))?)?;
        }
    }
    if delta.getattr("is_empty")?.is_truthy()? && removed_vias.is_empty() && added_vias.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Нет изменений для экспорта",
        ));
    }
    let footprints = PyList::empty(py);
    for source in sources.try_iter()? {
        footprints.append(source?.getattr("footprint")?)?;
    }
    let covered = shapely.call_method1("union_all", (footprints,))?;
    let shapes = PyList::new(py, [added.clone()])?;
    for (_, shape) in added_vias.iter() {
        shapes.append(shape)?;
    }
    for shape in shapes.iter() {
        if shape
            .call_method1("difference", (&covered,))?
            .getattr("area")?
            .extract::<f64>()?
            > 1e-6
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Часть правки вне зарегистрированных кадров",
            ));
        }
    }
    Ok((added, removed, delta, removed_vias, added_vias))
}
#[pyfunction]
fn stitched_via_pieces<'py>(
    py: Python<'py>,
    added_vias: &Bound<'py, PyDict>,
    source: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let pieces = PyList::empty(py);
    let keys = PyList::empty(py);
    for (key, shape) in added_vias.iter() {
        let piece = shape.call_method1("intersection", (source.getattr("footprint")?,))?;
        if piece.getattr("area")?.extract::<f64>()? > 1e-9 {
            let inverse = py
                .import("numpy")?
                .getattr("linalg")?
                .call_method1("inv", (source.getattr("matrix")?,))?;
            pieces.append(stitched_exact_box(
                py,
                &stitched_project(py, &piece, &inverse)?,
                &source.getattr("tile")?.getattr("catalog_xy")?,
            )?)?;
            keys.append(key)?;
        }
    }
    Ok((pieces, keys))
}
#[pyfunction]
fn stitched_removed_manifest<'py>(
    baseline: &Bound<'py, PyDict>,
    removed: &Bound<'py, PyAny>,
    origin: (i64, i64),
) -> PyResult<Bound<'py, PyDict>> {
    let py = baseline.py();
    let affinity = py.import("shapely.affinity")?;
    let geometry = py.import("shapely.geometry")?;
    let kw = PyDict::new(py);
    kw.set_item("xoff", origin.0)?;
    kw.set_item("yoff", origin.1)?;
    let result = PyDict::new(py);
    for key in removed.try_iter()? {
        let key = key?;
        let shape = baseline
            .get_item(&key)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_string()))?;
        let moved = affinity.call_method("translate", (shape,), Some(&kw))?;
        result.set_item(key.str()?, geometry.call_method1("mapping", (moved,))?)?;
    }
    Ok(result)
}
