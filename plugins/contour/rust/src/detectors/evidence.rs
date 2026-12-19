type AffineTransform = (f64, f64, f64, f64, f64, f64);
type TerminalSample = ((f64, f64), (f64, f64), (f64, f64));
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple};
#[pyfunction]
pub fn context_iou(
    current: &Bound<'_, PyAny>,
    other: &Bound<'_, PyAny>,
    mask: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    let keys = current
        .call_method0("keys")?
        .call_method1("__and__", (other.call_method0("keys")?,))?;
    let (mut shared, mut total) = (0., 0.);
    for key in keys.try_iter()? {
        let key = key?;
        let mut a = current.get_item(&key)?;
        let mut b = other.get_item(&key)?;
        if let Some(m) = &mask {
            a = a.call_method1("difference", (m,))?;
            b = b.call_method1("difference", (m,))?;
        }
        let overlap: f64 = a
            .call_method1("intersection", (&b,))?
            .getattr("area")?
            .extract()?;
        shared += overlap;
        total +=
            a.getattr("area")?.extract::<f64>()? + b.getattr("area")?.extract::<f64>()? - overlap;
    }
    Ok(if total != 0. {
        Some(shared / total)
    } else {
        None
    })
}
pub fn rotations() -> Vec<(String, (i64, i64, i64, i64))> {
    let mut result = vec![];
    for reflected in [false, true] {
        for (turn, (mut a, b, mut d, e)) in
            [(1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0)]
                .into_iter()
                .enumerate()
        {
            if reflected {
                a = -a;
                d = -d;
            }
            result.push((
                format!("{}r{}", if reflected { "mirror_" } else { "" }, turn * 90),
                (a, b, d, e),
            ));
        }
    }
    result
}
#[pyfunction]
pub fn orientations(
    py: Python<'_>,
    source: Bound<'_, PyAny>,
    target: Bound<'_, PyAny>,
) -> PyResult<Vec<(String, AffineTransform)>> {
    let (sx, sy): (f64, f64) = source
        .getattr("centroid")?
        .getattr("coords")?
        .get_item(0)?
        .extract()?;
    let (tx, ty): (f64, f64) = target
        .getattr("centroid")?
        .getattr("coords")?
        .get_item(0)?
        .extract()?;
    let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
    let mut result = vec![];
    for (name, (a, b, d, e)) in rotations() {
        let (a, b, d, e) = (a as f64, b as f64, d as f64, e as f64);
        let transform = (a, b, d, e, tx - a * sx - b * sy, ty - d * sx - e * sy);
        let kw = PyDict::new(py);
        kw.set_item("normalize", true)?;
        if affine
            .call1((&source, transform))?
            .call_method("equals_exact", (&target, 1e-8), Some(&kw))?
            .is_truthy()?
        {
            result.push((name, transform));
        }
    }
    Ok(result)
}
#[pyfunction]
pub fn indexed_hits<'py>(
    py: Python<'py>,
    index: &Bound<'py, PyAny>,
    layer: &str,
    clip: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let tree = index.getattr("trees")?.get_item(layer)?;
    let kw = PyDict::new(py);
    kw.set_item("predicate", "intersects")?;
    let indices = tree.call_method("query", (clip,), Some(&kw))?;
    let ids = index.getattr("ids")?.get_item(layer)?;
    let mut found = vec![];
    for i in indices.try_iter()? {
        let i: usize = i?.extract()?;
        found.push(ids.get_item(i)?.extract::<i64>()?);
    }
    found.sort();
    PyTuple::new(py, found)
}
#[pyfunction]
pub fn indexed_crop<'py>(
    py: Python<'py>,
    index: &Bound<'py, PyAny>,
    layer: &str,
    clip: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let shapes = index.getattr("layers")?.get_item(layer)?;
    let mut clipped = vec![];
    for key in indexed_hits(py, index, layer, clip.clone())?.iter() {
        clipped.push(
            shapes
                .get_item(key)?
                .call_method1("intersection", (&clip,))?,
        );
    }
    py.import("shapely")?
        .getattr("union_all")?
        .call1((clipped,))
}
#[pyfunction]
pub fn mask_occupancy(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    patch: Bound<'_, PyAny>,
) -> PyResult<Option<f64>> {
    let (x, y): (f64, f64) = observation.getattr("origin")?.extract()?;
    let foreground = observation.getattr("foreground")?;
    let (h, w): (usize, usize) = foreground.getattr("shape")?.extract()?;
    let shapely = py.import("shapely")?;
    if !shapely
        .getattr("box")?
        .call1((x, y, x + w as f64, y + h as f64))?
        .call_method1("covers", (&patch,))?
        .is_truthy()?
    {
        return Ok(None);
    }
    let (l, t, r, b): (f64, f64, f64, f64) = patch.getattr("bounds")?.extract()?;
    let (i, j, ei, ej) = (
        (l - x).floor() as isize,
        (t - y).floor() as isize,
        (r - x).ceil() as isize,
        (b - y).ceil() as isize,
    );
    let columns: Vec<f64> = (i..ei).map(|v| v as f64 + x + 0.5).collect();
    let rows: Vec<Vec<f64>> = (j..ej).map(|v| vec![v as f64 + y + 0.5]).collect();
    let inside = shapely
        .getattr("intersects_xy")?
        .call1((&patch, vec![columns], rows))?;
    if !inside.call_method0("any")?.is_truthy()? {
        return Ok(None);
    }
    let slices = (PySlice::new(py, j, ej, 1), PySlice::new(py, i, ei, 1));
    let valid = observation.getattr("valid")?;
    if !valid.is_none()
        && !valid
            .get_item(slices.clone())?
            .get_item(&inside)?
            .call_method0("all")?
            .is_truthy()?
    {
        return Ok(None);
    }
    Ok(Some(
        foreground
            .get_item(slices)?
            .get_item(inside)?
            .call_method0("mean")?
            .extract()?,
    ))
}
#[pyfunction]
pub fn seam_offsets<'py>(
    py: Python<'py>,
    shifts: Bound<'py, PyAny>,
    seams: Bound<'py, PyAny>,
    distance: f64,
    tolerance: f64,
) -> PyResult<Bound<'py, PyList>> {
    if !distance.is_finite() || !tolerance.is_finite() || distance < 0. || tolerance < 0. {
        return Err(PyValueError::new_err(
            "seam distance and offset tolerance must be finite and nonnegative",
        ));
    }
    let unique = py.import("builtins")?.getattr("set")?.call1((shifts,))?;
    let mut shifts = vec![];
    for s in unique.try_iter()? {
        let s = s?;
        let expected: (f64, f64) = s.getattr("expected_xy")?.extract()?;
        let observed: (f64, f64) = s.getattr("observed_xy")?.extract()?;
        let offset = (observed.0 - expected.0, observed.1 - expected.1);
        shifts.push((expected, observed, offset));
    }
    shifts.sort_by(|a, b| {
        (a.0, a.1)
            .partial_cmp(&(b.0, b.1))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let shapely = py.import("shapely")?;
    let point = shapely.getattr("Point")?;
    let dist = py.import("math")?.getattr("dist")?;
    let result = PyList::empty(py);
    for item in seams.call_method0("items")?.try_iter()? {
        let item = item?;
        let name = item.get_item(0)?;
        let seam = item.get_item(1)?;
        let mut nearby = vec![];
        for s in &shifts {
            if point
                .call1((s.0,))?
                .call_method1("distance", (&seam,))?
                .extract::<f64>()?
                <= distance
                && dist.call1((s.2, (0, 0)))?.extract::<f64>()? > tolerance
            {
                nearby.push(s);
            }
        }
        let points: Vec<_> = nearby
            .iter()
            .map(|s| point.call1((s.2,)))
            .collect::<PyResult<_>>()?;
        let index = shapely.getattr("STRtree")?.call1((points,))?;
        let mut visited = vec![];
        for sample in &nearby {
            if visited.contains(&sample.0) {
                continue;
            }
            let kw = PyDict::new(py);
            kw.set_item("predicate", "dwithin")?;
            kw.set_item("distance", tolerance)?;
            let neighbors = index.call_method("query", (point.call1((sample.2,))?,), Some(&kw))?;
            let mut group = vec![];
            for i in neighbors.try_iter()? {
                let i: usize = i?.extract()?;
                let s = nearby[i];
                if visited.contains(&s.0) {
                    continue;
                }
                if let Some(pos) = group.iter().position(|v: &&TerminalSample| v.0 == s.0) {
                    group[pos] = s;
                } else {
                    group.push(s);
                }
            }
            if group.len() < 3 {
                continue;
            }
            let median = py.import("statistics")?.getattr("median")?;
            let dx = median.call1((group.iter().map(|s| s.2 .0).collect::<Vec<_>>(),))?;
            let dy = median.call1((group.iter().map(|s| s.2 .1).collect::<Vec<_>>(),))?;
            let mut sites: Vec<_> = group.iter().map(|s| s.0).collect();
            sites.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let row = PyDict::new(py);
            row.set_item("seam", &name)?;
            row.set_item("offset", (dx, dy))?;
            row.set_item("sites", &sites)?;
            result.append(row)?;
            visited.extend(sites);
        }
    }
    Ok(result)
}

fn check(cancel: &Option<Bound<'_, PyAny>>) -> PyResult<()> {
    if let Some(c) = cancel {
        if c.is_truthy()? && c.call0()?.is_truthy()? {
            return Err(PyErr::from_value(
                c.py()
                    .import("concurrent.futures")?
                    .getattr("CancelledError")?
                    .call0()?,
            ));
        }
    }
    Ok(())
}
fn area(g: &Bound<'_, PyAny>) -> PyResult<f64> {
    g.getattr("area")?.extract()
}
fn crop_layers<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for key in data.getattr("layers")?.try_iter()? {
        let key = key?;
        result.set_item(&key, data.call_method1("crop", (&key, bounds))?)?;
    }
    Ok(result)
}
fn shared<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    a.call_method0("keys")?
        .call_method1("__and__", (b.call_method0("keys")?,))
}

fn matched<'py>(
    py: Python<'py>,
    name: Bound<'py, PyAny>,
    source_type: &str,
    fill: f64,
    similarity: Option<f64>,
    wants: bool,
    orientation: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let support = if wants { fill } else { 1. - fill };
    let result = PyDict::new(py);
    result.set_item("source", name)?;
    result.set_item("source_type", source_type)?;
    result.set_item(
        "vote",
        if support >= 0.75 {
            "support"
        } else if support <= 0.25 {
            "contradiction"
        } else {
            "mixed"
        },
    )?;
    result.set_item("site_fill", fill)?;
    result.set_item("context_iou", similarity)?;
    result.set_item("orientation", orientation)?;
    Ok(result)
}
#[pyfunction]
pub fn evidence_groups<'py>(
    py: Python<'py>,
    this: &Bound<'py, PyAny>,
    template: Bound<'py, PyAny>,
    cancel: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let cache = this.getattr("_pattern_groups")?;
    if !cache.contains(&template)? {
        let groups = PyDict::new(py);
        let data = this.getattr("_data")?;
        let translate = py.import("shapely.affinity")?.getattr("translate")?;
        for peer in this.getattr("_cells")?.try_iter()? {
            let peer = peer?;
            check(&cancel)?;
            if !peer.getattr("template")?.eq(&template)? {
                continue;
            }
            let bounds = peer.getattr("bounds")?;
            let (x, y, x1, y1): (f64, f64, f64, f64) = bounds.getattr("bounds")?.extract()?;
            let pattern = crop_layers(py, &data, &bounds)?;
            let mut local = vec![];
            for shape in pattern.values().iter() {
                local.push(
                    translate
                        .call1((shape, -x, -y))?
                        .call_method0("normalize")?
                        .getattr("wkb")?,
                );
            }
            let key = (x1 - x, y1 - y, PyTuple::new(py, local)?).into_pyobject(py)?;
            if !groups.contains(&key)? {
                groups.set_item(&key, (&bounds, pattern, PyList::empty(py)))?;
            }
            groups
                .get_item(&key)?
                .unwrap()
                .get_item(2)?
                .call_method1("append", ((peer.getattr("instance")?, (x, y, x1, y1)),))?;
        }
        cache.set_item(&template, PyTuple::new(py, groups.values().iter())?)?;
    }
    cache.get_item(template)
}
#[pyfunction]
pub fn cell_matches<'py>(
    py: Python<'py>,
    this: &Bound<'py, PyAny>,
    layer: &str,
    patch: Bound<'py, PyAny>,
    wants: bool,
    window: Bound<'py, PyAny>,
    cancel: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    use pyo3::types::PySet;
    let data = this.getattr("_data")?;
    let out = PyList::empty(py);
    if !data.getattr("layers")?.contains(layer)? {
        return Ok(out);
    }
    let voted = PySet::empty(py)?;
    let cells = this.getattr("_cells")?;
    let tree = this.getattr("_cell_tree")?;
    let kw = PyDict::new(py);
    kw.set_item("predicate", "covered_by")?;
    let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
    for i in tree
        .call_method("query", (&patch,), Some(&kw))?
        .try_iter()?
    {
        let i: usize = i?.extract()?;
        let target = cells.get_item(i)?;
        let target_bounds = target.getattr("bounds")?;
        let excluded = PySet::empty(py)?;
        for j in tree.call_method1("query", (&target_bounds,))?.try_iter()? {
            let j: usize = j?.extract()?;
            let bounds = cells.get_item(j)?.getattr("bounds")?;
            if area(&bounds.call_method1("intersection", (&target_bounds,))?)? > 0. {
                excluded.add(bounds.getattr("bounds")?)?;
            }
        }
        let clip = target_bounds.call_method1("intersection", (&window,))?;
        let current = crop_layers(py, &data, &clip)?;
        for group in
            evidence_groups(py, this, target.getattr("template")?, cancel.clone())?.try_iter()?
        {
            let group = group?;
            let bounds = group.get_item(0)?;
            let pattern = group.get_item(1)?;
            let peers = group.get_item(2)?;
            check(&cancel)?;
            let mut eligible = vec![];
            for peer in peers.try_iter()? {
                let peer = peer?;
                let footprint = peer.get_item(1)?;
                if !excluded.contains(&footprint)? && !voted.contains(&footprint)? {
                    eligible.push((peer.get_item(0)?, footprint));
                }
            }
            if eligible.is_empty() {
                continue;
            }
            let mut choices = vec![];
            for (name, transform) in orientations(py, bounds, target_bounds.clone())? {
                let placed = PyDict::new(py);
                for pair in pattern.call_method0("items")?.try_iter()? {
                    let pair = pair?;
                    placed.set_item(
                        pair.get_item(0)?,
                        affine
                            .call1((pair.get_item(1)?, transform))?
                            .call_method1("intersection", (&clip,))?,
                    )?;
                }
                if let Some(score) =
                    context_iou(current.as_any(), placed.as_any(), Some(patch.clone()))?
                {
                    if score >= 0.8 {
                        let fill = area(
                            &placed
                                .get_item(layer)?
                                .unwrap()
                                .call_method1("intersection", (&patch,))?,
                        )? / area(&patch)?;
                        choices.push((
                            score,
                            matched(
                                py,
                                eligible[0].0.clone(),
                                "cell",
                                fill,
                                Some(score),
                                wants,
                                Some(&name),
                            )?,
                        ));
                    }
                }
            }
            if choices.is_empty() {
                continue;
            }
            choices.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let (score, best) = &choices[0];
            let vote = best.get_item("vote")?.unwrap();
            let mut consistent = true;
            for (value, choice) in &choices {
                if *value >= *score - 0.01 && !choice.get_item("vote")?.unwrap().eq(&vote)? {
                    consistent = false;
                    break;
                }
            }
            if consistent {
                for (source, footprint) in eligible {
                    if !voted.contains(&footprint)? {
                        voted.add(footprint)?;
                        let result = best.copy()?;
                        result.set_item("source", source)?;
                        out.append(result)?;
                    }
                }
            }
        }
    }
    Ok(out)
}
#[pyfunction]
pub fn evidence_assess<'py>(
    py: Python<'py>,
    this: &Bound<'py, PyAny>,
    kind: &str,
    layer: &str,
    patch: Bound<'py, PyAny>,
    cancel: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    check(&cancel)?;
    let wants = matches!(
        kind,
        "collinear_gap" | "t_gap" | "missing_metal" | "missing_via" | "shifted_via"
    );
    if !wants
        && !matches!(
            kind,
            "extra_metal" | "narrow_bridge" | "point_touch" | "extra_via"
        )
    {
        return Err(PyValueError::new_err(format!(
            "unknown topology candidate kind: {}",
            kind
        )));
    }
    if patch.getattr("is_empty")?.is_truthy()?
        || !patch.getattr("is_valid")?.is_truthy()?
        || area(&patch)? <= 0.
    {
        return Err(PyValueError::new_err(
            "the disputed site must have positive valid area",
        ));
    }
    let matches = PyList::empty(py);
    let kw = PyDict::new(py);
    kw.set_item("cap_style", "square")?;
    kw.set_item("join_style", "mitre")?;
    let window =
        patch
            .getattr("envelope")?
            .call_method("buffer", (this.getattr("_radius")?,), Some(&kw))?;
    let data = this.getattr("_data")?;
    for entry in this.getattr("_vectors")?.try_iter()? {
        let entry = entry?;
        let source = entry.get_item(0)?;
        let other = entry.get_item(1)?;
        let source_type: String = entry.get_item(2)?.extract()?;
        let coverage = source.getattr("coverage")?;
        if !other.getattr("layers")?.contains(layer)?
            || !coverage.call_method1("covers", (&patch,))?.is_truthy()?
        {
            continue;
        }
        let clip = window.call_method1("intersection", (coverage,))?;
        let current = PyDict::new(py);
        let alternate = PyDict::new(py);
        for key in shared(&data.getattr("layers")?, &other.getattr("layers")?)?.try_iter()? {
            let key = key?;
            current.set_item(&key, data.call_method1("crop", (&key, &clip))?)?;
            alternate.set_item(&key, other.call_method1("crop", (&key, &clip))?)?;
        }
        let similarity = context_iou(current.as_any(), alternate.as_any(), Some(patch.clone()))?;
        if !alternate.contains(layer)?
            || (source_type != "reference" && similarity.is_none_or(|v| v < 0.8))
        {
            continue;
        }
        let fill = area(
            &alternate
                .get_item(layer)?
                .unwrap()
                .call_method1("intersection", (&patch,))?,
        )? / area(&patch)?;
        matches.append(matched(
            py,
            source.getattr("name")?,
            &source_type,
            fill,
            similarity,
            wants,
            None,
        )?)?;
    }
    for mask in this.getattr("_masks")?.try_iter()? {
        let mask = mask?;
        if mask.getattr("layer")?.eq(layer)? {
            let fill = mask.call_method1("occupancy", (&patch,))?;
            if !fill.is_none() {
                matches.append(matched(
                    py,
                    mask.getattr("name")?,
                    "mask",
                    fill.extract()?,
                    None,
                    wants,
                    None,
                )?)?;
            }
        }
    }
    matches.call_method1(
        "extend",
        (cell_matches(
            py,
            this,
            layer,
            patch.clone(),
            wants,
            window,
            cancel,
        )?,),
    )?;
    let pins = PyList::empty(py);
    let point = py.import("shapely")?.getattr("Point")?;
    for pin in this.getattr("_pins")?.try_iter()? {
        let pin = pin?;
        if pin.getattr("layer")?.eq(layer)?
            && patch
                .call_method1("covers", (point.call1((pin.getattr("xy")?,))?,))?
                .is_truthy()?
        {
            let value = PyDict::new(py);
            for name in ["instance", "name", "role"] {
                value.set_item(name, pin.getattr(name)?)?;
            }
            pins.append(value)?;
        }
    }
    let mut support = 0;
    let mut contradiction = 0;
    for m in matches.iter() {
        let vote = m.get_item("vote")?;
        if vote.eq("support")? {
            support += 1;
        }
        if vote.eq("contradiction")? {
            contradiction += 1;
        }
    }
    let out = PyDict::new(py);
    out.set_item("support_count", support)?;
    out.set_item("contradiction_count", contradiction)?;
    out.set_item("matches", matches)?;
    out.set_item("pins", pins)?;
    Ok(out)
}

fn anchor_key<'py>(
    py: Python<'py>,
    layer: Bound<'py, PyAny>,
    shape: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (x0, y0, x1, y1): (f64, f64, f64, f64) = shape.getattr("bounds")?.extract()?;
    let round = py.import("builtins")?.getattr("round")?;
    let mut dimensions = [
        round.call1((x1 - x0, 5))?.extract::<f64>()?,
        round.call1((y1 - y0, 5))?.extract::<f64>()?,
    ];
    dimensions.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok((
        layer,
        round.call1((area(shape)?, 5))?,
        dimensions[0],
        dimensions[1],
    )
        .into_pyobject(py)?
        .into_any())
}
#[pyfunction]
pub fn find_cell_instances<'py>(
    py: Python<'py>,
    layers: Bound<'py, PyAny>,
    exemplar: Bound<'py, PyAny>,
    limit: Option<i64>,
    cancel: Option<Bound<'py, PyAny>>,
    exemplar_layers: Option<Bound<'py, PyAny>>,
    covered: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    use pyo3::types::PySet;
    check(&cancel)?;
    if limit.is_some_and(|v| v < 1) {
        return Err(PyValueError::new_err(
            "specify a positive result limit or None",
        ));
    }
    let module = py.import("contour.topology_evidence")?;
    let index = module.getattr("_IndexedLayers")?.call1((&layers,))?;
    let reference = match exemplar_layers {
        Some(v) => module.getattr("_IndexedLayers")?.call1((v,))?,
        None => index.clone(),
    };
    let exemplar_bounds = exemplar.getattr("bounds")?;
    let pattern = crop_layers(py, &reference, &exemplar_bounds)?;
    let anchors = PyDict::new(py);
    for layer in reference.getattr("layers")?.try_iter()? {
        let layer = layer?;
        for idx in reference
            .call_method1("hits", (&layer, &exemplar_bounds))?
            .try_iter()?
        {
            let shape = reference
                .getattr("layers")?
                .get_item(&layer)?
                .get_item(idx?)?;
            if exemplar_bounds
                .call_method1("covers", (&shape,))?
                .is_truthy()?
            {
                let key = anchor_key(py, layer.clone(), &shape)?;
                if !anchors.contains(&key)? {
                    anchors.set_item(&key, PyList::empty(py))?;
                }
                anchors
                    .get_item(&key)?
                    .unwrap()
                    .call_method1("append", (shape,))?;
            }
        }
    }
    let result = PyList::empty(py);
    if anchors.is_empty() {
        return Ok(result);
    }
    let destinations = PyDict::new(py);
    for pair in layers.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let layer = pair.get_item(0)?;
        for shape in pair.get_item(1)?.call_method0("values")?.try_iter()? {
            let shape = shape?;
            check(&cancel)?;
            let key = anchor_key(py, layer.clone(), &shape)?;
            if anchors.contains(&key)?
                && !exemplar_bounds
                    .call_method1("covers", (&shape,))?
                    .is_truthy()?
            {
                if !destinations.contains(&key)? {
                    destinations.set_item(&key, PyList::empty(py))?;
                }
                destinations
                    .get_item(&key)?
                    .unwrap()
                    .call_method1("append", (shape,))?;
            }
        }
    }
    let mut ranked = vec![];
    for (key, shapes) in anchors.iter() {
        if let Some(dest) = destinations.get_item(&key)? {
            if dest.len()? > 0 {
                for shape in shapes.try_iter()? {
                    let shape = shape?;
                    ranked.push((dest.len()?, area(&shape)?, key.clone(), shape));
                }
            }
        }
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    let proposals = PyDict::new(py);
    let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
    let (left, top, right, bottom): (f64, f64, f64, f64) =
        exemplar_bounds.getattr("bounds")?.extract()?;
    for (_, _, key, anchor) in ranked.into_iter().take(3) {
        let (sx, sy): (f64, f64) = anchor
            .getattr("centroid")?
            .getattr("coords")?
            .get_item(0)?
            .extract()?;
        let (ax, ay, bx, by): (f64, f64, f64, f64) = anchor.getattr("bounds")?.extract()?;
        let mut poses = vec![];
        for (name, (a, b, d, e)) in rotations() {
            let (a, b, d, e) = (a as f64, b as f64, d as f64, e as f64);
            let transform = (a, b, d, e, -a * sx - b * sy, -d * sx - e * sy);
            let bounds: (f64, f64, f64, f64) = affine
                .call1((&exemplar_bounds, transform))?
                .getattr("bounds")?
                .extract()?;
            let width = if a != 0. { bx - ax } else { by - ay };
            poses.push((name, transform, bounds, width));
        }
        for shape in destinations.get_item(&key)?.unwrap().try_iter()? {
            let shape = shape?;
            check(&cancel)?;
            let (cx, cy): (f64, f64) = shape
                .getattr("centroid")?
                .getattr("coords")?
                .get_item(0)?
                .extract()?;
            let (x0, _, x1, _): (f64, f64, f64, f64) = shape.getattr("bounds")?.extract()?;
            for (name, (a, b, d, e, dx, dy), (x, y, xx, yy), width) in &poses {
                if (width - (x1 - x0)).abs() > 1e-5 {
                    continue;
                }
                let coords = (x + cx, y + cy, xx + cx, yy + cy);
                if coords.0 < right && left < coords.2 && coords.1 < bottom && top < coords.3 {
                    continue;
                }
                if !proposals.contains(coords)? {
                    proposals.set_item(coords, PySet::empty(py)?)?;
                }
                proposals
                    .get_item(coords)?
                    .unwrap()
                    .call_method1("add", ((name, (*a, *b, *d, *e, dx + cx, dy + cy)),))?;
            }
        }
    }
    let shapely = py.import("shapely")?;
    let mut matches = vec![];
    for (coords, orientations) in proposals.iter() {
        check(&cancel)?;
        let coords_tuple: (f64, f64, f64, f64) = coords.extract()?;
        let bounds = shapely.getattr("box")?.call1(coords_tuple)?;
        if let Some(covered) = &covered {
            if !covered.call1((&bounds,))?.is_truthy()? {
                continue;
            }
        }
        let actual = crop_layers(py, &index, &bounds)?;
        let mut candidates = vec![];
        for pose in orientations.try_iter()? {
            let pose = pose?;
            let name: String = pose.get_item(0)?.extract()?;
            let transform = pose.get_item(1)?;
            let placed = PyDict::new(py);
            for (k, v) in pattern.iter() {
                placed.set_item(k, affine.call1((v, &transform))?)?;
            }
            if let Some(score) = context_iou(actual.as_any(), placed.as_any(), None)? {
                if score >= 0.8 {
                    candidates.push((score, name));
                }
            }
        }
        if !candidates.is_empty() {
            candidates.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.1.cmp(&a.1))
            });
            let (score, name) = &candidates[0];
            let orientation = if candidates.len() == 1 || candidates[1].0 < *score - 0.01 {
                Some(name.clone())
            } else {
                None
            };
            matches.push((*score, bounds, coords_tuple, orientation));
        }
    }
    matches.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    let tree = shapely
        .getattr("STRtree")?
        .call1((matches.iter().map(|m| m.1.clone()).collect::<Vec<_>>(),))?;
    let mut suppressed = std::collections::HashSet::new();
    let template = exemplar.getattr("template")?;
    let instance: String = exemplar.getattr("instance")?.extract()?;
    for (i, (_, bounds, _, orientation)) in matches.iter().enumerate() {
        check(&cancel)?;
        if suppressed.contains(&i) {
            continue;
        }
        result.append(module.getattr("CellInstance")?.call1((
            &template,
            format!("{}-{}", instance, result.len() + 1),
            bounds,
            orientation,
        ))?)?;
        if limit == Some(result.len() as i64) {
            break;
        }
        for j in tree.call_method1("query", (bounds,))?.try_iter()? {
            let j: usize = j?.extract()?;
            if area(&matches[j].1.call_method1("intersection", (bounds,))?)? > 0. {
                suppressed.insert(j);
            }
        }
    }
    Ok(result)
}
#[pyfunction]
pub fn transfer_pins<'py>(
    py: Python<'py>,
    exemplar: Bound<'py, PyAny>,
    peer: Bound<'py, PyAny>,
    pins: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut out = vec![];
    let orientation = peer.getattr("orientation")?;
    if !peer
        .getattr("template")?
        .eq(exemplar.getattr("template")?)?
        || !orientation.is_truthy()?
    {
        return PyTuple::new(py, out);
    }
    for (name, transform) in orientations(py, exemplar.getattr("bounds")?, peer.getattr("bounds")?)?
    {
        if orientation.eq(name)? {
            let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
            let point = py.import("shapely")?.getattr("Point")?;
            let constructor = py
                .import("contour.topology_evidence")?
                .getattr("FunctionPin")?;
            for p in pins.try_iter()? {
                let p = p?;
                if p.getattr("instance")?.eq(exemplar.getattr("instance")?)? {
                    let xy = affine
                        .call1((point.call1((p.getattr("xy")?,))?, transform))?
                        .getattr("coords")?
                        .get_item(0)?;
                    out.push(constructor.call1((
                        peer.getattr("instance")?,
                        p.getattr("name")?,
                        p.getattr("role")?,
                        p.getattr("layer")?,
                        xy,
                    ))?);
                }
            }
            break;
        }
    }
    PyTuple::new(py, out)
}

use pyo3::exceptions::PyStopIteration;
fn next_item<'py>(iterator: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    match iterator.call_method0("__next__") {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.is_instance_of::<PyStopIteration>(iterator.py()) => Ok(None),
        Err(e) => Err(e),
    }
}
#[pyfunction]
pub fn peer_differences_iter(
    py: Python<'_>,
    this: Bound<'_, PyAny>,
    cancel: Option<Bound<'_, PyAny>>,
    exemplar_layers: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PeerCursor>> {
    let external = match exemplar_layers {
        Some(v) => Some(
            py.import("contour.topology_evidence")?
                .getattr("_IndexedLayers")?
                .call1((v,))?
                .unbind(),
        ),
        None => None,
    };
    let cells = this.getattr("_cells")?.call_method0("__iter__")?.unbind();
    Py::new(
        py,
        PeerCursor {
            context: this.unbind(),
            cancel: cancel.map(Bound::unbind),
            external,
            exemplars: PyDict::new(py).unbind(),
            cells,
            stage: None,
        },
    )
}
#[pyclass]
pub struct ReferenceCursor {
    context: Py<PyAny>,
    cancel: Option<Py<PyAny>>,
    exemplar_layers: Option<Py<PyAny>>,
    sources: Vec<Py<PyAny>>,
    source: usize,
    layers: Vec<Py<PyAny>>,
    layer: usize,
    sign: usize,
    hits: Option<Py<PyAny>>,
    patches: Option<Py<PyAny>>,
    emitted: Py<pyo3::types::PySet>,
    peer: Option<Py<PeerCursor>>,
    initialized: bool,
}
#[pymethods]
impl ReferenceCursor {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let cancel = self.cancel.as_ref().map(|v| v.bind(py).clone());
        if !self.initialized {
            check(&cancel)?;
            self.initialized = true;
        }
        loop {
            if let Some(peer) = &self.peer {
                loop {
                    let Some(finding) = next_item(peer.bind(py).as_any())? else {
                        return Ok(None);
                    };
                    let kind: String = finding.getattr("kind")?.extract()?;
                    let key = (
                        kind.split('_').next().unwrap_or(""),
                        finding.getattr("layer")?,
                        finding
                            .getattr("patch")?
                            .call_method0("normalize")?
                            .getattr("wkb")?,
                    )
                        .into_pyobject(py)?;
                    if !self.emitted.bind(py).contains(&key)? {
                        self.emitted.bind(py).add(key)?;
                        return Ok(Some(finding.unbind()));
                    }
                }
            }
            if self.source >= self.sources.len() {
                self.peer = Some(peer_differences_iter(
                    py,
                    self.context.bind(py).clone(),
                    cancel.clone(),
                    self.exemplar_layers.as_ref().map(|v| v.bind(py).clone()),
                )?);
                continue;
            }
            let entry = self.sources[self.source].bind(py);
            if !entry.get_item(2)?.eq("reference")? {
                self.source += 1;
                continue;
            }
            let source = entry.get_item(0)?;
            let other = entry.get_item(1)?;
            let data = self.context.bind(py).getattr("_data")?;
            if self.layers.is_empty() {
                let common = shared(&data.getattr("layers")?, &other.getattr("layers")?)?;
                let sorted = py.import("builtins")?.getattr("sorted")?.call1((common,))?;
                self.layers = sorted
                    .try_iter()?
                    .map(|v| v.map(Bound::unbind))
                    .collect::<PyResult<_>>()?;
                if self.layers.is_empty() {
                    self.source += 1;
                    continue;
                }
            }
            if self.layer >= self.layers.len() {
                self.source += 1;
                self.layers.clear();
                self.layer = 0;
                self.sign = 0;
                continue;
            }
            let layer = self.layers[self.layer].bind(py);
            let sign = if self.sign == 0 { "extra" } else { "missing" };
            let coverage = source.getattr("coverage")?;
            if let Some(patches) = &self.patches {
                while let Some(patch) = next_item(patches.bind(py))? {
                    if patch
                        .call_method1("intersects", (coverage.getattr("boundary")?,))?
                        .is_truthy()?
                    {
                        continue;
                    }
                    let key = (
                        sign,
                        layer.clone(),
                        patch.call_method0("normalize")?.getattr("wkb")?,
                    )
                        .into_pyobject(py)?;
                    if self.emitted.bind(py).contains(&key)? {
                        continue;
                    }
                    self.emitted.bind(py).add(key)?;
                    let category = if layer.eq(self.context.bind(py).getattr("_via_layer")?)? {
                        "via"
                    } else {
                        "metal"
                    };
                    let result = py
                        .import("contour.topology_evidence")?
                        .getattr("ReferenceDifference")?
                        .call1((
                            format!("{}_{}", sign, category),
                            layer,
                            &patch,
                            data.call_method1("hits", (layer, &patch))?,
                        ))?;
                    return Ok(Some(result.unbind()));
                }
                self.patches = None;
            }
            let (foreground, background) = if self.sign == 0 {
                (&data, &other)
            } else {
                (&other, &data)
            };
            if self.hits.is_none() {
                self.hits = Some(
                    foreground
                        .call_method1("hits", (layer, &coverage))?
                        .call_method0("__iter__")?
                        .unbind(),
                );
            }
            if let Some(idx) = next_item(self.hits.as_ref().unwrap().bind(py))? {
                check(&cancel)?;
                let shape = foreground
                    .getattr("layers")?
                    .get_item(layer)?
                    .get_item(idx)?
                    .call_method1("intersection", (&coverage,))?;
                let residual = shape.call_method1(
                    "difference",
                    (background.call_method1("crop", (layer, &shape))?,),
                )?;
                self.patches = Some(
                    super::topology_parts(py, residual)?
                        .call_method0("__iter__")?
                        .unbind(),
                );
                continue;
            }
            self.hits = None;
            if self.sign == 0 {
                self.sign = 1;
            } else {
                self.sign = 0;
                self.layer += 1;
            }
        }
    }
}
#[pyfunction]
pub fn reference_differences_iter(
    py: Python<'_>,
    this: Bound<'_, PyAny>,
    cancel: Option<Bound<'_, PyAny>>,
    exemplar_layers: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<ReferenceCursor>> {
    let sources = this
        .getattr("_vectors")?
        .try_iter()?
        .map(|v| v.map(Bound::unbind))
        .collect::<PyResult<_>>()?;
    Py::new(
        py,
        ReferenceCursor {
            context: this.unbind(),
            cancel: cancel.map(Bound::unbind),
            exemplar_layers: exemplar_layers.map(Bound::unbind),
            sources,
            source: 0,
            layers: vec![],
            layer: 0,
            sign: 0,
            hits: None,
            patches: None,
            emitted: pyo3::types::PySet::empty(py)?.unbind(),
            peer: None,
            initialized: false,
        },
    )
}

struct PeerStage {
    actual: Py<PyDict>,
    intended: Py<PyDict>,
    choices: Vec<(f64, Py<PyDict>)>,
    bounds: Py<PyAny>,
    instance: Py<PyAny>,
    layers: Py<PyAny>,
    layer: Option<Py<PyAny>>,
    sign: usize,
    patches: Option<Py<PyAny>>,
}
fn peer_setup(
    py: Python<'_>,
    this: &Bound<'_, PyAny>,
    cancel: &Option<Bound<'_, PyAny>>,
    external: Option<Bound<'_, PyAny>>,
    exemplars: &Bound<'_, PyDict>,
    cell: Bound<'_, PyAny>,
) -> PyResult<Option<PeerStage>> {
    check(cancel)?;
    let data = this.getattr("_data")?;
    let template = cell.getattr("template")?;
    let bounds = cell.getattr("bounds")?;
    let Some(record) = exemplars.get_item(&template)? else {
        exemplars.set_item(
            template,
            (
                &cell,
                crop_layers(py, external.as_ref().unwrap_or(&data), &bounds)?,
            ),
        )?;
        return Ok(None);
    };
    let actual = crop_layers(py, &data, &bounds)?;
    let exemplar = record.get_item(0)?;
    let pattern = record.get_item(1)?;
    if area(
        &exemplar
            .getattr("bounds")?
            .call_method1("intersection", (&bounds,))?,
    )? != 0.
    {
        return Ok(None);
    }
    let affine = py.import("shapely.affinity")?.getattr("affine_transform")?;
    let mut choices = vec![];
    for (name, transform) in orientations(py, exemplar.getattr("bounds")?, bounds.clone())? {
        let requested = cell.getattr("orientation")?;
        if requested.is_truthy()? && !requested.eq(&name)? {
            continue;
        }
        let intended = PyDict::new(py);
        for pair in pattern.call_method0("items")?.try_iter()? {
            let pair = pair?;
            intended.set_item(
                pair.get_item(0)?,
                affine.call1((pair.get_item(1)?, transform))?,
            )?;
        }
        if let Some(score) = context_iou(actual.as_any(), intended.as_any(), None)? {
            if score > 0.5 {
                choices.push((score, intended.unbind()));
            }
        }
    }
    if choices.is_empty() {
        return Ok(None);
    }
    choices.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let intended = choices[0].1.clone_ref(py);
    let layers = shared(actual.as_any(), intended.bind(py).as_any())?
        .call_method0("__iter__")?
        .unbind();
    Ok(Some(PeerStage {
        actual: actual.unbind(),
        intended,
        choices,
        bounds: bounds.unbind(),
        instance: cell.getattr("instance")?.unbind(),
        layers,
        layer: None,
        sign: 0,
        patches: None,
    }))
}
#[pyclass]
pub struct PeerCursor {
    context: Py<PyAny>,
    cancel: Option<Py<PyAny>>,
    external: Option<Py<PyAny>>,
    exemplars: Py<PyDict>,
    cells: Py<PyAny>,
    stage: Option<PeerStage>,
}
#[pymethods]
impl PeerCursor {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        loop {
            if let Some(stage) = self.stage.as_mut() {
                if stage.layer.is_none() {
                    let Some(layer) = next_item(stage.layers.bind(py))? else {
                        self.stage = None;
                        continue;
                    };
                    stage.layer = Some(layer.unbind());
                    stage.sign = 0;
                }
                let layer = stage.layer.as_ref().unwrap().bind(py);
                let sign = if stage.sign == 0 { "extra" } else { "missing" };
                let actual = stage.actual.bind(py);
                let intended = stage.intended.bind(py);
                if stage.patches.is_none() {
                    let a = actual.get_item(layer)?.unwrap();
                    let b = intended.get_item(layer)?.unwrap();
                    let (foreground, background) = if stage.sign == 0 { (a, b) } else { (b, a) };
                    stage.patches = Some(
                        super::topology_parts(
                            py,
                            foreground.call_method1("difference", (background,))?,
                        )?
                        .call_method0("__iter__")?
                        .unbind(),
                    );
                }
                while let Some(patch) = next_item(stage.patches.as_ref().unwrap().bind(py))? {
                    if patch
                        .call_method1("intersects", (stage.bounds.bind(py).getattr("boundary")?,))?
                        .is_truthy()?
                    {
                        continue;
                    }
                    let Some(similarity) =
                        context_iou(actual.as_any(), intended.as_any(), Some(patch.clone()))?
                    else {
                        continue;
                    };
                    if similarity < 0.8 {
                        continue;
                    }
                    let best_score = stage.choices[0].0;
                    let mut fills = vec![];
                    for (score, alternate) in &stage.choices {
                        if *score >= best_score - 0.01 {
                            fills.push(
                                area(
                                    &alternate
                                        .bind(py)
                                        .get_item(layer)?
                                        .unwrap()
                                        .call_method1("intersection", (&patch,))?,
                                )? / area(&patch)?,
                            );
                        }
                    }
                    let accepted = if stage.sign == 0 {
                        fills.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 0.25
                    } else {
                        fills.iter().copied().fold(f64::INFINITY, f64::min) >= 0.75
                    };
                    if accepted {
                        let context = self.context.bind(py);
                        let category = if layer.eq(context.getattr("_via_layer")?)? {
                            "via"
                        } else {
                            "metal"
                        };
                        let result = py
                            .import("contour.topology_evidence")?
                            .getattr("ReferenceDifference")?
                            .call1((
                                format!("{}_{}", sign, category),
                                layer,
                                &patch,
                                context
                                    .getattr("_data")?
                                    .call_method1("hits", (layer, &patch))?,
                                similarity,
                                stage.instance.bind(py),
                            ))?;
                        return Ok(Some(result.unbind()));
                    }
                }
                stage.patches = None;
                if stage.sign == 0 {
                    stage.sign = 1;
                } else {
                    stage.sign = 0;
                    stage.layer = None;
                }
                continue;
            }
            let Some(cell) = next_item(self.cells.bind(py))? else {
                return Ok(None);
            };
            let cancel = self.cancel.as_ref().map(|v| v.bind(py).clone());
            let external = self.external.as_ref().map(|v| v.bind(py).clone());
            self.stage = peer_setup(
                py,
                self.context.bind(py),
                &cancel,
                external,
                self.exemplars.bind(py),
                cell,
            )?;
        }
    }
}

#[pyfunction]
pub fn evidence_rotations() -> Vec<(String, (i64, i64, i64, i64))> {
    rotations()
}
#[pyfunction]
pub fn evidence_anchor_key<'py>(
    py: Python<'py>,
    layer: Bound<'py, PyAny>,
    shape: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    anchor_key(py, layer, &shape)
}
#[pyfunction]
pub fn evidence_match<'py>(
    py: Python<'py>,
    name: Bound<'py, PyAny>,
    source_type: &str,
    fill: f64,
    similarity: Option<f64>,
    wants: bool,
    orientation: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    matched(py, name, source_type, fill, similarity, wants, orientation)
}
