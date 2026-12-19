type ConnectedComponents<'py> = (i64, Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
type LinkedFragments<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyTuple>,
    Bound<'py, PyTuple>,
    Bound<'py, PyDict>,
);
pub(super) type ConsolidationOptions = (bool, bool, bool, bool, bool, i64, f64);
type BasinLimits = (f64, f64);
use super::{cast, zeros};
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::collections::{HashMap, HashSet};
#[pyfunction]
fn structural_connected<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
) -> PyResult<ConnectedComponents<'py>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let binary = py
        .import("contour.utils")?
        .call_method1("ensure_binary_mask", (mask,))?;
    if !np.call_method1("any", (&binary,))?.is_truthy()? {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("int32")?)?;
        let stats = np.call_method("zeros", ((1, 5),), Some(&kw))?;
        kw.set_item("dtype", np.getattr("float64")?)?;
        return Ok((
            0,
            zeros(py, &binary, "int32")?,
            stats,
            np.call_method("zeros", ((1, 2),), Some(&kw))?,
        ));
    }
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let r = cv.call_method("connectedComponentsWithStats", (binary,), Some(&kw))?;
    Ok((
        r.get_item(0)?.extract::<i64>()? - 1,
        cast(&np, &r.get_item(1)?, "int32")?,
        r.get_item(2)?,
        r.get_item(3)?,
    ))
}
#[pyfunction]
fn structural_positive_count(py: Python<'_>, labels: &Bound<'_, PyAny>) -> PyResult<usize> {
    let np = py.import("numpy")?;
    let ids = np.call_method1("unique", (labels,))?;
    np.call_method1("count_nonzero", (np.call_method1("greater", (ids, 0))?,))?
        .extract()
}
#[pyfunction]
fn structural_link_fragments<'py>(
    py: Python<'py>,
    labels: &Bound<'py, PyAny>,
    count: i64,
    stats: &Bound<'py, PyAny>,
    centroids: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    aware: bool,
) -> PyResult<LinkedFragments<'py>> {
    let np = py.import("numpy")?;
    let fragments =
        super::endpoints::structural_extract_fragments(py, labels, count, stats, centroids, e)?;
    let mut points = Vec::new();
    for f in fragments.iter() {
        for endpoint in f.getattr("endpoints")?.try_iter()? {
            points.push(endpoint?);
        }
    }
    let endpoints = PyTuple::new(py, points)?;
    if endpoints.len() < 2 {
        return Ok((
            labels.call_method0("copy")?,
            PyTuple::empty(py),
            PyTuple::empty(py),
            PyDict::new(py),
        ));
    }
    let veto = np
        .call_method1("percentile", (e.getattr("persistent_edge")?, 80.))?
        .extract::<f64>()?
        .max(1e-3);
    let scored =
        super::endpoints::structural_endpoint_pairs(py, endpoints.as_any(), e, veto, aware)?;
    let scored = PyTuple::new(py, scored)?;
    let (accepted, rejected, reasons) =
        super::consolidation::structural_mutual(py, scored.as_any())?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("int32")?)?;
    let parent = np.call_method("arange", (count + 1,), Some(&kw))?;
    for link in accepted.iter() {
        super::consolidation::structural_union(
            py,
            &parent,
            link.getattr("fragment_a")?.extract()?,
            link.getattr("fragment_b")?.extract()?,
        )?;
    }
    let logical = super::consolidation::structural_remap(py, labels, &parent)?;
    Ok((logical, accepted, rejected, reasons))
}
#[pyfunction]
fn structural_local_wide(
    py: Python<'_>,
    count: i64,
    stats: &Bound<'_, PyAny>,
    centroids: &Bound<'_, PyAny>,
    parent: &Bound<'_, PyAny>,
    basins: &Bound<'_, PyAny>,
    e: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let np = py.import("numpy")?;
    let mut unassigned = Vec::new();
    let mut positions = HashMap::new();
    let mut buckets: HashMap<(i64, i64), Vec<i64>> = HashMap::new();
    for id in 1..=count {
        if basins.get_item(id)?.extract::<i64>()? > 0 {
            continue;
        }
        unassigned.push(id);
        let x = centroids.get_item((id, 0))?.extract::<f64>()?;
        let y = centroids.get_item((id, 1))?.extract::<f64>()?;
        positions.insert(id, (x, y));
        buckets
            .entry(((x / 8.).floor() as i64, (y / 8.).floor() as i64))
            .or_default()
            .push(id);
    }
    if unassigned.len() < 2 {
        return Ok(0);
    }
    let veto = np
        .call_method1("percentile", (e.getattr("persistent_edge")?, 70.))?
        .extract::<f64>()?
        .max(1e-3);
    let mut seen = HashSet::new();
    let mut unions = 0;
    for id in unassigned {
        let (x, y) = positions[&id];
        let radius = 0.5
            * stats
                .get_item((id, 2))?
                .extract::<f64>()?
                .max(stats.get_item((id, 3))?.extract::<f64>()?);
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(neighbors) =
                    buckets.get(&((x / 8.).floor() as i64 + dx, (y / 8.).floor() as i64 + dy))
                {
                    for &other in neighbors {
                        if other <= id || !seen.insert((id, other)) {
                            continue;
                        }
                        if super::consolidation::structural_find(py, parent, id as usize)?
                            == super::consolidation::structural_find(py, parent, other as usize)?
                        {
                            continue;
                        }
                        let (ox, oy) = positions[&other];
                        let distance = np
                            .call_method1("hypot", (ox - x, oy - y))?
                            .extract::<f64>()?;
                        let oradius = 0.5
                            * stats
                                .get_item((other, 2))?
                                .extract::<f64>()?
                                .max(stats.get_item((other, 3))?.extract::<f64>()?);
                        if distance > 8f64.min(0.9 * (radius + oradius) + 3.) {
                            continue;
                        }
                        let sample = super::endpoints::structural_corridor(
                            py, y as i64, x as i64, oy as i64, ox as i64, e,
                        )?;
                        let interior = sample.getattr("interior")?;
                        if !np.call_method1("any", (&interior,))?.is_truthy()? {
                            continue;
                        }
                        if np
                            .call_method1("max", (sample.getattr("edge")?.get_item(interior)?,))?
                            .extract::<f64>()?
                            >= veto
                        {
                            continue;
                        }
                        super::consolidation::structural_union(
                            py,
                            parent,
                            id as usize,
                            other as usize,
                        )?;
                        unions += 1;
                    }
                }
            }
        }
    }
    Ok(unions)
}
#[pyfunction]
fn structural_consolidate_wide<'py>(
    labels: &Bound<'py, PyAny>,
    count: i64,
    stats: &Bound<'py, PyAny>,
    centroids: &Bound<'py, PyAny>,
    ridges: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    limits: BasinLimits,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let py = labels.py();
    let (minarea, radius) = limits;
    let np = py.import("numpy")?;
    let basins = super::wide::structural_basins(py, e, minarea, radius)?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("int32")?)?;
    let parent = np.call_method("arange", (count + 1,), Some(&kw))?;
    let assignments = super::structural_majority_labels(py, labels, count as usize, &basins)?;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_indices = HashMap::new();
    let mut blocked = HashMap::new();
    for id in 1..=count {
        let basin = assignments.get_item(id)?.extract::<i64>()?;
        if basin <= 0 {
            continue;
        }
        let denied = if let Some(&b) = blocked.get(&basin) {
            b
        } else {
            let b = super::wide::structural_parallel_basin(
                py,
                &np.call_method1("equal", (&basins, basin))?,
                ridges,
            )?;
            blocked.insert(basin, b);
            b
        };
        if denied {
            continue;
        }
        let index = if let Some(&i) = group_indices.get(&basin) {
            i
        } else {
            let i = groups.len();
            groups.push(Vec::new());
            group_indices.insert(basin, i);
            i
        };
        groups[index].push(id as usize);
    }
    let mut unions = 0;
    for group in groups {
        if group.len() < 2 {
            continue;
        }
        let root = group[0];
        for &other in &group[1..] {
            if super::consolidation::structural_find(py, &parent, root)?
                != super::consolidation::structural_find(py, &parent, other)?
            {
                super::consolidation::structural_union(py, &parent, root, other)?;
                unions += 1;
            }
        }
    }
    unions += structural_local_wide(py, count, stats, centroids, &parent, &assignments, e)?;
    Ok((
        super::consolidation::structural_remap(py, labels, &parent)?,
        unions,
    ))
}
#[pyfunction]
pub(super) fn structural_consolidate<'py>(
    py: Python<'py>,
    ridge_mask: &Bound<'py, PyAny>,
    wide_mask: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    options: ConsolidationOptions,
) -> PyResult<Bound<'py, PyAny>> {
    let (link_ridge, link_wide, group_bands, aware, separator, minarea, radius) = options;
    let np = py.import("numpy")?;
    let defs = py.import("contour.vision.metal_recovery.marker_consolidation_parts.ridge_link")?;
    let render =
        py.import("contour.vision.metal_recovery.marker_consolidation_parts.render_debug")?;
    let (rc, rr, rs, rcs) = structural_connected(py, ridge_mask)?;
    let (wc, wr, ws, wcs) = structural_connected(py, wide_mask)?;
    let (mut rl, accepted, rejected, reasons) = if link_ridge && rc > 0 {
        structural_link_fragments(py, &rr, rc, &rs, &rcs, e, aware)?
    } else {
        (
            rr.call_method0("copy")?,
            PyTuple::empty(py),
            PyTuple::empty(py),
            PyDict::new(py),
        )
    };
    let mut band_debug = render.call_method1("_empty_band_images", (rr.getattr("shape")?,))?;
    let (mut band_count, mut accepted_bands) = (0usize, 0usize);
    if group_bands && np.call_method1("any", (&rl,))?.is_truthy()? {
        let bands = py.import("contour.vision.metal_recovery.conductor_bands")?;
        let evidence = bands.call_method1("evidence_from_consolidation", (e,))?;
        let result = bands.call_method1("group_ridges_by_conductor_band", (&rl, evidence))?;
        rl = result.get_item(0)?;
        let stats = result.get_item(1)?;
        band_count = stats.getattr("band_count")?.extract()?;
        accepted_bands = stats.getattr("accepted_band_groups")?.extract()?;
        band_debug = result.get_item(2)?;
    }
    let (wl, unions) = if link_wide && wc > 0 {
        structural_consolidate_wide(&wr, wc, &ws, &wcs, &rr, e, (minarea as f64, radius))?
    } else {
        (wr.call_method0("copy")?, 0)
    };
    let (combined, kept, dropped) =
        super::wide::structural_combine_logical(py, &rl, &wl, Some(e), separator)?;
    let kw = PyDict::new(py);
    for (k, v) in [
        ("raw_ridge_count", rc as usize),
        ("logical_ridge_count", structural_positive_count(py, &rl)?),
        ("accepted_ridge_links", accepted.len()),
        ("rejected_ridge_links", rejected.len()),
        ("raw_wide_count", wc as usize),
        ("logical_wide_count", structural_positive_count(py, &wl)?),
        ("wide_unions", unions),
        (
            "combined_logical_count",
            structural_positive_count(py, &combined)?,
        ),
        ("band_count", band_count),
        ("accepted_band_groups", accepted_bands),
        ("wide_kept_with_multi_ridge", kept),
        ("wide_dropped_for_separator", dropped),
    ] {
        kw.set_item(k, v)?;
    }
    kw.set_item("rejection_reasons", reasons)?;
    let stats = defs
        .getattr("MarkerConsolidationStats")?
        .call((), Some(&kw))?;
    let kw = PyDict::new(py);
    for (k, v) in [
        ("ridge_raw", &rr),
        ("ridge_logical", &rl),
        ("wide_raw", &wr),
        ("wide_logical", &wl),
        ("combined", &combined),
    ] {
        kw.set_item(k, v)?;
    }
    kw.set_item("accepted", &accepted)?;
    kw.set_item("rejected", &rejected)?;
    let debug = render.call_method("_render_debug", (e.getattr("intensity")?,), Some(&kw))?;
    debug.call_method1("update", (band_debug,))?;
    defs.getattr("MarkerConsolidationResult")?
        .call1((rr, rl, wr, wl, combined, accepted, rejected, stats, debug))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_connected, m)?)?;
    m.add_function(wrap_pyfunction!(structural_positive_count, m)?)?;
    m.add_function(wrap_pyfunction!(structural_link_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(structural_local_wide, m)?)?;
    m.add_function(wrap_pyfunction!(structural_consolidate_wide, m)?)?;
    m.add_function(wrap_pyfunction!(structural_consolidate, m)?)?;
    Ok(())
}
