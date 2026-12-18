use super::{cast, i32_array, zeros};
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyDict, PySlice},
};
use std::collections::{BTreeSet, HashMap, HashSet};
fn ones<'py>(py: Python<'py>, n: i32) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", np.getattr("uint8")?)?;
    np.call_method("ones", ((n, n),), Some(&kw))
}
fn binary<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    py.import("contour.utils")?
        .call_method1("ensure_binary_mask", (a,))
}
#[pyfunction]
pub(super) fn structural_basins<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    minarea: f64,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let radius = radius.max(1.);
    let rim = e.getattr("rim_response")?;
    let limit = np
        .call_method1("percentile", (&rim, 85.))?
        .extract::<f64>()?
        .max(1e-4);
    let walls = cast(
        &np,
        &np.call_method1(
            "where",
            (np.call_method1("greater_equal", (&rim, limit))?, 255, 0),
        )?,
        "uint8",
    )?;
    let walls = cv.call_method1("dilate", (walls, ones(py, 5)?))?;
    let space = cast(
        &np,
        &np.call_method1("where", (np.call_method1("greater", (&walls, 0))?, 0, 255))?,
        "uint8",
    )?;
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 4)?;
    let result = cv.call_method("connectedComponentsWithStats", (&space,), Some(&kw))?;
    let count = result.get_item(0)?.extract::<usize>()?;
    let labels = result.get_item(1)?;
    let stats = result.get_item(2)?;
    if count <= 1 {
        return zeros(py, &space, "int32");
    }
    let column = |i: i32| -> PyResult<Bound<'py, PyAny>> {
        cast(
            &np,
            &stats.get_item((PySlice::new(py, 0, isize::MAX, 1), i))?,
            "float64",
        )
    };
    let areas = column(4)?;
    let widths = column(2)?;
    let heights = column(3)?;
    let perimeter = np.call_method1(
        "maximum",
        (
            np.call_method1(
                "multiply",
                (2., np.call_method1("add", (&widths, &heights))?),
            )?,
            1.,
        ),
    )?;
    let dilated = cv.call_method1("dilate", (&walls, ones(py, 3)?))?;
    let flat = labels.call_method0("ravel")?;
    let kw = PyDict::new(py);
    kw.set_item("minlength", count)?;
    kw.set_item(
        "weights",
        cast(
            &np,
            &np.call_method1("greater", (dilated, 0))?
                .call_method0("ravel")?,
            "float64",
        )?,
    )?;
    let contact = np.call_method("bincount", (&flat,), Some(&kw))?;
    let magnitude = e.getattr("magnitude")?;
    kw.set_item(
        "weights",
        cast(&np, &magnitude, "float64")?.call_method0("ravel")?,
    )?;
    let gradient = np.call_method("bincount", (&flat,), Some(&kw))?;
    kw.del_item("weights")?;
    let counts = cast(
        &np,
        &np.call_method("bincount", (&flat,), Some(&kw))?,
        "float64",
    )?;
    let gradient = np.call_method1(
        "divide",
        (gradient, np.call_method1("maximum", (counts, 1.))?),
    )?;
    let limit = np
        .call_method1("percentile", (&magnitude, 60.))?
        .extract::<f64>()?
        .max(8.);
    let mut keep = np.call_method1(
        "greater_equal",
        (&areas, minarea.max(16. * radius * radius)),
    )?;
    for condition in [
        np.call_method1(
            "less_equal",
            (areas, 0.45 * space.getattr("size")?.extract::<f64>()?),
        )?,
        np.call_method1(
            "greater_equal",
            (contact, np.call_method1("multiply", (0.55, perimeter))?),
        )?,
        np.call_method1(
            "greater_equal",
            (np.call_method1("minimum", (widths, heights))?, 2. * radius),
        )?,
        np.call_method1("less_equal", (gradient, limit))?,
    ] {
        keep = np.call_method1("logical_and", (keep, condition))?;
    }
    keep.set_item(0, false)?;
    cast(
        &np,
        &np.call_method1("where", (keep.get_item(&labels)?, &labels, 0))?,
        "int32",
    )
}
#[pyfunction]
pub(super) fn structural_parallel_basin(
    py: Python<'_>,
    basin: &Bound<'_, PyAny>,
    ridges: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let interior = np.call_method1(
        "greater",
        (
            cv.call_method1("erode", (cast(&np, basin, "uint8")?, ones(py, 7)?))?,
            0,
        ),
    )?;
    if !np.call_method1("any", (&interior,))?.is_truthy()?
        || !np.call_method1("any", (ridges,))?.is_truthy()?
    {
        return Ok(false);
    }
    let max = ridges.call_method0("max")?.extract::<usize>()?;
    let kw = PyDict::new(py);
    kw.set_item("minlength", max + 1)?;
    let total = np.call_method("bincount", (ridges.call_method0("ravel")?,), Some(&kw))?;
    let inside = np.call_method(
        "bincount",
        (ridges.get_item(interior)?.call_method0("ravel")?,),
        Some(&kw),
    )?;
    let sl = PySlice::new(py, 1, isize::MAX, 1);
    let condition = np.call_method1(
        "logical_and",
        (
            np.call_method1(
                "greater_equal",
                (
                    np.call_method1("multiply", (inside.get_item(&sl)?, 2))?,
                    total.get_item(&sl)?,
                ),
            )?,
            np.call_method1("greater", (inside.get_item(&sl)?, 0))?,
        ),
    )?;
    Ok(np
        .call_method1("count_nonzero", (condition,))?
        .extract::<usize>()?
        >= 2)
}
#[pyfunction]
fn structural_erode<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    radius: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let mask = binary(py, mask)?;
    if radius <= 0 {
        return Ok(mask);
    }
    let cv = py.import("cv2")?;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (
            cv.getattr("MORPH_ELLIPSE")?,
            (2 * radius + 1, 2 * radius + 1),
        ),
    )?;
    cv.call_method1("erode", (mask, kernel))
}
#[pyfunction]
fn structural_wide_cores<'py>(
    py: Python<'py>,
    cores: &Bound<'py, PyAny>,
    radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let cores = binary(py, cores)?;
    if !np.call_method1("any", (&cores,))?.is_truthy()? {
        return Ok(cores);
    }
    let distance = cv.call_method1(
        "distanceTransform",
        (
            cast(&np, &np.call_method1("greater", (&cores, 0))?, "uint8")?,
            cv.getattr("DIST_L2")?,
            3,
        ),
    )?;
    let wide = cast(
        &np,
        &np.call_method1(
            "where",
            (
                np.call_method1("greater_equal", (distance, radius))?,
                255,
                0,
            ),
        )?,
        "uint8",
    )?;
    if np.call_method1("any", (&wide,))?.is_truthy()? {
        Ok(wide)
    } else {
        structural_erode(py, &cores, radius.round_ties_even().max(1.) as i64)
    }
}
#[pyfunction]
pub(super) fn structural_wide_markers<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    cores: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let radius = c.getattr("wide_interior_radius")?.extract::<f64>()?.max(1.);
    let minarea = c.getattr("min_marker_area")?.extract::<f64>()?;
    let fromcores = structural_wide_cores(py, cores, radius)?;
    let labels = structural_basins(py, features, minarea, radius)?;
    let enclosed = cast(
        &np,
        &np.call_method1("where", (np.call_method1("greater", (labels, 0))?, 255, 0))?,
        "uint8",
    )?;
    let enclosed = structural_erode(py, &enclosed, 1)?;
    let enclosed = super::markers::structural_filter_components(
        py,
        &enclosed,
        minarea.max(radius * radius) as i64,
        c.getattr("min_marker_length")?.extract()?,
    )?;
    cv.call_method1("bitwise_or", (fromcores, enclosed))
}
#[pyfunction]
pub(super) fn structural_combine_logical<'py>(
    py: Python<'py>,
    ridges: &Bound<'py, PyAny>,
    wide: &Bound<'py, PyAny>,
    e: Option<&Bound<'py, PyAny>>,
    separator: bool,
) -> PyResult<(Bound<'py, PyAny>, usize, usize)> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    if !np.call_method1("any", (ridges,))?.is_truthy()? {
        return Ok((super::consolidation::structural_compact(py, wide)?, 0, 0));
    }
    if !np.call_method1("any", (wide,))?.is_truthy()? {
        return Ok((super::consolidation::structural_compact(py, ridges)?, 0, 0));
    }
    let rc = np.call_method1("ascontiguousarray", (ridges,))?;
    let wc = np.call_method1("ascontiguousarray", (wide,))?;
    let rb = PyBuffer::<i32>::get(&rc)?;
    let wb = PyBuffer::<i32>::get(&wc)?;
    let r = rb.to_vec(py)?;
    let w = wb.to_vec(py)?;
    if r.len() != w.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Marker shapes must match",
        ));
    }
    let eroded = cv.call_method1(
        "erode",
        (
            cast(&np, &np.call_method1("greater", (wide, 0))?, "uint8")?,
            ones(py, 5)?,
        ),
    )?;
    let eb = PyBuffer::<u8>::get(&eroded)?;
    let er = eb.to_vec(py)?;
    let mut pairs = HashSet::new();
    for i in 0..r.len() {
        if r[i] > 0 && er[i] > 0 {
            pairs.insert((w[i], r[i]));
        }
    }
    let mut hits: HashMap<i32, usize> = HashMap::new();
    for (w, _) in pairs {
        *hits.entry(w).or_default() += 1;
    }
    let ids: BTreeSet<i32> = w.iter().copied().filter(|v| *v > 0).collect();
    let mut keep: HashSet<i32> = ids
        .iter()
        .copied()
        .filter(|id| separator || hits.get(id).copied().unwrap_or(0) <= 1)
        .collect();
    let (mut kept_multi, mut dropped) = (0, 0);
    if separator {
        if let Some(e) = e {
            let bands = py.import("contour.vision.metal_recovery.conductor_bands")?;
            let evidence = bands.call_method1("evidence_from_consolidation", (e,))?;
            for &id in &ids {
                if hits.get(&id).copied().unwrap_or(0) <= 1 {
                    continue;
                }
                let region = np.call_method1("equal", (wide, id))?;
                if bands
                    .call_method1("region_has_internal_separator", (region, &evidence))?
                    .is_truthy()?
                {
                    keep.remove(&id);
                    dropped += 1;
                } else {
                    kept_multi += 1;
                }
            }
        }
    }
    let mut next = 1i32;
    let mut mapping = HashMap::new();
    for id in ids {
        if keep.contains(&id) {
            mapping.insert(id, next);
            next += 1;
        }
    }
    let mut combined: Vec<i32> = w.iter().map(|id| *mapping.get(id).unwrap_or(&0)).collect();
    let shape = wide.getattr("shape")?;
    let array = i32_array(py, &combined, None)?.call_method1("reshape", (&shape,))?;
    let blocked = cv.call_method1(
        "dilate",
        (
            cast(&np, &np.call_method1("greater", (&array, 0))?, "uint8")?,
            ones(py, 3)?,
        ),
    )?;
    let bb = PyBuffer::<u8>::get(&blocked)?;
    let b = bb.to_vec(py)?;
    let remaining: BTreeSet<i32> = r
        .iter()
        .enumerate()
        .filter(|(i, id)| **id > 0 && b[*i] == 0)
        .map(|(_, id)| *id)
        .collect();
    mapping.clear();
    for id in remaining {
        mapping.insert(id, next);
        next += 1;
    }
    for i in 0..combined.len() {
        if r[i] > 0 && b[i] == 0 {
            combined[i] = mapping[&r[i]];
        }
    }
    Ok((
        i32_array(py, &combined, None)?.call_method1("reshape", (shape,))?,
        kept_multi,
        dropped,
    ))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(structural_substrate, m)?)?;
    m.add_function(wrap_pyfunction!(structural_valleys, m)?)?;
    m.add_function(wrap_pyfunction!(structural_background, m)?)?;
    m.add_function(wrap_pyfunction!(structural_combine_foreground, m)?)?;

    m.add_function(wrap_pyfunction!(structural_basins, m)?)?;
    m.add_function(wrap_pyfunction!(structural_parallel_basin, m)?)?;
    m.add_function(wrap_pyfunction!(structural_erode, m)?)?;
    m.add_function(wrap_pyfunction!(structural_wide_cores, m)?)?;
    m.add_function(wrap_pyfunction!(structural_wide_markers, m)?)?;
    m.add_function(wrap_pyfunction!(structural_combine_logical, m)?)?;
    Ok(())
}
#[pyfunction]
pub(super) fn structural_substrate<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    foreground: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let intensity = cast(&np, &features.getattr("denoised")?, "float32")?;
    let dark = np.call_method1(
        "less_equal",
        (
            &intensity,
            np.call_method1("percentile", (&intensity, 30.))?
                .extract::<f64>()?,
        ),
    )?;
    let magnitude = features.getattr("magnitude")?;
    let calm = np.call_method1(
        "less_equal",
        (
            &magnitude,
            np.call_method1("percentile", (&magnitude, 35.))?
                .extract::<f64>()?,
        ),
    )?;
    let far = np.call_method1(
        "equal",
        (
            cv.call_method1("dilate", (binary(py, foreground)?, ones(py, 21)?))?,
            0,
        ),
    )?;
    let keep = np.call_method1(
        "logical_and",
        (np.call_method1("logical_and", (dark, calm))?, far),
    )?;
    let seeds = cast(&np, &np.call_method1("where", (keep, 255, 0))?, "uint8")?;
    super::markers::structural_filter_components(py, &seeds, 32, 8)
}
#[pyfunction]
fn structural_valleys<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    ridges: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let ridges = binary(py, ridges)?;
    if !np.call_method1("any", (&ridges,))?.is_truthy()? {
        return zeros(py, &ridges, "uint8");
    }
    let distance = cv.call_method1(
        "distanceTransform",
        (
            cv.call_method1("bitwise_not", (ridges,))?,
            cv.getattr("DIST_L2")?,
            3,
        ),
    )?;
    let mut local = np.call_method1(
        "greater_equal",
        (
            &distance,
            super::markers::structural_shift(py, &distance, 1, 0)?,
        ),
    )?;
    for (dx, dy) in [(-1, 0), (0, 1), (0, -1)] {
        local = np.call_method1(
            "logical_and",
            (
                local,
                np.call_method1(
                    "greater_equal",
                    (
                        &distance,
                        super::markers::structural_shift(py, &distance, dx, dy)?,
                    ),
                )?,
            ),
        )?;
    }
    for condition in [
        np.call_method1("greater_equal", (&distance, 1.))?,
        np.call_method1(
            "less_equal",
            (
                &distance,
                (c.getattr("wide_interior_radius")?.extract::<f64>()? * 2.).max(2.),
            ),
        )?,
        np.call_method1(
            "less_equal",
            (
                features.getattr("ridge_confidence")?,
                c.getattr("min_ridge_confidence")?.extract::<f64>()?,
            ),
        )?,
        np.call_method1(
            "less_equal",
            (
                cast(&np, &features.getattr("denoised")?, "float32")?,
                np.call_method1("percentile", (features.getattr("denoised")?, 30.))?
                    .extract::<f64>()?,
            ),
        )?,
    ] {
        local = np.call_method1("logical_and", (local, condition))?;
    }
    let valleys = cast(&np, &np.call_method1("where", (local, 255, 0))?, "uint8")?;
    super::markers::structural_filter_components(
        py,
        &valleys,
        (c.getattr("min_marker_area")?
            .extract::<i64>()?
            .div_euclid(2))
        .max(2),
        (c.getattr("min_marker_length")?
            .extract::<i64>()?
            .div_euclid(2))
        .max(3),
    )
}
#[pyfunction]
pub(super) fn structural_background<'py>(
    py: Python<'py>,
    features: &Bound<'py, PyAny>,
    ridges: &Bound<'py, PyAny>,
    foreground: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let valleys = structural_valleys(py, features, ridges, c)?;
    let substrate = structural_substrate(py, features, foreground)?;
    let background = cv.call_method1("bitwise_or", (valleys, substrate))?;
    let blocked = cv.call_method1("dilate", (binary(py, foreground)?, ones(py, 3)?))?;
    background.set_item(np.call_method1("greater", (blocked, 0))?, 0)?;
    binary(py, &background)
}
#[pyfunction]
pub(super) fn structural_combine_foreground<'py>(
    py: Python<'py>,
    ridges: &Bound<'py, PyAny>,
    wide: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let ridges = binary(py, ridges)?;
    let wide = binary(py, wide)?;
    if !np.call_method1("any", (&ridges,))?.is_truthy()? {
        return Ok(wide);
    }
    if !np.call_method1("any", (&wide,))?.is_truthy()? {
        return Ok(ridges);
    }
    let kw = PyDict::new(py);
    kw.set_item("connectivity", 8)?;
    let rc = cv.call_method(
        "connectedComponents",
        (cast(
            &np,
            &np.call_method1("greater", (&ridges, 0))?,
            "uint8",
        )?,),
        Some(&kw),
    )?;
    let wc = cv.call_method(
        "connectedComponents",
        (cast(
            &np,
            &np.call_method1("greater", (&wide, 0))?,
            "uint8",
        )?,),
        Some(&kw),
    )?;
    let rn = rc.get_item(0)?.extract::<i64>()?;
    let wn = wc.get_item(0)?.extract::<usize>()?;
    let rl = rc.get_item(1)?;
    let wl = wc.get_item(1)?;
    let interior = np.call_method1(
        "logical_and",
        (
            np.call_method1("greater", (&rl, 0))?,
            np.call_method1("greater", (&wl, 0))?,
        ),
    )?;
    let counts = if np.call_method1("any", (&interior,))?.is_truthy()? {
        let encoded = np.call_method1(
            "add",
            (
                np.call_method1("multiply", (cast(&np, &wl, "int64")?, rn))?,
                cast(&np, &rl, "int64")?,
            ),
        )?;
        let pairs = np.call_method1("unique", (encoded.get_item(interior)?,))?;
        let ids = cast(&np, &np.call_method1("floor_divide", (pairs, rn))?, "int32")?;
        let kw = PyDict::new(py);
        kw.set_item("minlength", wn)?;
        np.call_method("bincount", (ids,), Some(&kw))?
    } else {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("int32")?)?;
        np.call_method("zeros", (wn,), Some(&kw))?
    };
    let keep = np.call_method1("less_equal", (counts, 1))?;
    keep.set_item(0, false)?;
    let kept = cast(
        &np,
        &np.call_method1("where", (keep.get_item(wl)?, 255, 0))?,
        "uint8",
    )?;
    let kept = super::markers::structural_fill_holes(py, &kept, 64)?;
    let blocked = cv.call_method1(
        "dilate",
        (
            cast(&np, &np.call_method1("greater", (&kept, 0))?, "uint8")?,
            ones(py, 3)?,
        ),
    )?;
    let remainder = ridges.call_method0("copy")?;
    remainder.set_item(np.call_method1("greater", (blocked, 0))?, 0)?;
    cv.call_method1("bitwise_or", (kept, remainder))
}
