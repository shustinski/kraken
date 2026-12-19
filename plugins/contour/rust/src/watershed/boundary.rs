//! Shared edge polarity and conservative marker resampling.
use super::seeds::{axis_lines, prepare_regions, ridge_regions, vote, Regions};
use crate::metal::morphology;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

type Array<'py> = Bound<'py, PyAny>;

#[pyfunction]
fn boundary_relief<'py>(py: Python<'py>, image: &Array<'py>, sigma: f64) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let background = cv.call_method1("GaussianBlur", (image, (0, 0), sigma.max(0.5)))?;
    relief(py, image, &background)
}

fn relief<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    background: &Array<'py>,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", cv.getattr("CV_32F")?)?;
    cv.call_method("subtract", (image, background), Some(&kwargs))
}

#[pyfunction]
fn seal_walls<'py>(
    py: Python<'py>,
    ridge: &Array<'py>,
    trench: &Array<'py>,
    radius: i64,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let walls = cv.call_method1("bitwise_or", (ridge, trench))?;
    morphology(&cv, &walls, radius, "MORPH_CLOSE")
}

fn polarity<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    config: &Array<'py>,
    minimum: f64,
    background: Option<&Array<'py>>,
) -> PyResult<(Array<'py>, Array<'py>)> {
    let cv = py.import("cv2")?;
    let sigma = config
        .getattr("boundary_background_sigma")?
        .extract::<f64>()?
        .max(minimum);
    let limit = config.getattr("boundary_relief")?.extract::<f64>()?.max(1.);
    let relief = match background {
        Some(bg) if sigma == crate::metal::segmentation::PRESENCE_SIGMA => relief(py, image, bg)?,
        _ => boundary_relief(py, image, sigma)?,
    };
    let ridge = cv.call_method1("compare", (&relief, limit, cv.getattr("CMP_GE")?))?;
    let trench = cv.call_method1("compare", (&relief, -limit, cv.getattr("CMP_LE")?))?;
    Ok((ridge, trench))
}

#[pyfunction]
fn closed_boundary<'py>(
    py: Python<'py>,
    source: &Array<'py>,
    config: &Array<'py>,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let sigma = config
        .getattr("smoothing_sigma")?
        .extract::<f64>()?
        .max(0.1);
    let image = cv.call_method1("GaussianBlur", (source, (0, 0), sigma))?;
    let (ridge, trench) = polarity(py, &image, config, 0.5, None)?;
    if !cv.call_method1("countNonZero", (&ridge,))?.is_truthy()? {
        return Ok(ridge);
    }
    let wall = seal_walls(py, &ridge, &trench, 2)?;
    let filled = ridge_regions(py, &wall, &ridge, &trench, 4, 60, None, None)?;
    cv.call_method1("bitwise_or", (filled, ridge))
}

#[pyfunction]
pub(super) fn selective_recovery<'py>(
    py: Python<'py>,
    confirmed: &Array<'py>,
    seeds: &Array<'py>,
    config: &Array<'py>,
) -> PyResult<Array<'py>> {
    let prepared = prepare_recovery(py, seeds, config, None)?;
    recover(py, confirmed, &seeds.getattr("groove_seeds")?, prepared)
}

pub(super) struct Recovery<'py> {
    probe: i32,
    regions: Regions<'py>,
}

/// Only the final region vote needs the watershed result.
pub(super) fn prepare_recovery<'py>(
    py: Python<'py>,
    seeds: &Array<'py>,
    config: &Array<'py>,
    background: Option<&Array<'py>>,
) -> PyResult<Option<Recovery<'py>>> {
    let cv = py.import("cv2")?;
    let probe = config.getattr("rim_probe_px")?.extract::<i32>()?.max(1);
    let (ridge, trench) = polarity(py, &seeds.getattr("smoothed")?, config, 2., background)?;
    let length = 4 * i64::from(probe) + 7;
    let ridge = axis_lines(py, &ridge, length)?;
    let trench = axis_lines(py, &trench, length)?;
    for edge in [&ridge, &trench] {
        if !cv.call_method1("countNonZero", (edge,))?.is_truthy()? {
            return Ok(None);
        }
    }
    let wall = seal_walls(py, &ridge, &trench, i64::from((probe / 2).max(2)))?;
    Ok(
        prepare_regions(py, &wall, &ridge, &trench, (probe - 2).max(2))?
            .map(|regions| Recovery { probe, regions }),
    )
}

pub(super) fn recover<'py>(
    py: Python<'py>,
    confirmed: &Array<'py>,
    groove: &Array<'py>,
    edges: Option<Recovery<'py>>,
) -> PyResult<Array<'py>> {
    let Some(Recovery { probe, regions }) = edges else {
        return Ok(confirmed.clone());
    };
    for mask in [confirmed, groove] {
        if !mask
            .getattr("shape")?
            .eq(regions.labels.getattr("shape")?)?
        {
            return Err(PyValueError::new_err("Boundary dimensions differ"));
        }
    }
    let fraction = (0.01 * confirmed.getattr("size")?.extract::<f64>()?).round_ties_even() as usize;
    let area = fraction.max(60).max((2 * probe as usize).saturating_pow(2));
    vote(py, regions, area, Some(confirmed), Some(groove))
}

fn resize<'py>(
    cv: &Bound<'py, PyModule>,
    image: &Array<'py>,
    size: (usize, usize),
    method: &str,
) -> PyResult<Array<'py>> {
    let kwargs = PyDict::new(cv.py());
    kwargs.set_item("interpolation", cv.getattr(method)?)?;
    cv.call_method("resize", (image, size), Some(&kwargs))
}

fn marker<'py>(
    cv: &Bound<'py, PyModule>,
    mask: &Array<'py>,
    size: Option<(usize, usize)>,
) -> PyResult<Array<'py>> {
    let np = cv.py().import("numpy")?;
    let values = np.call_method1("greater", (mask, 0))?;
    if let Some(size) = size {
        // INTER_AREA on float coverage retains even one-pixel hard evidence.
        let coverage = resize(
            cv,
            &values.call_method1("astype", (np.getattr("float32")?,))?,
            size,
            "INTER_AREA",
        )?;
        return cv.call_method1("compare", (coverage, 0., cv.getattr("CMP_GT")?));
    }
    values
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))
}

#[pyfunction]
fn working_image<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    seeds: &Array<'py>,
    limit: usize,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let cv = py.import("cv2")?;
    let (h, w) = image.getattr("shape")?.extract::<(usize, usize)>()?;
    let core = seeds.getattr("core_seeds")?;
    let groove = seeds.getattr("groove_seeds")?;
    if limit == 0 || !core.getattr("shape")?.eq((h, w))? || !groove.getattr("shape")?.eq((h, w))? {
        return Err(PyValueError::new_err(
            "Invalid marker dimensions or solver limit",
        ));
    }
    let size = if w.max(h) > limit {
        let scale = limit as f64 / w.max(h) as f64;
        let side = |n: usize| (n as f64 * scale).round_ties_even().max(1.) as usize;
        Some((side(w), side(h)))
    } else {
        None
    };
    let working = match size {
        Some(s) => resize(&cv, image, s, "INTER_AREA")?,
        None => image.clone(),
    };
    let foreground = marker(&cv, &core, size)?;
    let background = marker(&cv, &groove, size)?;
    foreground.set_item(background.call_method1("__gt__", (0,))?, 0)?;
    Ok((working, foreground, background))
}

#[pyfunction]
fn restore_seeds<'py>(
    py: Python<'py>,
    mask: &Array<'py>,
    seeds: &Array<'py>,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let core = seeds.getattr("core_seeds")?;
    let groove = seeds.getattr("groove_seeds")?;
    let (h, w) = core.getattr("shape")?.extract::<(usize, usize)>()?;
    let coarse = if mask.getattr("shape")?.eq((h, w))? {
        mask.clone()
    } else {
        resize(&cv, mask, (w, h), "INTER_NEAREST")?
    };
    // Never write through to a solver's input, even if it returned that input.
    let restored = marker(&cv, &coarse, None)?;
    restored.set_item(core.call_method1("__gt__", (0,))?, 255)?;
    restored.set_item(groove.call_method1("__gt__", (0,))?, 0)?;
    Ok(restored)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boundary_relief, m)?)?;
    m.add_function(wrap_pyfunction!(seal_walls, m)?)?;
    m.add_function(wrap_pyfunction!(closed_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(selective_recovery, m)?)?;
    m.add_function(wrap_pyfunction!(working_image, m)?)?;
    m.add_function(wrap_pyfunction!(restore_seeds, m)?)
}
