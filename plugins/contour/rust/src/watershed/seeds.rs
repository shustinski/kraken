use super::{
    components::{rim_seeds, thin_components},
    contiguous, output,
    overlap::Permit,
    pixels, valley_support, weak_core,
};
use crate::metal::morphology;
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*, types::PyDict};

#[pyfunction]
fn robust_span(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<f64> {
    let np = py.import("numpy")?;
    let buffer = PyBuffer::<u8>::get(&contiguous(&np, image)?)?;
    let values = pixels(py, &buffer)?;
    if values.is_empty() {
        return Ok(0.);
    }
    let mut hist = [0usize; 256];
    for pixel in values {
        hist[pixel.get() as usize] += 1;
    }
    for i in 1..256 {
        hist[i] += hist[i - 1];
    }
    let quantile = |fraction: f64| {
        let rank = fraction * (values.len() - 1) as f64;
        let index = rank.floor() as usize;
        let a = hist.partition_point(|&n| n <= index) as f64;
        let b = hist.partition_point(|&n| n <= (index + 1).min(values.len() - 1)) as f64;
        let f = rank - index as f64;
        if f < 0.5 {
            a + (b - a) * f
        } else {
            b - (b - a) * (1. - f)
        }
    };
    Ok(quantile(0.99) - quantile(0.01))
}

#[pyfunction]
fn noise_sigma(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<f64> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let src = np.call_method1("asarray", (image, np.getattr("float32")?))?;
    let residual = cv.call_method1("GaussianBlur", (&src, (0, 0), 1.))?;
    np.call_method1("subtract", (src, &residual, &residual))?;
    np.call_method1("absolute", (&residual, &residual))?;
    let kw = PyDict::new(py);
    kw.set_item("overwrite_input", true)?;
    Ok(1.4826
        * np.call_method("median", (residual,), Some(&kw))?
            .extract::<f64>()?)
}

#[pyfunction]
pub(super) fn axis_lines<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    length: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let size = (length | 1).max(3);
    let opened = |dims: (i64, i64)| {
        let kernel = cv.call_method1("getStructuringElement", (cv.getattr("MORPH_RECT")?, dims))?;
        cv.call_method1("morphologyEx", (image, cv.getattr("MORPH_OPEN")?, kernel))
    };
    let horizontal = opened((size, 3))?;
    if size == 3 {
        return Ok(horizontal);
    }
    cv.call_method1("bitwise_or", (horizontal, opened((3, size))?))
}

#[pyfunction]
fn core_seeds<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    substrate: f64,
    metal: f64,
    rim: f64,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let margin = config.getattr("core_margin")?.extract::<f64>()?;
    let probe = config.getattr("rim_probe_px")?.extract::<i32>()?.max(1);
    let speckle = config.getattr("seed_speckle_px")?.extract::<i32>()? as i64;
    let (broad, noise) = {
        let original = np.call_method1("ascontiguousarray", (image, np.getattr("float32")?))?;
        let noise = noise_sigma(py, &original)?;
        let limit = (2. * margin).max(5. * noise) as f32;
        let bg = np.call_method1("empty_like", (&original,))?;
        let selected = output(&np, image.getattr("shape")?.extract()?)?;
        let src = PyBuffer::<f32>::get(&original)?;
        let src = pixels(py, &src)?;
        let dst = PyBuffer::<u8>::get(&selected)?;
        let dst = dst
            .as_mut_slice(py)
            .ok_or_else(|| PyValueError::new_err("Expected writable core mask"))?;
        // max(0, c1, c2, c4) >= limit iff at least one term reaches
        // limit. Keep the original float32 differences and accumulate
        // only the threshold decisions. Release both planes before weak_core.
        for scale in [1., 2., 4.] {
            cv.call_method1(
                "GaussianBlur",
                (&original, (0, 0), scale * probe as f64, &bg),
            )?;
            let plane = PyBuffer::<f32>::get(&bg)?;
            for ((cell, x), b) in dst.iter().zip(src).zip(pixels(py, &plane)?) {
                let strong = limit <= 0. || x.get() - b.get() >= limit;
                let keep = strong && f64::from(x.get()) >= metal;
                cell.set(cell.get() | (u8::from(keep) * 255));
            }
        }
        (
            morphology(
                &cv,
                &selected,
                speckle.max(i64::from(probe / 2)),
                "MORPH_OPEN",
            )?,
            noise,
        )
    };
    let level = substrate + config.getattr("groove_margin")?.extract::<f64>()?;
    let weak = weak_core(
        py,
        image,
        level,
        margin.max(3. * noise),
        margin.max(2. * noise),
        probe as usize,
    )?;
    let isolated = morphology(&cv, &weak, speckle, "MORPH_OPEN")?;
    let bright = np
        .call_method1("greater_equal", (image, metal.max(rim)))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__imul__", (255,))?;
    let lines = axis_lines(py, &bright, 2 * speckle + 1)?;
    let opened = morphology(&cv, &bright, speckle, "MORPH_OPEN")?;
    cv.call_method1(
        "bitwise_or",
        (
            cv.call_method1("bitwise_or", (opened, lines))?,
            cv.call_method1("bitwise_or", (broad, isolated))?,
        ),
    )
}

#[pyfunction]
fn valley_seeds<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    span: i32,
    depth: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    if span <= 0 || depth <= 0. {
        return output(&np, image.getattr("shape")?.extract()?);
    }
    let closed = morphology(&cv, image, i64::from(span), "MORPH_CLOSE")?;
    let delta = cv.call_method1("subtract", (closed, image))?;
    let deep = np.call_method1("greater_equal", (delta, depth))?;
    deep.call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))
}

fn otsu(cv: &Bound<'_, PyModule>, values: &Bound<'_, PyAny>) -> PyResult<f64> {
    if !values.getattr("size")?.is_truthy()? {
        return Ok(0.);
    }
    cv.call_method1(
        "threshold",
        (
            values.call_method1("reshape", (-1, 1))?,
            0,
            255,
            cv.getattr("THRESH_OTSU")?,
        ),
    )?
    .get_item(0)?
    .extract()
}

#[pyfunction]
fn conductor_seeds<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    check_presence: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(build_seeds(py, source, config, check_presence, None)?.map(|frame| frame.seeds))
}

// The presence gate and boundary recovery can use exactly the same
// background. Only keep it for the lifetime of this frame.
struct SeedFrame<'py> {
    seeds: Bound<'py, PyAny>,
    background: Option<Bound<'py, PyAny>>,
}

fn build_seeds<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    check_presence: bool,
    permit: Option<&Permit>,
) -> PyResult<Option<SeedFrame<'py>>> {
    use crate::metal::segmentation::{presence_from_background, PRESENCE_SIGMA};
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let adapter = py.import("contour.vision.metal_recovery.gradient_watershed")?;
    let sigma = config
        .getattr("smoothing_sigma")?
        .extract::<f64>()?
        .max(0.1);
    let image = cv.call_method1("GaussianBlur", (source, (0, 0), sigma))?;
    let mut background = None;
    if check_presence {
        let span = robust_span(py, &image)?;
        if span < 96. {
            let bg = cv.call_method1("GaussianBlur", (&image, (0, 0), PRESENCE_SIGMA))?;
            if !presence_from_background(py, &image, &bg, span)?.0 {
                return Ok(None);
            }
            background = Some(bg);
        }
    }
    let metal = otsu(&cv, &image)?;
    let lower = np.call_method1("less_equal", (&image, metal))?;
    let substrate = otsu(&cv, &image.get_item(&lower)?)?;
    let upper = image.get_item(np.call_method1("logical_not", (lower,))?)?;
    let rim = if upper.getattr("size")?.is_truthy()? {
        otsu(&cv, &upper)?
    } else {
        metal
    };
    drop(upper);
    let grooves = || groove_seeds(py, &image, config, substrate, metal, rim);
    let (core, groove) = if let Some(permit) = permit {
        let smoothed = image.clone().unbind();
        let settings = config.clone().unbind();
        permit.pair(
            py,
            move |py| {
                core_seeds(
                    py,
                    smoothed.bind(py),
                    substrate,
                    metal,
                    rim,
                    settings.bind(py),
                )
                .map(Bound::unbind)
            },
            grooves,
        )?
    } else {
        let groove = grooves()?;
        (
            core_seeds(py, &image, substrate, metal, rim, config)?,
            groove,
        )
    };
    let separated = cv.call_method1(
        "bitwise_and",
        (core, cv.call_method1("bitwise_not", (&groove,))?),
    )?;
    let seeds = adapter.call_method1("ConductorSeeds", (image, separated, groove, metal))?;
    Ok(Some(SeedFrame { seeds, background }))
}

fn groove_seeds<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    substrate: f64,
    metal: f64,
    rim: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let support = substrate + 0.5 * config.getattr("groove_margin")?.extract::<f64>()?;
    let level = support.min(metal - 4.);
    let speckle = config.getattr("seed_speckle_px")?.extract::<i32>()?.max(0);
    let probe = config.getattr("rim_probe_px")?.extract::<i32>()?.max(1);
    let dark = np
        .call_method1("less_equal", (image, level))?
        .call_method1("astype", (np.getattr("uint8")?,))?
        .call_method1("__mul__", (255,))?;
    let opened = morphology(&cv, &dark, i64::from(speckle), "MORPH_OPEN")?;
    let mut groove = rim_seeds(py, &opened, image, rim, probe)?;
    let span = config.getattr("valley_span_px")?.extract::<i32>()?;
    let depth = config.getattr("valley_depth")?.extract::<f64>()?;
    let narrow = valley_seeds(py, image, span, depth)?;
    if cv.call_method1("countNonZero", (&narrow,))?.is_truthy()? {
        let supported = valley_support(
            py,
            &narrow,
            image,
            span as isize,
            (0.25 * depth).max(12.),
            Some(support),
        )?;
        let thin = thin_components(py, &supported, (span as f64 - 0.25).max(1.))?;
        groove = cv.call_method1("bitwise_or", (groove, thin))?;
    }
    Ok(groove)
}

#[derive(Default)]
struct Support {
    area: usize,
    ridge: usize,
    trench: usize,
    confirmed: usize,
}

#[pyfunction]
#[pyo3(signature=(wall,ridge,trench,band,min_area,confirmed=None,grooves=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn ridge_regions<'py>(
    py: Python<'py>,
    wall: &Bound<'py, PyAny>,
    ridge: &Bound<'py, PyAny>,
    trench: &Bound<'py, PyAny>,
    band: i32,
    min_area: usize,
    confirmed: Option<&Bound<'py, PyAny>>,
    grooves: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let shape = wall.getattr("shape")?;
    for other in [Some(ridge), Some(trench), confirmed, grooves]
        .into_iter()
        .flatten()
    {
        if !shape.eq(other.getattr("shape")?)? {
            return Err(PyValueError::new_err("Boundary dimensions differ"));
        }
    }
    match prepare_regions(py, wall, ridge, trench, band)? {
        Some(regions) => vote(py, regions, min_area, confirmed, grooves),
        None => match confirmed {
            Some(mask) => Ok(mask.clone()),
            None => output(&np, shape.extract()?),
        },
    }
}

pub(super) struct Regions<'py> {
    pub(super) labels: Bound<'py, PyAny>,
    count: usize,
    near_ridge: PyBuffer<u8>,
    near_trench: PyBuffer<u8>,
}

pub(super) fn prepare_regions<'py>(
    py: Python<'py>,
    wall: &Bound<'py, PyAny>,
    ridge: &Bound<'py, PyAny>,
    trench: &Bound<'py, PyAny>,
    band: i32,
) -> PyResult<Option<Regions<'py>>> {
    let cv = py.import("cv2")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("connectivity", 4)?;
    let inside = cv.call_method1("bitwise_not", (wall,))?;
    let parts = cv.call_method("connectedComponentsWithStats", (inside,), Some(&kwargs))?;
    let count = parts.get_item(0)?.extract::<usize>()?;
    if count <= 1 {
        return Ok(None);
    }
    let labels = parts.get_item(1)?;
    let d = 2 * i64::from(band) + 1;
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (d, d)),
    )?;
    let near =
        |v: &Bound<'py, PyAny>| PyBuffer::<u8>::get(&cv.call_method1("dilate", (v, &kernel))?);
    let near_ridge = near(ridge)?;
    let near_trench = near(trench)?;
    Ok(Some(Regions {
        labels,
        count,
        near_ridge,
        near_trench,
    }))
}

pub(super) fn vote<'py>(
    py: Python<'py>,
    regions: Regions<'py>,
    min_area: usize,
    confirmed: Option<&Bound<'py, PyAny>>,
    grooves: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Regions {
        labels,
        count,
        near_ridge,
        near_trench,
    } = regions;
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let ids = PyBuffer::<i32>::get(&labels)?;
    let ids = pixels(py, &ids)?;
    let mut stats: Vec<Support> = (0..count).map(|_| Support::default()).collect();
    let a = pixels(py, &near_ridge)?;
    let b = pixels(py, &near_trench)?;
    let fg = confirmed
        .map(|v| PyBuffer::<u8>::get(&contiguous(&np, v)?))
        .transpose()?;
    let known = fg.as_ref().map(|v| pixels(py, v)).transpose()?;
    for (i, id) in ids.iter().enumerate() {
        let region = &mut stats[id.get() as usize];
        region.area += 1;
        region.ridge += usize::from(a[i].get() > 0);
        region.trench += usize::from(b[i].get() > 0);
        region.confirmed += usize::from(known.is_some_and(|v| v[i].get() > 0));
    }
    let mut table: Vec<u8> = stats
        .iter()
        .map(|r| {
            let matched = if confirmed.is_some() {
                r.area as f64 <= 0.40 * ids.len() as f64
                    && r.ridge as f64 > 1.05 * r.trench as f64
                    && r.confirmed >= 5
            } else {
                r.ridge > r.trench
            };
            if matched && r.area >= min_area.max(1) {
                255
            } else {
                0
            }
        })
        .collect();
    table[0] = 0;
    let mut result = crate::image::label_mask(&np, &labels, &table)?;
    if let Some(mask) = confirmed {
        result = cv.call_method1("bitwise_or", (mask, result))?;
    }
    if let Some(gaps) = grooves {
        result.set_item(np.call_method1("greater", (gaps, 0))?, 0)?;
    }
    Ok(result)
}

#[pyfunction]
fn class_limits(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let cv = py.import("cv2")?;
    let metal = otsu(&cv, image)?;
    let lower = image.get_item(image.call_method1("__le__", (metal,))?)?;
    Ok((otsu(&cv, &lower)?, metal))
}

#[pyfunction]
fn smoothed_presence(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    sigma: f64,
) -> PyResult<(bool, f64, f64, f64, f64)> {
    let smoothed = py
        .import("cv2")?
        .call_method1("GaussianBlur", (image, (0, 0), sigma.max(0.1)))?;
    crate::metal::segmentation::metal_presence(py, &smoothed, robust_span(py, &smoothed)?)
}

#[pyfunction]
fn gradient_mask<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
    check_presence: bool,
    refine: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let permit = Permit::acquire(image)?;
    let Some(SeedFrame { seeds, background }) =
        build_seeds(py, image, config, check_presence, permit.as_ref())?
    else {
        return output(&py.import("numpy")?, image.getattr("shape")?.extract()?);
    };
    if !seeds.getattr("has_both_classes")?.is_truthy()? {
        return seeds.call_method0("fallback_mask");
    }
    let core = seeds.getattr("core_seeds")?;
    let groove = seeds.getattr("groove_seeds")?;
    if !refine {
        return super::watershed_from_seeds(py, image, &core, &groove);
    }
    let prepare = || super::boundary::prepare_recovery(py, &seeds, config, background.as_ref());
    let (mask, edges) = if let Some(permit) = permit {
        let source = image.clone().unbind();
        let core = core.unbind();
        let gaps = groove.clone().unbind();
        permit.pair(
            py,
            move |py| {
                super::watershed_from_seeds(py, source.bind(py), core.bind(py), gaps.bind(py))
                    .map(Bound::unbind)
            },
            prepare,
        )?
    } else {
        (
            super::watershed_from_seeds(py, image, &core, &groove)?,
            prepare()?,
        )
    };
    super::boundary::recover(py, &mask, &groove, edges)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(class_limits, m)?)?;
    m.add_function(wrap_pyfunction!(smoothed_presence, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_mask, m)?)?;
    m.add_function(wrap_pyfunction!(robust_span, m)?)?;
    m.add_function(wrap_pyfunction!(noise_sigma, m)?)?;
    m.add_function(wrap_pyfunction!(axis_lines, m)?)?;
    m.add_function(wrap_pyfunction!(core_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(valley_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(ridge_regions, m)?)
}
