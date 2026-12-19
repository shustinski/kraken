pub(super) type LegacyMatchImages<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
pub(super) type LegacyMatchSearchGeometry<'py> = (Bound<'py, PyAny>, i64);
pub(super) type LegacyVerifyImages<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);
pub(super) type LegacyVerifyCenter = (i64, i64);
use super::metrics::*;
use super::responses::legacy_extent;
use super::*;
use pyo3::types::PyList;

#[pyfunction]
pub fn legacy_verify(
    py: Python<'_>,
    images: LegacyVerifyImages<'_>,
    center: LegacyVerifyCenter,
    radii: Vec<i64>,
    bright: bool,
    isolation: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let (gray, gradient, _blob, _ring) = images;
    let gray = &gray;
    let gradient = &gradient;
    let _blob = &_blob;
    let _ring = &_ring;
    let (cx, cy) = center;
    let (h, w) = hw(gray)?;
    if cx < 0 || cy < 0 || cx >= w || cy >= h {
        return Ok(py.None());
    }
    let extent = legacy_extent(py, isolation, cx, cy)?;
    if isolation.getattr("active")?.is_truthy()? && extent.is_none() {
        return Ok(py.None());
    }
    let mut best_score = -1.;
    let mut best = None;
    for radius in radii {
        let radius = radius.max(2);
        let contrast = legacy_radial(py, gray, cx, cy, radius, bright)?;
        let (edge, coverage) = legacy_edge_ring(py, gradient, cx, cy, radius)?;
        let contrast_score = (contrast / 80.).clamp(0., 1.);
        let edge_score = (edge / 80.).clamp(0., 1.);
        let coverage_score = coverage.clamp(0., 1.);
        let isolation_score = legacy_isolation_score(extent, radius);
        let score = contrast_score * 0.35
            + edge_score * 0.25
            + coverage_score * 0.20
            + isolation_score * 0.20;
        if score > best_score {
            best_score = score;
            let kwargs = PyDict::new(py);
            kwargs.set_item("center_x", cx as f64)?;
            kwargs.set_item("center_y", cy as f64)?;
            kwargs.set_item("width", (radius * 2 + 1) as f64)?;
            kwargs.set_item("height", (radius * 2 + 1) as f64)?;
            kwargs.set_item("score", score)?;
            kwargs.set_item("source", "blob")?;
            kwargs.set_item("roundness", coverage_score * 100.)?;
            kwargs.set_item("contrast", contrast)?;
            kwargs.set_item("edge_strength", edge)?;
            best = Some(candidate(py, &kwargs)?);
        }
    }
    if let Some(best) = best {
        let radius = ((best.getattr("width")?.extract::<f64>()? - 1.) / 2.)
            .floor()
            .max(2.) as i64;
        let (x, y) = legacy_refine(py, gray, cx, cy, radius, bright)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("center_x", x)?;
        kwargs.set_item("center_y", y)?;
        Ok(py
            .import("dataclasses")?
            .getattr("replace")?
            .call((best,), Some(&kwargs))?
            .unbind())
    } else {
        Ok(py.None())
    }
}
#[pyfunction]
pub fn legacy_match(
    py: Python<'_>,
    images: LegacyMatchImages<'_>,
    search_geometry: LegacyMatchSearchGeometry<'_>,
    settings: &Bound<'_, PyAny>,
    bright: bool,
) -> PyResult<Py<PyAny>> {
    let (gray, gradient, templates, gate) = images;
    let (gray, gradient, templates, gate) = (&gray, &gradient, &templates, &gate);
    let (_radii, _span) = search_geometry;
    let _radii = &_radii;
    let out = PyList::empty(py);
    if templates.len()? == 0 || size(gray)? == 0 {
        return Ok(out.into_any().unbind());
    }
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let mut search = legacy_normalize(py, gray)?.into_bound(py);
    let gated = cv
        .getattr("countNonZero")?
        .call1((gate,))?
        .extract::<i64>()?
        > 0;
    if gated {
        search = cv.getattr("bitwise_and")?.call1((search, gate))?;
    }
    if cv
        .getattr("countNonZero")?
        .call1((&search,))?
        .extract::<i64>()?
        == 0
    {
        return Ok(out.into_any().unbind());
    }
    let min_score = settings
        .getattr("via_template_min_score")?
        .extract::<f64>()?
        .clamp(0., 1.);
    let (h, w) = hw(gray)?;
    let (sh, sw) = hw(&search)?;
    for template in templates.try_iter()? {
        let template = template?;
        let (th, tw) = hw(&template)?;
        if sh < th || sw < tw {
            continue;
        }
        let prepared = legacy_normalize(py, &template)?.into_bound(py);
        let scores = cv.getattr("matchTemplate")?.call1((
            &search,
            prepared,
            cv.getattr("TM_CCOEFF_NORMED")?,
        ))?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("copy", false)?;
        let scores = np.getattr("nan_to_num")?.call((scores,), Some(&kwargs))?;
        if size(&scores)? == 0 {
            continue;
        }
        let cutoff = min_score.max(
            np.getattr("percentile")?
                .call1((&scores, 99.4))?
                .extract::<f64>()?
                .min(0.92),
        );
        let dil = cv.getattr("dilate")?.call1((
            &scores,
            np.getattr("ones")?.call1(((3, 3), np.getattr("uint8")?))?,
        ))?;
        let maxima = scores.call_method1("__ge__", (dil.call_method1("__sub__", (1e-6,))?,))?;
        let coords = np.getattr("where")?.call1((scores
            .call_method1("__ge__", (cutoff,))?
            .call_method1("__and__", (maxima,))?,))?;
        let mut ys = coords.get_item(0)?;
        let mut xs = coords.get_item(1)?;
        if xs.len()? > 600 {
            let order = np
                .getattr("argsort")?
                .call1((scores.get_item((&ys, &xs))?,))?
                .get_item(PySlice::new(py, -600, isize::MAX, 1))?;
            xs = xs.get_item(&order)?;
            ys = ys.get_item(order)?;
        }
        let radius = (th.min(tw) / 3).max(2);
        for (y, x) in ys.try_iter()?.zip(xs.try_iter()?) {
            let y = y?.extract::<i64>()?;
            let x = x?.extract::<i64>()?;
            let cx = x + tw / 2;
            let cy = y + th / 2;
            if cx >= w || cy >= h {
                continue;
            }
            if gated && gate.get_item((cy, cx))?.extract::<i64>()? == 0 {
                continue;
            }
            let (rx, ry) = legacy_refine(py, gray, cx, cy, radius, bright)?;
            let contrast = legacy_radial(
                py,
                gray,
                rx.round_ties_even() as i64,
                ry.round_ties_even() as i64,
                radius,
                bright,
            )?;
            let (edge, coverage) = legacy_edge_ring(
                py,
                gradient,
                rx.round_ties_even() as i64,
                ry.round_ties_even() as i64,
                radius,
            )?;
            let template_score = scores.get_item((y, x))?.extract::<f64>()?;
            let fit = (contrast / 80.).clamp(0., 1.) * 0.40
                + (edge / 80.).clamp(0., 1.) * 0.30
                + coverage.clamp(0., 1.) * 0.30;
            let score = fit.max(template_score * 0.6 + fit * 0.4);
            let kwargs = PyDict::new(py);
            kwargs.set_item("center_x", rx)?;
            kwargs.set_item("center_y", ry)?;
            kwargs.set_item("width", tw as f64)?;
            kwargs.set_item("height", th as f64)?;
            kwargs.set_item("score", score)?;
            kwargs.set_item("source", "template")?;
            kwargs.set_item("roundness", (coverage * 100.).max(60.))?;
            kwargs.set_item("contrast", contrast)?;
            kwargs.set_item("edge_strength", edge)?;
            out.append(candidate(py, &kwargs)?)?;
        }
    }
    Ok(out.into_any().unbind())
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(legacy_verify, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_match, m)?)?;
    Ok(())
}
