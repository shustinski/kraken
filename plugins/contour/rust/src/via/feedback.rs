use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::collections::HashSet;
const MODULE: &str = "contour.application.use_cases.contact_feedback";
fn value(o: &Bound<'_, PyAny>, key: &str) -> PyResult<f64> {
    o.getattr(key)?.extract()
}
#[pyfunction]
fn via_feedback_feature(detection: &Bound<'_, PyAny>, feature: &str) -> PyResult<f64> {
    if ["score", "contrast", "prominence", "compactness", "aspect"].contains(&feature) {
        return value(detection, feature);
    }
    let features = detection.getattr("features")?;
    if feature == "center_drift_ratio" {
        let diameter = features
            .call_method1("get", ("diameter", detection.getattr("diameter_estimate")?))?
            .extract::<f64>()?;
        let drift = features
            .call_method1("get", ("center_drift", 0.))?
            .extract::<f64>()?;
        return Ok(drift / diameter.max(1e-9));
    }
    features.call_method1("get", (feature, 0.))?.extract()
}
#[pyfunction]
fn via_feedback_quantize(value: f64, step: f64, direction: &str) -> PyResult<f64> {
    if step == 0. {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "float division by zero",
        ));
    }
    let scaled = value / step;
    if scaled.is_infinite() {
        return Err(pyo3::exceptions::PyOverflowError::new_err(
            "cannot convert float infinity to integer",
        ));
    }
    if scaled.is_nan() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "non-finite threshold",
        ));
    }
    Ok(if direction == "min" {
        (scaled + 1e-9).floor() * step
    } else {
        (scaled - 1e-9).ceil() * step
    })
}
fn adjustment<'py>(py: Python<'py>, reason: &str) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(py);
    kw.set_item("reason", reason)?;
    py.import(MODULE)?
        .getattr("ContactFeedbackAdjustment")?
        .call((), Some(&kw))
}
#[pyfunction]
fn via_feedback_positive<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    detection: &Bound<'py, PyAny>,
    specs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if detection.is_none() {
        return adjustment(py, "measurement_failed");
    }
    let module = py.import(MODULE)?;
    let mut changes = Vec::new();
    let mut seen = HashSet::new();
    for spec in specs.try_iter()? {
        let spec = spec?;
        let field = spec.getattr("field")?.extract::<String>()?;
        if !seen.insert(field.clone()) {
            continue;
        }
        let feature = spec.getattr("feature")?.extract::<String>()?;
        let direction = spec.getattr("direction")?.extract::<String>()?;
        let old = value(settings, &field)?;
        let measured = via_feedback_feature(detection, &feature)?;
        let violated = if direction == "min" {
            measured < old
        } else {
            measured > old
        };
        if !violated {
            continue;
        }
        let new = via_feedback_quantize(measured, value(&spec, "step")?, &direction)?
            .max(value(&spec, "domain_min")?)
            .min(value(&spec, "domain_max")?);
        if new != old {
            changes.push(
                module
                    .getattr("ContactFeedbackChange")?
                    .call1((field, feature, old, new))?,
            );
        }
    }
    let kw = PyDict::new(py);
    kw.set_item(
        "reason",
        if changes.is_empty() {
            "already_within_thresholds"
        } else {
            ""
        },
    )?;
    kw.set_item("changes", PyTuple::new(py, changes)?)?;
    let diag = PyDict::new(py);
    diag.set_item("measured_score", value(detection, "score")?)?;
    kw.set_item("diagnostics", diag)?;
    module
        .getattr("ContactFeedbackAdjustment")?
        .call((), Some(&kw))
}
struct Candidate<'py> {
    gap: f64,
    spec: Bound<'py, PyAny>,
    new: f64,
    removed: f64,
    median: f64,
}
#[pyfunction]
fn via_feedback_negative<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    removed: &Bound<'py, PyAny>,
    references: Vec<Bound<'py, PyAny>>,
    specs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if removed.is_none() {
        return adjustment(py, "measurement_failed");
    }
    if references.len() < 2 {
        return adjustment(py, "insufficient_references");
    }
    let mut best: Option<Candidate<'py>> = None;
    for spec in specs.try_iter()? {
        let spec = spec?;
        let field = spec.getattr("field")?.extract::<String>()?;
        let feature = spec.getattr("feature")?.extract::<String>()?;
        let direction = spec.getattr("direction")?.extract::<String>()?;
        let r = via_feedback_feature(removed, &feature)?;
        let mut values = references
            .iter()
            .map(|v| via_feedback_feature(v, &feature))
            .collect::<PyResult<Vec<_>>>()?;
        let minimum = direction == "min";
        if !values.iter().all(|&v| if minimum { v > r } else { v < r }) {
            continue;
        }
        values.sort_by(f64::total_cmp);
        let n = values.len();
        let median = if n.is_multiple_of(2) {
            (values[n / 2 - 1] + values[n / 2]) * 0.5
        } else {
            values[n / 2]
        };
        let nearest = if minimum { values[0] } else { values[n - 1] };
        let new = via_feedback_quantize(
            0.5 * (r + nearest),
            value(&spec, "step")?,
            if minimum { "max" } else { "min" },
        )?;
        let old = value(settings, &field)?;
        if if minimum { new <= old } else { new >= old } {
            continue;
        }
        let lo = value(&spec, "domain_min")?;
        let hi = value(&spec, "domain_max")?;
        let new = new.max(lo).min(hi);
        let gap = (r - median).abs() / (hi - lo).max(1e-9);
        if best.as_ref().is_none_or(|b| gap > b.gap) {
            best = Some(Candidate {
                gap,
                spec,
                new,
                removed: r,
                median,
            });
        }
    }
    let Some(best) = best else {
        return adjustment(py, "no_separating_threshold");
    };
    let module = py.import(MODULE)?;
    let field = best.spec.getattr("field")?.extract::<String>()?;
    let feature = best.spec.getattr("feature")?;
    let change = module.getattr("ContactFeedbackChange")?.call1((
        &field,
        &feature,
        value(settings, &field)?,
        best.new,
    ))?;
    let kw = PyDict::new(py);
    kw.set_item("changes", (change,))?;
    kw.set_item("selected_feature", feature)?;
    let diag = PyDict::new(py);
    diag.set_item("removed_value", best.removed)?;
    diag.set_item("reference_median", best.median)?;
    diag.set_item("relative_gap", best.gap)?;
    diag.set_item("reference_count", references.len() as f64)?;
    kw.set_item("diagnostics", diag)?;
    module
        .getattr("ContactFeedbackAdjustment")?
        .call((), Some(&kw))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(via_feedback_feature, m)?)?;
    m.add_function(wrap_pyfunction!(via_feedback_quantize, m)?)?;
    m.add_function(wrap_pyfunction!(via_feedback_positive, m)?)?;
    m.add_function(wrap_pyfunction!(via_feedback_negative, m)?)?;
    Ok(())
}
