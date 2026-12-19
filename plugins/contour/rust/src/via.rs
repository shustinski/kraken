mod compat;
mod feedback;
type ComponentCenters = (Vec<(i64, i64)>, Vec<i32>);
mod binary;
pub(crate) mod edges;
mod filters;
mod flow;
mod score;
mod structure;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
#[pyfunction]
fn via_template_nms(rows: Vec<(f64, f64, i64, i64)>) -> Vec<usize> {
    let data: Vec<_> = rows
        .into_iter()
        .map(|(x, y, w, h)| (x, y, w.max(h) as f64 + 2.))
        .collect();
    suppress_overlaps(&data)
}

pub(crate) fn suppress_overlaps(rows: &[(f64, f64, f64)]) -> Vec<usize> {
    let radii: Vec<_> = rows.iter().map(|r| r.2).collect();
    let cell = radii.iter().copied().fold(1., f64::max);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut kept = Vec::new();
    for (i, &(x, y, _)) in rows.iter().enumerate() {
        let (cx, cy) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
        let mut duplicate = false;
        for gy in cy.saturating_sub(1)..=cy.saturating_add(1) {
            for gx in cx.saturating_sub(1)..=cx.saturating_add(1) {
                if let Some(ids) = grid.get(&(gx, gy)) {
                    for &j in ids {
                        let radius = radii[i].max(radii[j]);
                        if (x - rows[j].0).powi(2) + (y - rows[j].1).powi(2) <= radius * radius {
                            duplicate = true;
                            break;
                        }
                    }
                }
                if duplicate {
                    break;
                }
            }
            if duplicate {
                break;
            }
        }
        if !duplicate {
            kept.push(i);
            grid.entry((cx, cy)).or_default().push(i);
        }
    }
    kept
}
#[pyfunction]
fn via_grid_points(points: Vec<(i64, i64)>, min_dist: i64, h: i64, w: i64) -> Vec<(i64, i64)> {
    let mut points: Vec<_> = points
        .into_iter()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    points.sort_by_key(|&(y, x)| y * w.max(1) + x);
    let radius = min_dist.max(1);
    let d2 = (radius * radius) as f64;
    let mut grid: HashMap<(i64, i64), Vec<(i64, i64)>> = HashMap::new();
    let mut out = Vec::new();
    for (y, x) in points {
        let cy = y.min(h - 1).max(0) / radius;
        let cx = x.min(w - 1).max(0) / radius;
        let mut close = false;
        for gy in cy - 1..=cy + 1 {
            for gx in cx - 1..=cx + 1 {
                if let Some(others) = grid.get(&(gy, gx)) {
                    if others
                        .iter()
                        .any(|&(oy, ox)| (((y - oy).pow(2) + (x - ox).pow(2)) as f64) < d2)
                    {
                        close = true;
                        break;
                    }
                }
            }
            if close {
                break;
            }
        }
        if !close {
            out.push((y, x));
            grid.entry((cy, cx)).or_default().push((y, x));
        }
    }
    out
}
#[pyfunction]
fn via_detection_nms(rows: Vec<(f64, f64, f64, bool)>, distance: f64, simple: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| {
        rows[b]
            .2
            .partial_cmp(&rows[a].2)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let radius = if simple {
        distance.max(0.).trunc()
    } else {
        distance.max(0.5)
    };
    let cell = radius.max(1.);
    let d2 = radius * radius;
    let mut keep: Vec<usize> = if simple {
        (0..rows.len()).filter(|&i| rows[i].3).collect()
    } else {
        Vec::new()
    };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for i in order {
        let (x, y, _, hard) = rows[i];
        if hard {
            if !simple {
                keep.push(i);
            }
            continue;
        }
        if simple && d2 == 0. {
            keep.push(i);
            continue;
        }
        let (cx, cy) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
        let mut close = false;
        for gy in cy - 1..=cy + 1 {
            for gx in cx - 1..=cx + 1 {
                if let Some(ids) = grid.get(&(gy, gx)) {
                    if ids.iter().any(|&j| {
                        let d = (x - rows[j].0).powi(2) + (y - rows[j].1).powi(2);
                        if simple {
                            d <= d2
                        } else {
                            d < d2
                        }
                    }) {
                        close = true;
                        break;
                    }
                }
            }
            if close {
                break;
            }
        }
        if !close {
            keep.push(i);
            grid.entry((cy, cx)).or_default().push(i);
        }
    }
    keep
}
#[pyfunction]
fn iou(a: (f64, f64, f64, f64, f64), b: (f64, f64, f64, f64, f64)) -> f64 {
    let al = a.0 - a.2 / 2.;
    let at = a.1 - a.3 / 2.;
    let bl = b.0 - b.2 / 2.;
    let bt = b.1 - b.3 / 2.;
    let l = al.max(bl);
    let t = at.max(bt);
    let r = (al + a.2).min(bl + b.2);
    let bottom = (at + a.3).min(bt + b.3);
    if r <= l || bottom <= t {
        return 0.;
    }
    let intersection = (r - l) * (bottom - t);
    let union = a.2 * a.3 + b.2 * b.3 - intersection;
    if union <= 0. {
        0.
    } else {
        intersection / union
    }
}
#[pyfunction]
fn via_iou_nms(rows: Vec<(f64, f64, f64, f64, f64)>, threshold: f64) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| {
        rows[b]
            .4
            .partial_cmp(&rows[a].4)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep = Vec::new();
    let mut duplicates = Vec::new();
    for i in order {
        if keep.iter().any(|&j| iou(rows[i], rows[j]) >= threshold) {
            duplicates.push(i);
        } else {
            keep.push(i);
        }
    }
    keep.sort_by(|&a, &b| {
        rows[a]
            .1
            .partial_cmp(&rows[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                rows[a]
                    .0
                    .partial_cmp(&rows[b].0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    (keep, duplicates)
}
fn scale(x: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        0.
    } else {
        ((x - lo) / (hi - lo)).min(1.).clamp(0., 1.)
    }
}
#[pyfunction]
fn via_candidate_score<'py>(
    py: Python<'py>,
    features: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
    diameters: Vec<i64>,
    line: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let f = |key: &str| -> PyResult<f64> { features.getattr(key)?.extract() };
    let c = |key: &str| -> PyResult<f64> { config.getattr(key)?.extract() };
    let lo = *diameters.iter().min().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("min() iterable argument is empty")
    })? as f64;
    let hi = *diameters.iter().max().unwrap() as f64;
    let contrast = scale(
        f("contrast")?,
        c("contrast_score_min")?,
        c("contrast_score_max")?,
    );
    let quality = c("edge_quality_floor")?
        + (1. - c("edge_quality_floor")?)
            * scale(
                f("edge_snr")?,
                c("edge_snr_score_min")?,
                c("edge_snr_score_max")?,
            );
    let prominence = scale(
        f("prominence")?,
        c("prominence_score_min")?,
        c("prominence_score_max")?,
    ) * quality;
    let size = 1. - ((f("diameter")? - 0.5 * (lo + hi)).abs() / (hi - lo + 1.) * 0.4).min(1.);
    let compact = f("compactness")?.max(0.).clamp(0., 1.);
    let round = f("circularity")?.min(1.).clamp(0., 1.).min(1.);
    let balance = 1. - (f("border_imbalance")? * c("border_balance_scale")?).min(1.);
    let cc = c("w_contrast")? * contrast;
    let cp = c("w_prominence")? * prominence;
    let cs = c("w_size")? * size;
    let cm = c("w_compact")? * compact;
    let cr = c("w_round")? * round;
    let cb = c("w_balance")? * balance;
    let pl = c("w_line")? * line * c("line_penalty_scale")?;
    let pb = c("w_border")? * f("border_imbalance")? * c("border_penalty_scale")?;
    let raw = cc + cp + cs + cm + cr + cb - pl - pb;
    let result = pyo3::types::PyDict::new(py);
    for (key, value) in [
        ("normalized_contrast", contrast),
        ("normalized_prominence", prominence),
        ("normalized_size", size),
        ("normalized_compactness", compact),
        ("normalized_roundness", round),
        ("normalized_balance", balance),
        ("edge_quality", quality),
        ("contribution_contrast", cc),
        ("contribution_prominence", cp),
        ("contribution_size", cs),
        ("contribution_compactness", cm),
        ("contribution_roundness", cr),
        ("contribution_balance", cb),
        ("penalty_line", pl),
        ("penalty_border", pb),
        ("raw_score", raw),
        ("final_score", raw.min(100.).clamp(0., 100.)),
    ] {
        result.set_item(key, value)?;
    }
    Ok(result)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    compat::register(m)?;
    feedback::register(m)?;
    structure::register(m)?;
    edges::register(m)?;
    binary::register(m)?;
    flow::register(m)?;
    filters::register(m)?;
    score::register(m)?;
    m.add_function(wrap_pyfunction!(via_score_template, m)?)?;
    m.add_function(wrap_pyfunction!(via_component_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(via_intensity_components, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_raw, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(via_template_nms, m)?)?;
    m.add_function(wrap_pyfunction!(via_grid_points, m)?)?;
    m.add_function(wrap_pyfunction!(via_detection_nms, m)?)?;
    m.add_function(wrap_pyfunction!(iou, m)?)?;
    m.add_function(wrap_pyfunction!(via_iou_nms, m)?)?;
    m.add_function(wrap_pyfunction!(via_candidate_score, m)?)?;
    Ok(())
}

type MatchRow = (f64, f64, i64, i64, i64, i64, f64, f64, i64);
#[pyfunction]
fn via_template_peaks(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    th: i64,
    tw: i64,
    threshold: f64,
    template_index: i64,
    below_limit: i64,
) -> PyResult<Vec<MatchRow>> {
    use pyo3::{buffer::PyBuffer, types::PyDict};
    if response.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(Vec::new());
    }
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let k = 3.max((th.min(tw) / 2) | 1);
    let kernel = cv.call_method1(
        "getStructuringElement",
        (cv.getattr("MORPH_ELLIPSE")?, (k, k)),
    )?;
    let dilated = cv.call_method1("dilate", (response, kernel))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np.getattr("float32")?)?;
    let response = np.call_method("ascontiguousarray", (response,), Some(&kwargs))?;
    let dilated = np.call_method("ascontiguousarray", (dilated,), Some(&kwargs))?;
    let rb = PyBuffer::<f32>::get(&response)?;
    let db = PyBuffer::<f32>::get(&dilated)?;
    let r = rb
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected contiguous response"))?;
    let d = db
        .as_slice(py)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Expected contiguous dilation"))?;
    let width = response.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let mut accepted = Vec::new();
    let mut below = Vec::new();
    for i in 0..r.len() {
        let value = r[i].get();
        if value == d[i].get() {
            if value >= threshold as f32 {
                accepted.push(i);
            } else if value < threshold as f32 {
                below.push(i);
            }
        }
    }
    let limit = below_limit.max(0) as usize;
    if below.len() > limit {
        if limit == 0 {
            below.clear();
        } else {
            let values: Vec<f32> = below.iter().map(|&i| r[i].get()).collect();
            let array = np.call_method("asarray", (values,), Some(&kwargs))?;
            let selected: Vec<usize> = np
                .call_method1("argpartition", (array, -(limit as isize)))?
                .call_method0("tolist")?
                .extract()?;
            below = selected[selected.len() - limit..]
                .iter()
                .map(|&i| below[i])
                .collect();
        }
    }
    accepted.extend(below);
    Ok(accepted
        .into_iter()
        .map(|i| {
            let x = (i % width) as i64;
            let y = (i / width) as i64;
            (
                x as f64 + tw as f64 * 0.5,
                y as f64 + th as f64 * 0.5,
                x,
                y,
                tw,
                th,
                r[i].get() as f64 * 100.,
                (tw + th) as f64 * 0.5,
                template_index,
            )
        })
        .collect())
}

#[pyfunction]
fn via_template_raw<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    config: &Bound<'py, PyAny>,
) -> PyResult<(Vec<MatchRow>, (usize, usize))> {
    use pyo3::types::{PyDict, PySlice};
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let cast = |a: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("copy", false)?;
        a.call_method("astype", (np.getattr("uint8")?,), Some(&kw))
    };
    let ndim = image.getattr("ndim")?.extract::<usize>()?;
    let gray = if ndim == 2 {
        cast(image.clone())?
    } else if image.getattr("shape")?.get_item(2)?.extract::<usize>()? >= 3 {
        cv.call_method1("cvtColor", (image, cv.getattr("COLOR_BGR2GRAY")?))?
    } else {
        cast(image.get_item((
            PySlice::new(py, 0, isize::MAX, 1),
            PySlice::new(py, 0, isize::MAX, 1),
            0,
        ))?)?
    };
    let shape = gray.getattr("shape")?;
    let h = shape.get_item(0)?.extract::<usize>()?;
    let w = shape.get_item(1)?.extract::<usize>()?;
    let templates = config.getattr("templates")?;
    if h < 3 || w < 3 || templates.len()? == 0 {
        return Ok((Vec::new(), (h, w)));
    }
    let method = cv.getattr(if config.getattr("use_ccoeff_normed")?.is_truthy()? {
        "TM_CCOEFF_NORMED"
    } else {
        "TM_CCORR_NORMED"
    })?;
    let mut lo = config.getattr("scale_min")?.extract::<f64>()?;
    let mut hi = config.getattr("scale_max")?.extract::<f64>()?;
    let step = config.getattr("scale_step")?.extract::<f64>()?;
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    if !lo.is_finite() || !hi.is_finite() || !step.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Template scales must be finite",
        ));
    }
    let mut scales = Vec::new();
    let round = py.import("builtins")?.getattr("round")?;
    if step > 0. {
        let mut x = lo;
        while x <= hi + 1e-6 {
            scales.push(round.call1((x, 4))?.extract::<f64>()?);
            let next = x + step;
            if next <= x {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Template scale step does not advance",
                ));
            }
            x = next;
        }
    }
    if scales.is_empty() {
        scales.push(1.);
    }
    let thresholds = config.getattr("min_correlations")?;
    let default_threshold = config.getattr("min_correlation")?.extract::<f64>()?;
    let mut out = Vec::new();
    for (index, template) in templates.try_iter()?.enumerate() {
        let kw = PyDict::new(py);
        kw.set_item("dtype", np.getattr("uint8")?)?;
        let mut t = np.call_method("asarray", (template?,), Some(&kw))?;
        if t.getattr("ndim")?.extract::<usize>()? > 2 {
            t = cv.call_method1("cvtColor", (t, cv.getattr("COLOR_BGR2GRAY")?))?;
        }
        let shape = t.getattr("shape")?;
        let th0 = shape.get_item(0)?.extract::<usize>()?;
        let tw0 = shape.get_item(1)?.extract::<usize>()?;
        if th0 < 2 || tw0 < 2 || th0 >= h || tw0 >= w {
            continue;
        }
        let threshold = if index < thresholds.len()? {
            thresholds.get_item(index)?.extract::<f64>()?
        } else {
            default_threshold
        };
        let threshold = threshold.min(1.).clamp(0., 1.);
        for &sc in &scales {
            let th = (th0 as f64 * sc).round_ties_even().max(2.) as usize;
            let tw = (tw0 as f64 * sc).round_ties_even().max(2.) as usize;
            if th >= h || tw >= w {
                continue;
            }
            let kw = PyDict::new(py);
            kw.set_item(
                "interpolation",
                cv.getattr(if sc < 1. {
                    "INTER_AREA"
                } else {
                    "INTER_LINEAR"
                })?,
            )?;
            let resized = cv.call_method("resize", (&t, (tw, th)), Some(&kw))?;
            let response = cv.call_method1("matchTemplate", (&gray, resized, &method))?;
            out.extend(via_template_peaks(
                py,
                &response,
                th as i64,
                tw as i64,
                threshold,
                index as i64,
                2000,
            )?);
        }
    }
    Ok((out, (h, w)))
}

fn component_seeds<T: pyo3::buffer::Element + Copy + Into<f64>>(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
    stats: &Bound<'_, PyAny>,
    centroids: &Bound<'_, PyAny>,
) -> PyResult<Vec<(i64, i64)>> {
    use pyo3::buffer::PyBuffer;
    let rb = PyBuffer::<T>::get(response)?;
    let lb = PyBuffer::<i32>::get(labels)?;
    let sb = PyBuffer::<i32>::get(stats)?;
    let cb = PyBuffer::<f64>::get(centroids)?;
    let error = || pyo3::exceptions::PyValueError::new_err("Expected contiguous via arrays");
    let r = rb.as_slice(py).ok_or_else(error)?;
    let l = lb.as_slice(py).ok_or_else(error)?;
    let s = sb.as_slice(py).ok_or_else(error)?;
    let c = cb.as_slice(py).ok_or_else(error)?;
    if s.len() % 5 != 0 || c.len() != s.len() / 5 * 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid component stats/centroid shape",
        ));
    }
    let count = s.len() / 5;
    if r.len() != l.len()
        || response.getattr("shape")?.extract::<Vec<usize>>()?
            != labels.getattr("shape")?.extract::<Vec<usize>>()?
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Response and label shapes must match",
        ));
    }
    if l.iter().any(|v| v.get() < 0 || v.get() as usize >= count) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Component label outside stats range",
        ));
    }
    let width = labels.getattr("shape")?.get_item(1)?.extract::<usize>()?;
    let mut maximum = vec![0f64; count];
    let mut first = vec![None; count];
    for (i, label) in l.iter().enumerate() {
        let label = label.get() as usize;
        if label == 0 {
            continue;
        }
        let v = r[i].get().into();
        if first[label].is_none() || v > maximum[label] {
            maximum[label] = v;
            first[label] = Some(i);
        }
    }
    let mut counts = vec![0usize; count];
    let mut sx = vec![0usize; count];
    let mut sy = vec![0usize; count];
    for (i, label) in l.iter().enumerate() {
        let label = label.get() as usize;
        if label > 0 && r[i].get().into() == maximum[label].trunc() {
            counts[label] += 1;
            sx[label] += i % width;
            sy[label] += i / width;
        }
    }
    let mut points = Vec::new();
    for label in 1..count {
        if s[label * 5 + 4].get() <= 0 {
            continue;
        }
        if counts[label] > 0 {
            points.push((
                (sy[label] as f64 / counts[label] as f64).round_ties_even() as i64,
                (sx[label] as f64 / counts[label] as f64).round_ties_even() as i64,
            ));
        } else if let Some(i) = first[label] {
            points.push(((i / width) as i64, (i % width) as i64));
        } else {
            points.push((
                c[label * 2 + 1].get().round_ties_even() as i64,
                c[label * 2].get().round_ties_even() as i64,
            ));
        }
    }
    Ok(points)
}
#[pyfunction]
fn via_component_seeds(
    py: Python<'_>,
    response: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
    stats: &Bound<'_, PyAny>,
    centroids: &Bound<'_, PyAny>,
) -> PyResult<Vec<(i64, i64)>> {
    let name = response
        .getattr("dtype")?
        .getattr("name")?
        .extract::<String>()?;
    match name.as_str() {
        "uint8" => component_seeds::<u8>(py, response, labels, stats, centroids),
        "float32" => component_seeds::<f32>(py, response, labels, stats, centroids),
        "float64" => component_seeds::<f64>(py, response, labels, stats, centroids),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "Unsupported via response dtype",
        )),
    }
}
#[pyfunction]
fn via_intensity_components(
    py: Python<'_>,
    stats: &Bound<'_, PyAny>,
    centroids: &Bound<'_, PyAny>,
    diameter_min: i64,
    diameter_max: i64,
) -> PyResult<ComponentCenters> {
    use pyo3::buffer::PyBuffer;
    let sb = PyBuffer::<i32>::get(stats)?;
    let cb = PyBuffer::<f64>::get(centroids)?;
    let error = || pyo3::exceptions::PyValueError::new_err("Expected contiguous component arrays");
    let s = sb.as_slice(py).ok_or_else(error)?;
    let c = cb.as_slice(py).ok_or_else(error)?;
    let min_area =
        (std::f64::consts::PI * (diameter_min.max(1) as f64 * 0.5).powi(2) * 0.15).max(2.);
    let max_area = std::f64::consts::PI * (diameter_max.max(1) as f64 * 0.5).powi(2) * 2.2;
    let max_span = (diameter_max as f64 * 2.).round_ties_even().max(3.);
    if s.len() % 5 != 0 || c.len() != s.len() / 5 * 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid component stats/centroid shape",
        ));
    }
    let count = s.len() / 5;
    let mut accepted = vec![0i32; count];
    let mut points = Vec::new();
    for label in 1..count {
        let w = s[label * 5 + 2].get() as f64;
        let h = s[label * 5 + 3].get() as f64;
        let area = s[label * 5 + 4].get() as f64;
        if !(min_area <= area && area <= max_area)
            || w > max_span
            || h > max_span
            || w.max(h) / w.min(h).max(1.) > 3.2
        {
            continue;
        }
        points.push((
            c[label * 2 + 1].get().round_ties_even() as i64,
            c[label * 2].get().round_ties_even() as i64,
        ));
        accepted[label] = 255;
    }
    Ok((points, accepted))
}

#[pyfunction]
fn via_score_template<'py>(
    py: Python<'py>,
    matches: &Bound<'py, pyo3::types::PyList>,
    config: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, pyo3::types::PyList>,
    Bound<'py, pyo3::types::PyList>,
    usize,
)> {
    use pyo3::types::{PyList, PyTuple};
    let detection = py
        .import("contour.vision.via_detection.result")?
        .getattr("ViaDetection")?;
    let thresholds = config.getattr("min_correlations")?;
    let default_threshold = config.getattr("min_correlation")?.extract::<f64>()?;
    let diameters = config.getattr("output_diameters")?;
    let mut raw: Vec<(f64, Bound<'py, PyAny>)> = matches
        .iter()
        .map(|item| Ok((item.getattr("score")?.extract()?, item)))
        .collect::<PyResult<_>>()?;
    raw.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let below = PyList::empty(py);
    let mut below_count = 0;
    let mut eligible = Vec::new();
    let mut rows = Vec::new();
    for (score, item) in raw {
        let index = item.getattr("template_index")?.extract::<usize>()?;
        let x = item.getattr("x")?.extract::<f64>()?;
        let y = item.getattr("y")?.extract::<f64>()?;
        let bbox = item.getattr("bbox")?;
        let (_, _, w, h) = bbox.extract::<(i64, i64, i64, i64)>()?;
        let diameter = if index < diameters.len()? {
            diameters.get_item(index)?
        } else {
            item.getattr("diameter_estimate")?
        };
        let args = PyTuple::new(
            py,
            [
                x.into_pyobject(py)?.into_any(),
                y.into_pyobject(py)?.into_any(),
                bbox,
                score.into_pyobject(py)?.into_any(),
                diameter,
                (score * 0.32).into_pyobject(py)?.into_any(),
                (score * 0.20).into_pyobject(py)?.into_any(),
                0.5f64.into_pyobject(py)?.into_any(),
                (w.max(h) as f64 / (w.min(h) as f64 + 1e-6))
                    .into_pyobject(py)?
                    .into_any(),
                "template".into_pyobject(py)?.into_any(),
                py.None().into_bound(py),
                index.into_pyobject(py)?.into_any(),
            ],
        )?;
        let det = detection.call1(args)?;
        let threshold = if index < thresholds.len()? {
            thresholds.get_item(index)?.extract::<f64>()?
        } else {
            default_threshold
        };
        if score >= threshold.min(1.).clamp(0., 1.) * 100. {
            eligible.push(det);
            rows.push((x, y, w, h));
        } else {
            below_count += 1;
            if below.len() < 10000 {
                below.append(det)?;
            }
        }
    }
    let accepted = PyList::empty(py);
    for i in via_template_nms(rows) {
        accepted.append(&eligible[i])?;
    }
    Ok((accepted, below, below_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suppression_handles_negative_cells_and_square_radius_ties() {
        assert_eq!(
            suppress_overlaps(&[(-3., 0., 6.), (4., 0., 7.), (5., 0., 6.), (50., 0., 42.)]),
            vec![0, 2, 3]
        );
    }
}
