//! Assembly of dual-branch detection results. Label once per frame and
//! inspect only the component underneath each candidate's rounded centre.
use crate::image::{binary_mask, masks::normalize_u8};
use pyo3::{
    exceptions::PyOverflowError,
    prelude::*,
    types::{PyDict, PyList},
};

type Object<'py> = Bound<'py, PyAny>;
type DetectionLists<'py> = (Bound<'py, PyList>, Bound<'py, PyList>);
type Components<'py> = (Object<'py>, Object<'py>);
type Rect = (i64, i64, i64, i64);

#[pyfunction]
fn conductor_components<'py>(
    py: Python<'py>,
    mask: &Object<'py>,
) -> PyResult<Option<Components<'py>>> {
    let cv = py.import("cv2")?;
    let binary = binary_mask(py, &normalize_u8(py, mask)?)?;
    if !binary.getattr("size")?.is_truthy()?
        || !cv.call_method1("countNonZero", (&binary,))?.is_truthy()?
    {
        return Ok(None);
    }
    let opts = PyDict::new(py);
    opts.set_item("connectivity", 8)?;
    let result = cv.call_method("connectedComponentsWithStats", (binary,), Some(&opts))?;
    if result.get_item(0)?.le(1)? {
        return Ok(None);
    }
    Ok(Some((result.get_item(1)?, result.get_item(2)?)))
}

#[pyfunction]
fn filter_linear_components<'py>(
    py: Python<'py>,
    vias: &Bound<'py, PyList>,
    mask: &Object<'py>,
) -> PyResult<Bound<'py, PyList>> {
    if vias.is_empty() {
        return Ok(vias.clone());
    }
    let Some((labels, stats)) = conductor_components(py, mask)? else {
        return Ok(vias.clone());
    };
    let (height, width) = labels.getattr("shape")?.extract::<(i64, i64)>()?;
    let count = stats.len()? as i64;
    let accepted = PyList::empty(py);
    for p in vias.iter() {
        let (x, y, w, h) = p.getattr("bbox")?.extract::<Rect>()?;
        let cx = (x as f64 + w as f64 / 2.).round_ties_even() as i64;
        let cy = (y as f64 + h as f64 / 2.).round_ties_even() as i64;
        if (0..width).contains(&cx) && (0..height).contains(&cy) {
            let id = labels.get_item((cy, cx))?.extract::<i64>()?;
            if (1..count).contains(&id) {
                // CC_STAT_WIDTH, CC_STAT_HEIGHT and CC_STAT_AREA.
                let stat = |i: i32| -> PyResult<f64> {
                    Ok(stats.get_item((id, i))?.extract::<i64>()?.max(1) as f64)
                };
                let (a, b) = (stat(2)?, stat(3)?);
                if a.max(b) / a.min(b) > 7. && stat(4)? / (w as f64 * h as f64).max(1.) > 16. {
                    continue;
                }
            }
        }
        accepted.append(p)?;
    }
    Ok(accepted)
}

#[pyfunction]
fn merge_branches<'py>(
    py: Python<'py>,
    conductors: &Bound<'py, PyList>,
    vias: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let merged = PyList::empty(py);
    let mut largest = None;
    for conductor in conductors.iter() {
        let clone = conductor.call_method0("clone")?;
        let id = clone.getattr("id")?.extract::<i64>()?;
        largest = Some(largest.unwrap_or(id).max(id));
        merged.append(clone)?;
    }
    let mut id = largest.unwrap_or(0);
    for via in vias.iter() {
        id = id
            .checked_add(1)
            .ok_or_else(|| PyOverflowError::new_err("No polygon IDs available"))?;
        let clone = via.call_method0("clone")?;
        clone.setattr("id", id)?;
        clone.setattr("parent_id", py.None())?;
        merged.append(clone)?;
    }
    Ok(merged)
}

#[pyfunction]
fn hybrid_polygons<'py>(
    py: Python<'py>,
    conductors: &Bound<'py, PyList>,
    vias: &Bound<'py, PyList>,
    mask: &Object<'py>,
) -> PyResult<Bound<'py, PyList>> {
    merge_branches(py, conductors, &filter_linear_components(py, vias, mask)?)
}

#[pyfunction]
fn debug_dimensions(size: (f64, f64), compactness: f64) -> (f64, f64, f64) {
    (size.0 * size.1, 2. * (size.0 + size.1), compactness * 100.)
}

#[pyfunction]
fn detection_rows<'py>(
    py: Python<'py>,
    result: &Object<'py>,
    mode: &str,
    make: &Object<'py>,
) -> PyResult<Bound<'py, PyList>> {
    let rows = PyList::empty(py);
    for group in ["accepted", "below_threshold", "rejected"] {
        for hit in result.getattr(group)?.try_iter()? {
            let hit = hit?;
            let fields = PyDict::new(py);
            let bbox = hit.getattr("bbox")?;
            fields.set_item("contour_index", rows.len())?;
            fields.set_item("bbox", &bbox)?;
            fields.set_item("source", mode)?;
            fields.set_item("accepted", group == "accepted")?;
            let score = if hit.hasattr("score")? {
                hit.getattr("score")?.extract::<f64>()?
            } else {
                0.
            };
            fields.set_item("score", score)?;
            if group == "accepted" {
                let size = (bbox.get_item(2)?.extract()?, bbox.get_item(3)?.extract()?);
                let (area, length, roundness) =
                    debug_dimensions(size, hit.getattr("compactness")?.extract()?);
                fields.set_item("area", area)?;
                fields.set_item("perimeter", length)?;
                fields.set_item("roundness", roundness)?;
                fields.set_item("reason", format!("accepted:{mode}"))?;
                if hit.hasattr("template_index")? {
                    fields.set_item("template_index", hit.getattr("template_index")?)?;
                }
                if hit.hasattr("features")? {
                    let features = hit.getattr("features")?;
                    if features.is_truthy()? {
                        fields.set_item("metrics", features.call_method0("copy")?)?;
                    }
                }
            } else {
                fields.set_item("area", 0.)?;
                let reason = if group == "rejected" {
                    let reason = hit.getattr("reject_reason")?;
                    if reason.is_truthy()? {
                        format!("rejected:{reason}")
                    } else {
                        "rejected:hard_reject".to_owned()
                    }
                } else {
                    group.to_owned()
                };
                fields.set_item("reason", reason)?;
            }
            rows.append(make.call((), Some(&fields))?)?;
        }
    }
    Ok(rows)
}

/// Bright detections share identity with the candidate pool. The fallback
/// comparison also handles callers that supply a value-equivalent copy.
#[pyfunction]
fn bright_records<'py>(
    py: Python<'py>,
    bright: &Object<'py>,
    make: &Object<'py>,
) -> PyResult<DetectionLists<'py>> {
    let selected = bright.getattr("detections")?;
    let accepted = PyList::empty(py);
    let rejected = PyList::empty(py);
    for (group, target) in [("detections", &accepted), ("candidates", &rejected)] {
        for item in bright.getattr(group)?.try_iter()? {
            let item = item?;
            if group == "candidates" && selected.contains(&item)? {
                continue;
            }
            let center = item.getattr("center")?.extract::<(f64, f64)>()?;
            let bbox = item.getattr("bbox")?;
            let diameter =
                (bbox.get_item(2)?.extract::<f64>()? + bbox.get_item(3)?.extract::<f64>()?) * 0.5;
            let value = |name: &str| item.getattr(name)?.extract::<f64>();
            let prominence = (value("tophat_response")? + value("dog_response")?) * 0.5;
            let mut reason = item.getattr("hard_reason")?;
            if !reason.is_truthy()? {
                reason = if group == "candidates" {
                    item.getattr("status")?
                } else {
                    py.None().into_bound(py)
                };
            }
            target.append(make.call1((
                center.0,
                center.1,
                bbox,
                value("final_score")?,
                diameter,
                value("brightness_score")?,
                prominence,
                value("circularity")?,
                value("aspect")?,
                "bright",
                reason,
            ))?)?;
        }
    }
    Ok((accepted, rejected))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bright_records, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_components, m)?)?;
    m.add_function(wrap_pyfunction!(filter_linear_components, m)?)?;
    m.add_function(wrap_pyfunction!(merge_branches, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_polygons, m)?)?;
    m.add_function(wrap_pyfunction!(debug_dimensions, m)?)?;
    m.add_function(wrap_pyfunction!(detection_rows, m)?)
}
