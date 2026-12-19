use super::{vector_localize, vector_remove_collinear, Point};
use pyo3::prelude::*;

fn array<'py>(py: Python<'py>, points: &[Point]) -> PyResult<Bound<'py, PyAny>> {
    crate::geometry::point_array(py, points, "int32", |v| v as i32)?
        .call_method1("reshape", (-1, 1, 2))
}

fn zeros(py: Python<'_>, shape: (i64, i64)) -> PyResult<Bound<'_, PyAny>> {
    let np = py.import("numpy")?;
    np.getattr("zeros")?.call1((shape, np.getattr("uint8")?))
}

#[pyfunction]
pub fn vector_filled_iou(
    py: Python<'_>,
    left: Vec<Point>,
    right: Vec<Point>,
    shape: (i64, i64),
) -> PyResult<f64> {
    if shape.0 <= 0 || shape.1 <= 0 || left.len() < 3 || right.len() < 3 {
        return Ok(0.);
    }
    let (rings, shape, _) = vector_localize(vec![left, right], shape, 2);
    let cv = py.import("cv2")?;
    let a = zeros(py, shape)?;
    let b = zeros(py, shape)?;
    cv.getattr("fillPoly")?
        .call1((&a, vec![array(py, &rings[0])?], 255))?;
    cv.getattr("fillPoly")?
        .call1((&b, vec![array(py, &rings[1])?], 255))?;
    let inter = cv
        .getattr("countNonZero")?
        .call1((cv.getattr("bitwise_and")?.call1((&a, &b))?,))?
        .extract::<i64>()?;
    let union = cv.getattr("countNonZero")?.call1((a,))?.extract::<i64>()?
        + cv.getattr("countNonZero")?.call1((b,))?.extract::<i64>()?
        - inter;
    Ok(if union <= 0 {
        0.
    } else {
        inter as f64 / union as f64
    })
}

fn points(contour: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    super::contour_points(contour.py(), contour)
}

#[pyfunction]
pub fn vector_candidate(contour: &Bound<'_, PyAny>, chain: i64) -> PyResult<Option<Vec<Point>>> {
    if contour.len()? < 3 {
        return Ok(None);
    }
    let original = points(contour)?;
    let mut vertices = original.clone();
    if chain == 1 && original.len() >= 32 {
        vertices = original
            .iter()
            .enumerate()
            .filter(|&(i, p)| {
                i == 0
                    || i == original.len() - 1
                    || (p.0 - original[i - 1].0, p.1 - original[i - 1].1)
                        != (original[i + 1].0 - p.0, original[i + 1].1 - p.1)
            })
            .map(|(_, p)| *p)
            .collect();
    }
    let compact = vector_remove_collinear(vertices);
    Ok(Some(if compact.len() >= 3 {
        compact
    } else {
        original
    }))
}

#[pyfunction]
pub fn vector_repair_candidates(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Point>>> {
    let cv = py.import("cv2")?;
    let kernel = cv
        .getattr("getStructuringElement")?
        .call1((cv.getattr("MORPH_ELLIPSE")?, (3, 3)))?;
    let closed = cv
        .getattr("morphologyEx")?
        .call1((mask, cv.getattr("MORPH_CLOSE")?, kernel))?;
    // Both OpenCV chain modes can compact to the exact same rejected
    // outline. Retain just the last failure for this repair operation.
    let mut previous_invalid = None;
    for candidate_mask in [mask, &closed] {
        for chain in [1, 2] {
            let contours = cv
                .getattr("findContours")?
                .call1((candidate_mask, cv.getattr("RETR_EXTERNAL")?, chain))?
                .get_item(0)?;
            let mut best = None;
            let mut best_area = f64::NEG_INFINITY;
            for contour in contours.try_iter()? {
                let contour = contour?;
                let area = cv
                    .getattr("contourArea")?
                    .call1((&contour,))?
                    .extract::<f64>()?
                    .abs();
                if area > best_area {
                    best_area = area;
                    best = Some(contour);
                }
            }
            if let Some(contour) = best {
                if let Some(candidate) = vector_candidate(&contour, chain)? {
                    if previous_invalid.as_ref() == Some(&candidate) {
                        continue;
                    }
                    if super::finalize::valid(py, &candidate)? {
                        return Ok(Some(candidate));
                    }
                    previous_invalid = Some(candidate);
                }
            }
        }
    }
    Ok(None)
}

#[pyfunction]
pub fn vector_repair(
    py: Python<'_>,
    shape: (i64, i64),
    ring: Option<Vec<Point>>,
    source: &Bound<'_, PyAny>,
    require_iou: bool,
    reference: Option<Vec<Point>>,
) -> PyResult<Option<Vec<Point>>> {
    if shape.0 <= 0 || shape.1 <= 0 {
        return Ok(None);
    }
    let has_source = !source.is_none() && source.len()? >= 3;
    let original = if has_source {
        points(source)?
    } else if let Some(ref ring) = ring {
        if ring.len() < 3 {
            return Ok(None);
        }
        ring.clone()
    } else {
        return Ok(None);
    };
    let (localized, local_shape, offset) = vector_localize(vec![original], shape, 2);
    let mask = zeros(py, local_shape)?;
    let cv = py.import("cv2")?;
    let contour = array(py, &localized[0])?;
    if has_source {
        cv.getattr("drawContours")?
            .call1((&mask, vec![contour], -1, 255, -1))?;
    } else {
        cv.getattr("fillPoly")?.call1((&mask, vec![contour], 255))?;
    }
    let Some(candidate) = vector_repair_candidates(py, &mask)? else {
        return Ok(None);
    };
    let candidate: Vec<Point> = candidate
        .into_iter()
        .map(|(x, y)| (x + offset.0 as f64, y + offset.1 as f64))
        .collect();
    if require_iou && source.is_none() {
        if let Some(reference) = reference.or(ring) {
            if reference.len() >= 3
                && vector_filled_iou(py, reference, candidate.clone(), shape)? < 0.995
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(candidate))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_filled_iou, m)?)?;
    m.add_function(wrap_pyfunction!(vector_candidate, m)?)?;
    m.add_function(wrap_pyfunction!(vector_repair_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(vector_repair, m)?)?;
    Ok(())
}
