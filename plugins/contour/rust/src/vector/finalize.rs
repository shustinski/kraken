use super::topology::{vector_filled_iou, vector_repair};
use super::{
    vector_adaptive, vector_compress_axes, vector_dedupe, vector_remove_acute, vector_vertex_angle,
    Point,
};
use pyo3::prelude::*;

pub(super) fn integer_points(_py: Python<'_>, mut points: Vec<Point>) -> PyResult<Vec<Point>> {
    for &(x, y) in &points {
        for v in [x, y] {
            if v.is_nan() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "cannot convert float NaN to integer",
                ));
            }
            if v.is_infinite() {
                return Err(pyo3::exceptions::PyOverflowError::new_err(
                    "cannot convert float infinity to integer",
                ));
            }
        }
    }
    let all_integer = points.iter().all(|&(x, y)| {
        [x, y]
            .into_iter()
            .all(|v| (v - v.round_ties_even()).abs() < 1e-9)
    });
    for p in &mut points {
        p.0 = if all_integer {
            p.0.trunc()
        } else {
            p.0.round_ties_even()
        };
        p.1 = if all_integer {
            p.1.trunc()
        } else {
            p.1.round_ties_even()
        };
    }
    Ok(points)
}
pub(super) fn valid(py: Python<'_>, points: &Vec<Point>) -> PyResult<bool> {
    if points.len() >= 16 {
        crate::geometry::ring_valid_geos(py, points.clone())
    } else {
        Ok(crate::geometry::ring_valid_small(points.clone()))
    }
}
#[pyfunction]
pub fn vector_meets_angle(points: Vec<Point>, min_angle: f64) -> bool {
    if min_angle <= 0. || points.len() < 3 {
        return true;
    }
    let limit = min_angle.clamp(0., 180.);
    let n = points.len();
    (0..n).all(|i| {
        vector_vertex_angle(points[(i + n - 1) % n], points[i], points[(i + 1) % n]) >= limit - 1e-3
    })
}
fn clean(points: Vec<Point>, angle: f64) -> Vec<Point> {
    vector_dedupe(
        vector_remove_acute(vector_dedupe(points, 0.35), angle),
        0.35,
    )
}
#[pyfunction]
pub fn vector_repair_invalid(
    py: Python<'_>,
    points: Vec<Point>,
    raw: &Bound<'_, PyAny>,
    shape: (i64, i64),
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Point>>> {
    let repaired = vector_repair(py, shape, None, raw, false, None)?;
    let repaired = if repaired.is_some() {
        repaired
    } else {
        vector_repair(
            py,
            shape,
            Some(points.clone()),
            &py.None().into_bound(py),
            false,
            Some(points),
        )?
    };
    let Some(mut repaired) = repaired else {
        return Ok(None);
    };
    let validated = repaired.clone();
    let epsilon = config.getattr("epsilon")?.extract::<f64>()?;
    let angle = config.getattr("min_polygon_angle")?.extract::<f64>()?;
    if epsilon > 0. {
        let np = py.import("numpy")?;
        let arr = np
            .getattr("asarray")?
            .call1((&repaired, np.getattr("float32")?))?
            .call_method1("reshape", (-1, 1, 2))?;
        let epsilon = if config.getattr("epsilon_relative")?.is_truthy()? {
            epsilon
                * py.import("cv2")?
                    .getattr("arcLength")?
                    .call1((&arr, true))?
                    .extract::<f64>()?
        } else {
            epsilon
        };
        if epsilon > 0. {
            let approx = vector_adaptive(
                py,
                &arr,
                epsilon,
                config.getattr("preserve_corners")?.extract()?,
            )?
            .into_bound(py);
            if !approx.is_none() && approx.len()? >= 3 {
                let simple = super::contour_points(py, &approx)?;
                let simple = clean(integer_points(py, simple)?, angle);
                if simple.len() >= 3
                    && vector_filled_iou(py, repaired.clone(), simple.clone(), shape)? >= 0.98
                    && vector_meets_angle(simple.clone(), angle)
                {
                    repaired = simple;
                }
            }
        }
    }
    let candidate = clean(integer_points(py, repaired)?, angle);
    if candidate.len() < 3
        || (candidate != validated && !valid(py, &candidate)?)
        || !vector_meets_angle(candidate.clone(), angle)
    {
        return Ok(None);
    }
    Ok(Some(candidate))
}
#[pyfunction]
pub fn vector_finalize(
    py: Python<'_>,
    points: Vec<Point>,
    raw: &Bound<'_, PyAny>,
    shape: (i64, i64),
    config: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Point>>> {
    let angle = config.getattr("min_polygon_angle")?.extract::<f64>()?;
    let mut points = clean(integer_points(py, points)?, angle);
    let object = config.getattr("object_type")?.extract::<String>()?;
    let mode = config.getattr("output_mode")?.extract::<String>()?;
    if object == "conductor" && mode != "box" {
        points = vector_dedupe(vector_compress_axes(points, 0.5), 0.35);
    }
    if points.len() < 3 {
        return Ok(None);
    }
    if object == "via" || mode == "box" || valid(py, &points)? {
        return Ok(Some(points));
    }
    vector_repair_invalid(py, points, raw, shape, config)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vector_meets_angle, m)?)?;
    m.add_function(wrap_pyfunction!(vector_repair_invalid, m)?)?;
    m.add_function(wrap_pyfunction!(vector_finalize, m)?)?;
    Ok(())
}
