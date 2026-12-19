//! Display rasters use OpenCV's existing drawing and blend rules. Only the
//! completed arrays and property values cross back to the Qt view.
use super::Array;
use crate::image::masks::normalize_u8;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyEllipsis};

type Bbox = (i64, i64, i64, i64);
type Rect = (f64, f64, f64, f64);
type Point = (f64, f64);
type Properties = (f64, f64, Bbox, Point, Point, f64, f64, f64, f64, f64);

pub(super) fn shape2(image: &Array<'_>) -> PyResult<(i64, i64)> {
    let shape = image.getattr("shape")?;
    Ok((shape.get_item(0)?.extract()?, shape.get_item(1)?.extract()?))
}

#[pyfunction]
pub(super) fn as_bgr<'py>(py: Python<'py>, data: &Array<'py>) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let mode = match data.getattr("shape")?.extract::<Vec<usize>>()?.as_slice() {
        [_, _] => "COLOR_GRAY2BGR",
        [_, _, 4] => "COLOR_BGRA2BGR",
        _ => return Ok(data.clone()),
    };
    cv.call_method1("cvtColor", (data, cv.getattr(mode)?))
}

#[pyfunction]
fn scale_preview<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    finite_only: bool,
) -> PyResult<Option<Array<'py>>> {
    let np = py.import("numpy")?;
    let data = np.call_method1("asarray", (image,))?;
    if !data.getattr("size")?.is_truthy()? {
        return Ok(None);
    }
    let dtype = data.getattr("dtype")?;
    let uint8 = np.getattr("uint8")?;
    if dtype.eq(&uint8)? {
        return Ok(Some(data));
    }
    if dtype.eq(np.getattr("bool_")?)? {
        return normalize_u8(py, &data).map(Some);
    }
    let values = data.call_method1("astype", (np.getattr("float32")?,))?;
    let limits = if finite_only {
        let finite = np.call_method1("isfinite", (&values,))?;
        if !finite.call_method0("any")?.is_truthy()? {
            return Ok(None);
        }
        if finite.call_method0("all")?.is_truthy()? {
            values.clone()
        } else {
            values.get_item(finite)?
        }
    } else {
        values.clone()
    };
    let low = limits.call_method0("min")?.extract::<f64>()?;
    let high = limits.call_method0("max")?.extract::<f64>()?;
    if (!finite_only || low >= 0.) && high <= 1.0001 {
        np.call_method1("multiply", (&values, 255., &values))?;
    } else if high - low > 1e-6 || (!finite_only && (high - low).is_nan()) {
        np.call_method1("subtract", (&values, low, &values))?;
        np.call_method1("divide", (&values, high - low, &values))?;
        np.call_method1("multiply", (&values, 255., &values))?;
    }
    np.call_method1("clip", (&values, 0, 255, &values))?;
    Ok(Some(values.call_method1("astype", (uint8,))?))
}

#[pyfunction]
fn debug_overlay<'py>(py: Python<'py>, image: &Array<'py>) -> PyResult<Option<Array<'py>>> {
    let Some(data) = scale_preview(py, image, true)? else {
        return Ok(None);
    };
    let output = match data.getattr("shape")?.extract::<Vec<usize>>()?.as_slice() {
        [_, _] | [_, _, 4] => as_bgr(py, &data)?,
        [_, _, 3] => py
            .import("numpy")?
            .call_method1("ascontiguousarray", (data,))?,
        _ => return Ok(None),
    };
    Ok(Some(output))
}

#[pyfunction]
fn metal_debug_image<'py>(py: Python<'py>, image: &Array<'py>) -> PyResult<Array<'py>> {
    let np = py.import("numpy")?;
    let mut data = np.call_method1("asarray", (image,))?;
    if !data.getattr("dtype")?.eq(np.getattr("uint8")?)? {
        data = py.import("cv2")?.call_method1("convertScaleAbs", (data,))?;
    }
    if data.getattr("ndim")?.eq(2)? {
        as_bgr(py, &data)
    } else {
        Ok(data)
    }
}

#[pyfunction]
fn gradient_preview<'py>(
    py: Python<'py>,
    gray: &Array<'py>,
    elevation: &Array<'py>,
    mode: &str,
    threshold: f64,
    via: bool,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    match mode {
        "elevation" => as_bgr(py, elevation),
        "threshold" => {
            let (h, w) = shape2(elevation)?;
            let overlay = np.call_method1("zeros", ((h, w, 3), np.getattr("uint8")?))?;
            overlay.set_item(
                np.call_method1("greater_equal", (elevation, threshold))?,
                (0, 230, 60),
            )?;
            Ok(overlay)
        }
        "heatmap" => {
            let heat =
                cv.call_method1("applyColorMap", (elevation, cv.getattr("COLORMAP_TURBO")?))?;
            if via {
                let below = np.call_method1("less", (elevation, threshold.max(0.)))?;
                if below.call_method0("any")?.is_truthy()? {
                    let dim = np
                        .call_method1("floor_divide", (gray.get_item(&below)?, 3))?
                        .call_method1("reshape", (-1, 1))?;
                    heat.set_item(below, dim)?;
                }
            }
            Ok(heat)
        }
        _ => Err(PyValueError::new_err("Unknown gradient preview mode")),
    }
}

#[derive(Clone, Copy)]
enum Fill {
    Clip,
    All,
}
fn fill<'py>(
    py: Python<'py>,
    shape: (i64, i64),
    polygons: &Array<'py>,
    kind: Fill,
) -> PyResult<Option<Array<'py>>> {
    let (h, w) = shape;
    let clip = matches!(kind, Fill::Clip);
    if clip && (h <= 0 || w <= 0 || polygons.is_empty()?) {
        return Ok(None);
    }
    let np = py.import("numpy")?;
    let paint = py.import("cv2")?.getattr("fillPoly")?;
    let mask = np.call_method1("zeros", (shape, np.getattr("uint8")?))?;
    let mut any_outer = false;
    let dtype = np.getattr("int32")?;
    for polygon in polygons.try_iter()? {
        let p = polygon?;
        if clip && p.hasattr("category")? && p.getattr("category")?.eq("metal_wide_gradient")? {
            continue;
        }
        let points = p.getattr("points")?;
        if points.len()? < 3 {
            continue;
        }
        let coords = points
            .extract::<Vec<Point>>()?
            .into_iter()
            .map(|(x, y)| {
                let (x, y) = (x.round_ties_even() as i64, y.round_ties_even() as i64);
                if clip {
                    (x.clamp(0, w - 1), y.clamp(0, h - 1))
                } else {
                    (x, y)
                }
            })
            .collect::<Vec<_>>();
        let pts = np.call_method1("asarray", (coords, &dtype))?;
        let hole = clip && p.hasattr("is_hole")? && p.getattr("is_hole")?.is_truthy()?;
        let value = if !clip {
            255
        } else if hole {
            0
        } else {
            1
        };
        paint.call1((&mask, vec![pts], value))?;
        any_outer |= !hole;
    }
    Ok((!clip || any_outer).then_some(mask))
}

#[pyfunction]
fn metal_clip<'py>(
    py: Python<'py>,
    shape: (i64, i64),
    polygons: &Array<'py>,
) -> PyResult<Option<Array<'py>>> {
    fill(py, shape, polygons, Fill::Clip)
}
#[pyfunction]
fn polygon_fill<'py>(
    py: Python<'py>,
    shape: (i64, i64),
    polygons: &Array<'py>,
) -> PyResult<Option<Array<'py>>> {
    fill(py, shape, polygons, Fill::All)
}

#[pyfunction]
fn metal_overlay<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    mask: &Array<'py>,
    polygons: &Array<'py>,
    opacity: f64,
) -> PyResult<Array<'py>> {
    let cv = py.import("cv2")?;
    let np = py.import("numpy")?;
    let mut vis = np.call_method1("asarray", (image,))?;
    if vis.getattr("ndim")?.eq(2)? {
        vis = as_bgr(py, &vis)?;
    }
    let binary = np
        .call_method1("greater", (mask, 0))?
        .call_method1("astype", (np.getattr("uint8")?,))?;
    if let Some(clip) = metal_clip(py, shape2(&binary)?, polygons)? {
        np.call_method1("multiply", (&binary, clip, &binary))?;
    }
    let tint = np.call_method1("zeros_like", (&vis,))?;
    for (channel, factor) in [(1, 200), (0, 40)] {
        tint.set_item(
            (PyEllipsis::get(py), channel),
            binary.call_method1("__mul__", (factor,))?,
        )?;
    }
    let alpha = 0.55 * opacity;
    let result = cv.call_method1("addWeighted", (vis, 1. - alpha, tint, alpha, 0))?;
    for item in polygons.try_iter()? {
        let p = item?;
        if !p.hasattr("category")? || !p.getattr("category")?.eq("metal_wide_gradient")? {
            continue;
        }
        let points = p.getattr("points")?;
        if points.len()? < 2 {
            continue;
        }
        let pts = np.call_method1("asarray", (points, np.getattr("int32")?))?;
        cv.call_method1("polylines", (&result, vec![pts], true, (255, 120, 40), 2))?;
    }
    Ok(result)
}

#[pyfunction]
fn conductor_properties(py: Python<'_>, points: Vec<Point>) -> PyResult<Properties> {
    let n = points.len();
    let (center, rect, angle, hull) = if n >= 3 {
        let cv = py.import("cv2")?;
        let np = py.import("numpy")?;
        let pts = np.call_method1("asarray", (points.as_slice(), np.getattr("float32")?))?;
        let (center, (w, h), angle): (Point, Point, f64) =
            cv.call_method1("minAreaRect", (&pts,))?.extract()?;
        let hull = cv
            .call_method1("contourArea", (cv.call_method1("convexHull", (&pts,))?,))?
            .extract::<f64>()?
            .abs();
        (
            center,
            (w, h),
            (angle + if w >= h { 0. } else { 90. }).rem_euclid(180.),
            hull,
        )
    } else {
        let count = n.max(1) as f64;
        (
            (
                points.iter().map(|p| p.0).sum::<f64>() / count,
                points.iter().map(|p| p.1).sum::<f64>() / count,
            ),
            (0., 0.),
            0.,
            0.,
        )
    };
    let (area, perimeter, bbox) = crate::geometry::polygon_metrics(points)?;
    let (w, h) = if n >= 3 {
        rect
    } else {
        (bbox.2 as f64, bbox.3 as f64)
    };
    let (length, width) = (w.max(h), w.min(h));
    let ratio = |num: f64, den: f64| if den > 1e-9 { num / den } else { 0. };
    let circularity = if perimeter > 1e-9 {
        4. * std::f64::consts::PI * area / (perimeter * perimeter)
    } else {
        0.
    };
    Ok((
        area,
        perimeter,
        bbox,
        center,
        (length, width),
        angle,
        ratio(length, width),
        circularity,
        ratio(area, hull),
        ratio(area, bbox.2 as f64 * bbox.3 as f64),
    ))
}

#[pyfunction]
fn closest_debug<'py>(rect: Rect, candidates: &Array<'py>) -> PyResult<Option<Array<'py>>> {
    let (x, y, w, h) = rect;
    if w == 0. && h == 0. {
        return Ok(None);
    }
    let mut best = None;
    let mut rank = None;
    for (i, candidate) in candidates.try_iter()?.enumerate() {
        let item = candidate?;
        if !item.hasattr("bbox")? {
            continue;
        }
        let bbox = item.getattr("bbox")?;
        if bbox.is_none() || bbox.len()? != 4 {
            continue;
        }
        let (mut a, mut b, mut u, mut v) = bbox.extract::<Rect>()?;
        if u < 0. {
            a += u;
            u = -u;
        }
        if v < 0. {
            b += v;
            v = -v;
        }
        if u == 0. && v == 0. {
            continue;
        }
        let overlap =
            ((x + w).min(a + u) - x.max(a)).max(0.) * ((y + h).min(b + v) - y.max(b)).max(0.);
        let dist = (x + w / 2. - (a + u / 2.)).powi(2) + (y + h / 2. - (b + v / 2.)).powi(2);
        if overlap <= 0. && dist > (1.5 * w.max(h).max(u).max(v).max(1.)).powi(2) {
            continue;
        }
        let accepted = item.hasattr("accepted")? && item.getattr("accepted")?.is_truthy()?;
        let key = (accepted, overlap > 0., overlap, -dist - i as f64 * 1e-9);
        if rank.is_none_or(|r| key > r) {
            rank = Some(key);
            best = Some(item);
        }
    }
    Ok(best)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(as_bgr, m)?)?;
    m.add_function(wrap_pyfunction!(scale_preview, m)?)?;
    m.add_function(wrap_pyfunction!(debug_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(metal_debug_image, m)?)?;
    m.add_function(wrap_pyfunction!(gradient_preview, m)?)?;
    m.add_function(wrap_pyfunction!(metal_clip, m)?)?;
    m.add_function(wrap_pyfunction!(metal_overlay, m)?)?;
    m.add_function(wrap_pyfunction!(polygon_fill, m)?)?;
    m.add_function(wrap_pyfunction!(conductor_properties, m)?)?;
    m.add_function(wrap_pyfunction!(closest_debug, m)?)
}
