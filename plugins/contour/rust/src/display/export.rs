//! Raster exports and preview conversions share the installed OpenCV build.
use super::{overlays::as_bgr, pyramid_resize, Array};
use crate::image::{gray, masks::normalize_u8};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyList};

type Axis = (i64, i64);
type Shape = (i64, i64);
type Point = (f64, f64);

#[pyfunction]
fn display_gray<'py>(py: Python<'py>, data: &Array<'py>) -> PyResult<Array<'py>> {
    gray(&py.import("cv2")?, data)
}

#[pyfunction]
fn decoded_color<'py>(py: Python<'py>, data: &Array<'py>) -> PyResult<Array<'py>> {
    if matches!(
        data.getattr("shape")?.extract::<Vec<usize>>()?.as_slice(),
        [_, _, 4]
    ) {
        return as_bgr(py, data);
    }
    as_bgr(py, &normalize_u8(py, data)?)
}

#[pyfunction]
fn thumbnail_size(shape: Shape, target: Shape, cover: bool) -> Shape {
    let (height, width) = shape;
    if height <= 0 || width <= 0 {
        return (width, height);
    }
    let x = target.0 as f64 / width as f64;
    let y = target.1 as f64 / height as f64;
    let scale = if cover { x.max(y) } else { x.min(y).min(1.) };
    let side = |v: i64| (v as f64 * scale).round_ties_even().max(1.) as i64;
    (side(width), side(height))
}

#[pyfunction]
fn thumbnail<'py>(
    py: Python<'py>,
    data: &Array<'py>,
    target: Shape,
    cover: bool,
) -> PyResult<Array<'py>> {
    let (h, w) = super::overlays::shape2(data)?;
    let (nw, nh) = thumbnail_size((h, w), target, cover);
    if (nw, nh) == (w, h) {
        return Ok(data.clone());
    }
    pyramid_resize(py, data, (i32::try_from(nw)?, i32::try_from(nh)?))
}

#[pyfunction]
fn local_u8<'py>(py: Python<'py>, image: &Array<'py>) -> PyResult<Array<'py>> {
    let np = py.import("numpy")?;
    let data = np.call_method1("asarray", (image,))?;
    let dtype = np.getattr("uint8")?;
    if data.getattr("dtype")?.eq(&dtype)? {
        return Ok(data);
    }
    if !data.getattr("size")?.is_truthy()? {
        return data.call_method1("astype", (dtype,));
    }
    let values = data.call_method1("astype", (np.getattr("float32")?,))?;
    let lo = values.call_method0("min")?.extract::<f64>()?;
    let hi = values.call_method0("max")?.extract::<f64>()?;
    if hi <= lo {
        return np.call_method1("zeros_like", (values, dtype));
    }
    np.call_method1("subtract", (&values, lo, &values))?;
    np.call_method1("multiply", (&values, 255. / (hi - lo), &values))?;
    np.call_method1("clip", (&values, 0, 255, &values))?;
    values.call_method1("astype", (dtype,))
}

#[pyfunction]
fn box_angle(py: Python<'_>, points: Vec<Point>) -> PyResult<Option<f64>> {
    if points.len() < 3 {
        return Ok(None);
    }
    let np = py.import("numpy")?;
    let contour = np.call_method1("array", (points, np.getattr("float32")?))?;
    let angle = py
        .import("cv2")?
        .call_method1("minAreaRect", (contour,))?
        .get_item(2)?
        .extract::<f64>()?;
    Ok(angle.is_finite().then_some(angle))
}

#[pyfunction]
fn hit_box(x: f64, y: f64, w: f64, h: f64) -> (i64, i64, i64, i64) {
    (
        (x - w * 0.5).round_ties_even() as i64,
        (y - h * 0.5).round_ties_even() as i64,
        w.round_ties_even().max(1.) as i64,
        h.round_ties_even().max(1.) as i64,
    )
}

fn bounds(points: &[Axis]) -> PyResult<(Axis, Axis)> {
    let &(mut left, mut top) = points
        .first()
        .ok_or_else(|| PyValueError::new_err("Expected nonempty coordinates"))?;
    let (mut right, mut bottom) = (left, top);
    for &(x, y) in points {
        left = left.min(x);
        top = top.min(y);
        right = right.max(x);
        bottom = bottom.max(y);
    }
    Ok(((left, top), (right, bottom)))
}

#[pyfunction]
fn ellipse_geometry(points: Vec<Axis>) -> PyResult<(Axis, Axis)> {
    let ((x0, y0), (x1, y1)) = bounds(&points)?;
    let half = |v: f64| (v * 0.5).round_ties_even() as i64;
    Ok((
        (half(x0 as f64 + x1 as f64), half(y0 as f64 + y1 as f64)),
        (
            half(x1 as f64 - x0 as f64).max(1),
            half(y1 as f64 - y0 as f64).max(1),
        ),
    ))
}

#[pyfunction]
fn export_overlay<'py>(
    py: Python<'py>,
    image: &Array<'py>,
    polygons: &Array<'py>,
    settings: &Array<'py>,
    parse_color: &Array<'py>,
) -> PyResult<Array<'py>> {
    let np = py.import("numpy")?;
    let cv = py.import("cv2")?;
    let base = if image.getattr("ndim")?.eq(2)? {
        as_bgr(py, &normalize_u8(py, image)?)?
    } else {
        image.clone()
    };
    let overlay = base.call_method0("copy")?;
    let alpha = settings
        .getattr("fill_opacity")?
        .extract::<f64>()?
        .clamp(0., 1.);
    let width = settings
        .getattr("line_width")?
        .extract::<f64>()?
        .round_ties_even()
        .max(1.) as i64;
    let vertices = settings.getattr("show_vertices")?.is_truthy()?;
    let labels = settings.getattr("show_labels")?.is_truthy()?;
    let aa = cv.getattr("LINE_AA")?;
    let dtype = np.getattr("int32")?;
    let color = |field: &str| parse_color.call1((settings.getattr(field)?,));
    let mut colors: [Option<Array<'py>>; 2] = [None, None];
    let marker = if vertices {
        Some((
            color("vertex_color")?,
            (settings.getattr("vertex_size")?.extract::<f64>()? / 2.)
                .round_ties_even()
                .max(1.) as i64,
        ))
    } else {
        None
    };
    for polygon in polygons.try_iter()? {
        let p = polygon?;
        let raw = p.getattr("points")?;
        if raw.len()? < 3 {
            continue;
        }
        let points = raw.extract::<Vec<Point>>()?;
        let coords = points
            .iter()
            .map(|&(x, y)| (x as i64, y as i64))
            .collect::<Vec<_>>();
        let hole = p.getattr("is_hole")?.is_truthy()?;
        let slot = &mut colors[usize::from(hole)];
        if slot.is_none() {
            *slot = Some(color(if hole { "hole_color" } else { "external_color" })?);
        }
        let ink = slot.as_ref().expect("color initialized");
        let ellipse = p.getattr("shape_hint")?.eq("box")? || p.getattr("category")?.eq("via")?;
        let label_position = if labels {
            Some(bounds(&coords)?.0)
        } else {
            None
        };
        if ellipse {
            let (center, axes) = ellipse_geometry(coords)?;
            for thickness in [width, -1] {
                cv.call_method1(
                    "ellipse",
                    (&overlay, center, axes, 0., 0., 360., ink, thickness, &aa),
                )?;
            }
        } else {
            let pts = np.call_method1("asarray", (coords, &dtype))?;
            let contours = PyList::new(py, [pts])?;
            cv.call_method1("polylines", (&overlay, &contours, true, ink, width, &aa))?;
            cv.call_method1("fillPoly", (&overlay, contours, ink))?;
            if let Some((dot, size)) = &marker {
                for (x, y) in points {
                    cv.call_method1(
                        "circle",
                        (
                            &overlay,
                            (x.round_ties_even() as i64, y.round_ties_even() as i64),
                            *size,
                            dot,
                            -1,
                            &aa,
                        ),
                    )?;
                }
            }
        }
        if let Some((x, y)) = label_position {
            cv.call_method1(
                "putText",
                (
                    &overlay,
                    p.getattr("id")?.str()?,
                    (x, y - 4),
                    cv.getattr("FONT_HERSHEY_SIMPLEX")?,
                    0.45,
                    ink,
                    1,
                    &aa,
                ),
            )?;
        }
    }
    if alpha > 0. {
        cv.call_method1("addWeighted", (overlay, alpha, base, 1. - alpha, 0.))
    } else {
        Ok(overlay)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(display_gray, m)?)?;
    m.add_function(wrap_pyfunction!(decoded_color, m)?)?;
    m.add_function(wrap_pyfunction!(thumbnail_size, m)?)?;
    m.add_function(wrap_pyfunction!(thumbnail, m)?)?;
    m.add_function(wrap_pyfunction!(local_u8, m)?)?;
    m.add_function(wrap_pyfunction!(hit_box, m)?)?;
    m.add_function(wrap_pyfunction!(box_angle, m)?)?;
    m.add_function(wrap_pyfunction!(ellipse_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(export_overlay, m)?)
}
