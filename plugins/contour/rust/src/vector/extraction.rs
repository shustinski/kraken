use super::finalize::Finalization;
use super::helpers::*;
use super::matching::{vector_fixed_via, vector_suppress_vias};
use super::width::vector_width;
use super::{contour_points, vector_adaptive, Point};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySlice};
use std::collections::BTreeMap;
use std::collections::HashMap;

fn label_bounds<T: Element + Copy + Into<i64>>(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    width: usize,
) -> PyResult<BTreeMap<i64, (usize, usize, usize, usize)>> {
    let buffer = PyBuffer::<T>::get(labels)?;
    let values = buffer
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Expected contiguous labels"))?;
    let mut bounds: BTreeMap<i64, (usize, usize, usize, usize)> = BTreeMap::new();
    for (i, value) in values.iter().enumerate() {
        let label = value.get().into();
        if label <= 0 {
            continue;
        }
        let x = i % width;
        let y = i / width;
        bounds
            .entry(label)
            .and_modify(|b| {
                b.0 = b.0.min(x);
                b.1 = b.1.min(y);
                b.2 = b.2.max(x);
                b.3 = b.3.max(y);
            })
            .or_insert((x, y, x, y));
    }
    Ok(bounds)
}

#[pyfunction]
pub fn vector_extract_instances(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let shape = labels.getattr("shape")?.extract::<(usize, usize)>()?;
    let np = py.import("numpy")?;
    let dtype = labels.getattr("dtype")?;
    let is_i32 = dtype.getattr("kind")?.extract::<String>()? == "i"
        && dtype.getattr("itemsize")?.extract::<usize>()? == 4;
    let storage = np
        .getattr("ascontiguousarray")?
        .call1((labels, np.getattr(if is_i32 { "int32" } else { "int64" })?))?;
    let bounds = if is_i32 {
        label_bounds::<i32>(py, &storage, shape.1)?
    } else {
        label_bounds::<i64>(py, &storage, shape.1)?
    };
    let result = PyList::empty(py);
    let mut next_id = 1;
    for (label, (x0, y0, x1, y1)) in bounds {
        let roi = storage.get_item((
            PySlice::new(py, y0 as isize, (y1 + 1) as isize, 1),
            PySlice::new(py, x0 as isize, (x1 + 1) as isize, 1),
        ))?;
        let mask = np
            .getattr("equal")?
            .call1((roi, label))?
            .call_method1("astype", (np.getattr("uint8")?,))?;
        mask.call_method1("__imul__", (255,))?;
        let polygons = vector_extract(py, &mask, config)?.into_bound(py);
        let mut ids = HashMap::new();
        for (i, p) in polygons.try_iter()?.enumerate() {
            ids.insert(p?.getattr("id")?.extract::<i64>()?, next_id + i);
        }
        for p in polygons.try_iter()? {
            let p = p?;
            let parent = p.getattr("parent_id")?;
            let id = p.getattr("id")?.extract::<i64>()?;
            p.setattr("id", ids[&id])?;
            p.setattr(
                "parent_id",
                if parent.is_none() {
                    None
                } else {
                    ids.get(&parent.extract::<i64>()?).copied()
                },
            )?;
            let points = p.getattr("points")?.extract::<Vec<(f64, f64)>>()?;
            p.setattr(
                "points",
                points
                    .into_iter()
                    .map(|(x, y)| (x + x0 as f64, y + y0 as f64))
                    .collect::<Vec<_>>(),
            )?;
            let (x, y, w, h) = p.getattr("bbox")?.extract::<(i64, i64, i64, i64)>()?;
            p.setattr("bbox", (x + x0 as i64, y + y0 as i64, w, h))?;
            result.append(p)?;
        }
        next_id += polygons.len()?;
    }
    Ok(result.into_any().unbind())
}

#[pyfunction]
pub fn vector_extract(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let module = py.import("contour.contour_extractor")?;
    let cv = py.import("cv2")?;
    let binary = py
        .import("contour.utils")?
        .getattr("ensure_binary_mask")?
        .call1((mask,))?;
    let shape = binary.getattr("shape")?;
    let h = shape.get_item(0)?.extract::<i64>()?;
    let w = shape.get_item(1)?.extract::<i64>()?;
    let retrieval = module.getattr("RETRIEVAL_MODE_MAP")?.call_method1(
        "get",
        (
            config.getattr("retrieval_mode")?,
            cv.getattr("RETR_EXTERNAL")?,
        ),
    )?;
    let chain = module.getattr("APPROXIMATION_MODE_MAP")?.call_method1(
        "get",
        (
            config.getattr("approximation_mode")?,
            cv.getattr("CHAIN_APPROX_SIMPLE")?,
        ),
    )?;
    let found = cv
        .getattr("findContours")?
        .call1((&binary, &retrieval, &chain))?;
    let contours = found.get_item(0)?;
    let hierarchy = found.get_item(1)?;
    let output = PyList::empty(py);
    if contours.len()? == 0 {
        return Ok(output.into_any().unbind());
    }
    let cancel = py
        .import("contour.application.preview_cancellation")?
        .getattr("raise_if_preview_cancelled")?;
    cancel.call0()?;
    let chain_id = chain.extract::<i32>()?;
    let epsilon_setting = number(config, "epsilon")?;
    let use_dense =
        chain_id == cv.getattr("CHAIN_APPROX_SIMPLE")?.extract::<i32>()? && epsilon_setting > 0.;
    let dense = if use_dense {
        cv.getattr("findContours")?
            .call1((&binary, &retrieval, cv.getattr("CHAIN_APPROX_NONE")?))?
            .get_item(0)?
    } else {
        py.None().into_bound(py)
    };
    let aligned = !dense.is_none() && dense.len()? == contours.len()?;
    let parents: Vec<i64> = if hierarchy.is_none() {
        vec![-1; contours.len()?]
    } else {
        hierarchy
            .get_item(0)?
            .try_iter()?
            .map(|row| row?.get_item(3)?.extract())
            .collect::<PyResult<_>>()?
    };
    let mut depths = Vec::with_capacity(parents.len());
    for i in 0..parents.len() {
        let mut depth = 0;
        let mut p = parents[i];
        while p >= 0 {
            depth += 1;
            p = parents[p as usize];
        }
        depths.push(depth);
    }
    // Config is fixed for a frame. Extract filters once outside the contour loop.
    let finalization = Finalization::read(config)?;
    let via = finalization.via;
    let has_children = parents.iter().any(|p| *p >= 0);
    let minimum = MinimumSize::read(config, has_children)?;
    let limit = |name: &str| -> PyResult<f64> {
        Ok(config
            .getattr(name)?
            .extract::<Option<f64>>()?
            .unwrap_or(f64::INFINITY))
    };
    let max_area = limit("max_area")?;
    let max_perimeter = limit("max_perimeter")?;
    let max_width = limit("max_bbox_width")?;
    let max_height = limit("max_bbox_height")?;
    let max_aspect = limit("max_aspect_ratio")?;
    let max_depth = limit("max_hierarchy_depth")?;
    let hole_ratio = config
        .getattr("max_hole_area_ratio")?
        .extract::<Option<f64>>()?;
    let need_parent_area = has_children && hole_ratio.is_some();
    let min_solidity = number(config, "min_solidity")?;
    let min_extent = number(config, "min_extent")?;
    let min_width = number(config, "min_polygon_width_px")?;
    let min_depth = number(config, "min_hierarchy_depth")?;
    let min_aspect = number(config, "min_aspect_ratio")?;
    let min_points = 3.max(config.getattr("min_points")?.extract::<i64>()?) as usize;
    let exclude_border = config.getattr("exclude_border_touching")?.is_truthy()?;
    let relative = config.getattr("epsilon_relative")?.is_truthy()?;
    let preserve = config.getattr("preserve_corners")?.extract::<bool>()?;
    let mut areas = HashMap::new();
    let mut kept: Vec<(usize, i64, Vec<Point>, f64, f64, Bbox)> = Vec::new();
    for (i, contour) in contours.try_iter()?.enumerate() {
        let contour = contour?;
        if i & 7 == 0 {
            cancel.call0()?;
        }
        if contour.is_none() || contour.len()? < 3 {
            continue;
        }
        if need_parent_area {
            areas.insert(
                i,
                cv.getattr("contourArea")?
                    .call1((&contour,))?
                    .extract::<f64>()?
                    .abs(),
            );
        }
        if minimum.rejects(&cv, &contour, depths[i] % 2 != 0)? {
            continue;
        }
        let raw = vector_raw(py, &contour, i, chain_id, &dense, use_dense, aligned)?.into_bound(py);
        let mut epsilon = epsilon_setting;
        if relative {
            epsilon *= cv
                .getattr("arcLength")?
                .call1((&raw, true))?
                .extract::<f64>()?;
        }
        let approx = if epsilon > 0. {
            vector_adaptive(py, &raw, epsilon, preserve)?.into_bound(py)
        } else {
            contour.clone()
        };
        let coords = contour_points(py, &approx)?;
        let Some(points) = finalization.apply(py, coords, &raw, (h, w), config)? else {
            continue;
        };
        if points.len() < min_points {
            continue;
        }
        let (area, perimeter, bbox) = crate::geometry::metrics(&points)?;
        let (x, y, bw, bh) = bbox;
        if area <= 0.
            || perimeter <= 0.
            || area < minimum.area
            || area > max_area
            || perimeter < minimum.perimeter
            || perimeter > max_perimeter
            || (bw as f64) < minimum.width
            || bw as f64 > max_width
            || (bh as f64) < minimum.height
            || bh as f64 > max_height
        {
            continue;
        }
        let mut out_bbox = bbox;
        if via {
            if !vector_via_size(bw, bh, config)? {
                continue;
            }
            if vector_roundness(py, &contour, bw, bh)? < number(config, "via_min_roundness")? {
                continue;
            }
            if config.getattr("via_size_mode")?.extract::<String>()? == "fixed" {
                let Some(matched) = vector_fixed_via(
                    bbox,
                    config.getattr("fixed_via_widths")?.extract()?,
                    config.getattr("fixed_via_heights")?.extract()?,
                ) else {
                    continue;
                };
                out_bbox = matched;
            }
        }
        let aspect = bw as f64 / bh.max(1) as f64;
        if aspect < min_aspect || aspect > max_aspect {
            continue;
        }
        if exclude_border && (x <= 0 || y <= 0 || x + bw >= w || y + bh >= h) {
            continue;
        }
        let depth = depths[i];
        let parent = parents[i];
        let hole = depth % 2 != 0;
        if (depth as f64) < min_depth || depth as f64 > max_depth {
            continue;
        }
        if min_solidity > 0. {
            let arr = crate::geometry::point_array(py, &points, "float32", |v| v as f32)?
                .call_method1("reshape", (-1, 1, 2))?;
            let hull = cv.getattr("convexHull")?.call1((arr,))?;
            let hull_area = if !hull.is_none() && hull.len()? >= 3 {
                cv.getattr("contourArea")?
                    .call1((hull,))?
                    .extract::<f64>()?
                    .abs()
            } else {
                0.
            };
            let solidity = if hull_area > 0. { area / hull_area } else { 0. };
            if solidity < min_solidity {
                continue;
            }
        }
        if area / ((bw * bh).max(1) as f64) < min_extent {
            continue;
        }
        if hole && area < minimum.inner {
            continue;
        }
        if hole && parent != -1 {
            let pa = *areas.get(&(parent as usize)).unwrap_or(&0.);
            if pa > 0. && hole_ratio.is_some_and(|limit| area / pa > limit) {
                continue;
            }
        }
        if min_width > 0. && !hole {
            let width = vector_width(py, &binary, &contour, 20.)?.0;
            if width < min_width {
                continue;
            }
        }
        kept.push((i, parent, points, area, perimeter, out_bbox));
    }
    let ids: HashMap<usize, usize> = kept.iter().enumerate().map(|(i, k)| (k.0, i + 1)).collect();
    let polygon_type = py.import("contour.domain")?.getattr("PolygonData")?;
    for (j, (i, parent, points, area, perimeter, bbox)) in kept.into_iter().enumerate() {
        let (points, area, perimeter, bbox) = if via {
            let points = vector_box_points(bbox);
            let (area, perimeter, bbox) = crate::geometry::metrics(&points)?;
            (points, area, perimeter, bbox)
        } else {
            (points, area, perimeter, bbox)
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("id", j + 1)?;
        // Finalization returned integer pixel coordinates. Do not send
        // floats through the Python constructor and back into Rust again.
        kwargs.set_item(
            "points",
            PyList::new(py, points.iter().map(|&(x, y)| (x as i64, y as i64)))?,
        )?;
        kwargs.set_item("_points_normalized", true)?;
        kwargs.set_item("is_hole", !via && depths[i] % 2 != 0)?;
        kwargs.set_item(
            "parent_id",
            if !via && parent >= 0 {
                ids.get(&(parent as usize)).copied()
            } else {
                None
            },
        )?;
        kwargs.set_item("category", if via { "via" } else { "conductor" })?;
        kwargs.set_item("shape_hint", if via { "box" } else { "polygon" })?;
        kwargs.set_item("area", area)?;
        kwargs.set_item("perimeter", perimeter)?;
        kwargs.set_item("bbox", bbox)?;
        output.append(polygon_type.call((), Some(&kwargs))?)?;
    }
    if via {
        vector_suppress_vias(py, &output)
    } else {
        Ok(output.into_any().unbind())
    }
}
