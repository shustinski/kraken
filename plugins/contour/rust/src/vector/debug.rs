use super::finalize::vector_finalize;
use super::helpers::*;
use super::vector_adaptive;
use super::width::vector_width;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
pub fn vector_debug(
    py: Python<'_>,
    mask: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
    polygons: &Bound<'_, PyAny>,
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
    let found =
        cv.getattr("findContours")?
            .call1((binary.call_method0("copy")?, &retrieval, &chain))?;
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
    let use_dense = chain.extract::<i32>()? == 2 && number(config, "epsilon")? > 0.;
    let dense = if use_dense {
        cv.getattr("findContours")?
            .call1((binary.call_method0("copy")?, retrieval, 1))?
            .get_item(0)?
    } else {
        py.None().into_bound(py)
    };
    let parents: Vec<i64> = if hierarchy.is_none() {
        vec![-1; contours.len()?]
    } else {
        hierarchy
            .get_item(0)?
            .try_iter()?
            .map(|r| r?.get_item(3)?.extract())
            .collect::<PyResult<_>>()?
    };
    let mut areas = Vec::new();
    for c in contours.try_iter()? {
        let c = c?;
        areas.push(if c.is_none() {
            0.
        } else {
            cv.getattr("contourArea")?
                .call1((c,))?
                .extract::<f64>()?
                .abs()
        });
    }
    let accepted_boxes = polygons
        .try_iter()?
        .map(|p| p?.getattr("bbox")?.extract::<Bbox>())
        .collect::<PyResult<Vec<_>>>()?;
    let via = config.getattr("object_type")?.extract::<String>()? == "via"
        || config.getattr("output_mode")?.extract::<String>()? == "box";
    let candidate_type = py
        .import("contour.application.processing")?
        .getattr("ContourDebugCandidate")?;
    for (index, c) in contours.try_iter()?.enumerate() {
        let c = c?;
        if index & 7 == 0 {
            cancel.call0()?;
        }
        if c.is_none() || c.len()? < 3 {
            continue;
        }
        let raw =
            vector_raw(py, &c, index, chain.extract()?, &dense, use_dense, false)?.into_bound(py);
        let mut epsilon = number(config, "epsilon")?;
        if config.getattr("epsilon_relative")?.is_truthy()? {
            epsilon *= cv
                .getattr("arcLength")?
                .call1((&raw, true))?
                .extract::<f64>()?;
        }
        let approx = if epsilon > 0. {
            vector_adaptive(
                py,
                &raw,
                epsilon,
                config.getattr("preserve_corners")?.extract()?,
            )?
            .into_bound(py)
        } else {
            c.clone()
        };
        let coords = super::contour_points(py, &approx)?;
        let Some(points) = vector_finalize(py, coords, &raw, (h, w), config)? else {
            continue;
        };
        if points.len() < 3 {
            continue;
        }
        let (area, perimeter, bbox) = crate::geometry::polygon_metrics(points.clone())?;
        let (x, y, bw, bh) = bbox;
        let (width, width_method) = vector_width(py, &binary, &c, 20.)?;
        let roundness = if via {
            vector_roundness(py, &c, bw, bh)?
        } else {
            0.
        };
        let mut reason = "";
        if points.len() < (3.max(config.getattr("min_points")?.extract::<i64>()?) as usize) {
            reason = "min_points";
        } else if area <= 0. || perimeter <= 0. {
            reason = "empty_geometry";
        } else if number(config, "min_area")? > 0. && area < number(config, "min_area")? {
            reason = "min_area";
        } else if exceeds(config, "max_area", area)? {
            reason = "max_area";
        } else if perimeter < number(config, "min_perimeter")? {
            reason = "min_perimeter";
        } else if exceeds(config, "max_perimeter", perimeter)? {
            reason = "max_perimeter";
        } else if (bw as f64) < number(config, "min_bbox_width")? {
            reason = "min_bbox_width";
        } else if exceeds(config, "max_bbox_width", bw as f64)? {
            reason = "max_bbox_width";
        } else if (bh as f64) < number(config, "min_bbox_height")? {
            reason = "min_bbox_height";
        } else if exceeds(config, "max_bbox_height", bh as f64)? {
            reason = "max_bbox_height";
        } else if via && !vector_via_size(bw, bh, config)? {
            reason = "via_size";
        } else if via && roundness < number(config, "via_min_roundness")? {
            reason = "roundness";
        } else {
            let aspect = bw as f64 / bh.max(1) as f64;
            if aspect < number(config, "min_aspect_ratio")? {
                reason = "min_aspect_ratio";
            } else if exceeds(config, "max_aspect_ratio", aspect)? {
                reason = "max_aspect_ratio";
            } else if config.getattr("exclude_border_touching")?.is_truthy()?
                && (x <= 0 || y <= 0 || x + bw >= w || y + bh >= h)
            {
                reason = "border";
            } else {
                let parent = parents[index];
                let mut p = parent;
                let mut depth = 0;
                while p >= 0 {
                    depth += 1;
                    p = parents[p as usize];
                }
                if (depth as f64) < number(config, "min_hierarchy_depth")? {
                    reason = "min_hierarchy_depth";
                } else if exceeds(config, "max_hierarchy_depth", depth as f64)? {
                    reason = "max_hierarchy_depth";
                } else {
                    let hull = cv.getattr("convexHull")?.call1((approx,))?;
                    let hull_area = if !hull.is_none() && hull.len()? >= 3 {
                        cv.getattr("contourArea")?
                            .call1((hull,))?
                            .extract::<f64>()?
                            .abs()
                    } else {
                        0.
                    };
                    let solidity = if hull_area > 0. { area / hull_area } else { 0. };
                    let extent = area / (bw * bh).max(1) as f64;
                    let hole = depth % 2 != 0;
                    if solidity < number(config, "min_solidity")? {
                        reason = "min_solidity";
                    } else if extent < number(config, "min_extent")? {
                        reason = "min_extent";
                    } else if hole && area < number(config, "min_inner_hole_area")? {
                        reason = "min_inner_hole_area";
                    } else if !config.getattr("max_hole_area_ratio")?.is_none()
                        && hole
                        && parent != -1
                    {
                        let parent_area = areas[parent as usize];
                        if parent_area > 0.
                            && exceeds(config, "max_hole_area_ratio", area / parent_area)?
                        {
                            reason = "max_hole_area_ratio";
                        }
                    } else if number(config, "min_polygon_width_px")? > 0.
                        && !hole
                        && width < number(config, "min_polygon_width_px")?
                    {
                        reason = "min_polygon_width";
                    }
                }
            }
        }
        let accepted = reason.is_empty()
            && accepted_boxes
                .iter()
                .any(|&b| vector_overlap(bbox, b) || vector_center_inside(bbox, b));
        if reason.is_empty() {
            reason = if accepted {
                "accepted"
            } else {
                "overlap_suppressed"
            };
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("contour_index", index)?;
        kwargs.set_item("bbox", bbox)?;
        kwargs.set_item("area", area)?;
        kwargs.set_item("perimeter", perimeter)?;
        kwargs.set_item("roundness", roundness)?;
        kwargs.set_item("effective_width", width)?;
        kwargs.set_item("width_metric", width_method)?;
        let candidate = candidate_type.call((), Some(&kwargs))?;
        candidate.setattr("accepted", accepted)?;
        candidate.setattr("reason", reason)?;
        output.append(candidate)?;
    }
    Ok(output.into_any().unbind())
}
