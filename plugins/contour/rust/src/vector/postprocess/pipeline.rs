use super::super::helpers::number;
use super::actions::pp_topology_edit;
use super::diagnostics::{pp_signature, pp_signatures};
use super::edits::*;
use super::filters::*;
use super::merge::*;
use super::spikes::*;
use super::*;

#[pyfunction]
pub fn pp_editor(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    frame: Option<(i64, i64)>,
    merge: bool,
) -> PyResult<(Py<PyAny>, bool)> {
    let before = pp_signatures(py, polygons)?.into_bound(py);
    let mut work = clones(py, polygons)?.into_bound(py);
    work = pp_drop_invalid(py, &work)?.into_bound(py);
    work = pp_collapse_all(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    for p in objects(&work)? {
        pp_refresh(&p)?;
    }
    let (w, h) = frame.unwrap_or((0, 0));
    if settings.getattr("clip_to_frame_on_sync")?.is_truthy()? && w > 1 && h > 1 {
        work = pp_clip(py, &work, w, h)?.into_bound(py);
    }
    work = pp_dissolve_holes(py, &work, number(settings, "min_hole_area_to_remove_px2")?)?
        .into_bound(py);
    work =
        pp_spikes_all(py, &work, number(settings, "min_spike_interior_angle_deg")?)?.into_bound(py);
    work = pp_collapse_all(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    work = pp_drop_small(py, &work, number(settings, "min_outer_area_px2")?, None)?.into_bound(py);
    work = pp_drop_triangles(
        py,
        &work,
        settings
            .getattr("drop_three_vertex_triangle_artifacts")?
            .extract()?,
        number(settings, "min_outer_area_px2")?,
        None,
    )?
    .into_bound(py);
    work = pp_drop_invalid(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    if merge {
        work = pp_merge(py, &work, None)?.into_bound(py);
    }
    work = pp_drop_invalid(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let changed = !before.eq(pp_signatures(py, &work)?.into_bound(py))?;
    Ok((work.unbind(), changed))
}
#[pyfunction]
pub fn pp_navigation(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    w: i64,
    h: i64,
    settings: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, bool)> {
    let before = pp_signatures(py, polygons)?.into_bound(py);
    let mut work = clones(py, polygons)?.into_bound(py);
    work = pp_drop_invalid(py, &work)?.into_bound(py);
    work = pp_collapse_all(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    if settings.getattr("clip_to_frame_on_sync")?.is_truthy()? && w > 1 && h > 1 {
        work = pp_clip(py, &work, w, h)?.into_bound(py);
    }
    work = pp_dissolve_holes(py, &work, number(settings, "min_hole_area_to_remove_px2")?)?
        .into_bound(py);
    work =
        pp_spikes_all(py, &work, number(settings, "min_spike_interior_angle_deg")?)?.into_bound(py);
    work = pp_collapse_all(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    work = pp_drop_small(py, &work, number(settings, "min_outer_area_px2")?, None)?.into_bound(py);
    work = pp_drop_triangles(
        py,
        &work,
        settings
            .getattr("drop_three_vertex_triangle_artifacts")?
            .extract()?,
        number(settings, "min_outer_area_px2")?,
        None,
    )?
    .into_bound(py);
    work = pp_drop_invalid(py, &work)?.into_bound(py);
    work = pp_filter_usable(py, &work)?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let changed = !before.eq(pp_signatures(py, &work)?.into_bound(py))?;
    Ok((work.unbind(), changed))
}
#[pyfunction]
pub fn pp_layer_patch(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    changed: HashSet<i64>,
    frame: Option<(i64, i64)>,
    merge: bool,
) -> PyResult<(Py<PyAny>, bool)> {
    if changed.is_empty() {
        return pp_editor(py, polygons, settings, frame, merge);
    }
    let mut work = list(py, objects(polygons)?)?.into_bound(py);
    let mut affected = pp_affected_ids(py, &work, changed.clone())?;
    let count = work.len()?;
    work = pp_invalid_scoped(py, &work, affected.clone())?.into_bound(py);
    work = pp_collapse_scoped(py, &work, &PySet::new(py, &affected)?)?
        .0
        .into_bound(py);
    work = pp_usable_scoped(py, &work, affected.clone())?.into_bound(py);
    for p in objects(&work)? {
        if affected.contains(&id(&p)?) {
            pp_refresh(&p)?;
        }
    }
    let (w, h) = frame.unwrap_or((0, 0));
    if settings.getattr("clip_to_frame_on_sync")?.is_truthy()? && w > 1 && h > 1 {
        work = pp_clip(py, &work, w, h)?.into_bound(py);
        affected = pp_affected_ids(py, &work, changed)?;
    }
    work = pp_dissolve_holes_scoped(
        py,
        &work,
        number(settings, "min_hole_area_to_remove_px2")?,
        affected.clone(),
    )?
    .into_bound(py);
    work = pp_spikes_scoped(
        py,
        &work,
        number(settings, "min_spike_interior_angle_deg")?,
        &PySet::new(py, &affected)?,
    )?
    .into_bound(py);
    work = pp_collapse_scoped(py, &work, &PySet::new(py, &affected)?)?
        .0
        .into_bound(py);
    work = pp_usable_scoped(py, &work, affected.clone())?.into_bound(py);
    work = pp_drop_small(
        py,
        &work,
        number(settings, "min_outer_area_px2")?,
        Some(affected.clone()),
    )?
    .into_bound(py);
    work = pp_drop_triangles(
        py,
        &work,
        settings
            .getattr("drop_three_vertex_triangle_artifacts")?
            .extract()?,
        number(settings, "min_outer_area_px2")?,
        Some(affected.clone()),
    )?
    .into_bound(py);
    work = pp_invalid_scoped(py, &work, affected.clone())?.into_bound(py);
    work = pp_usable_scoped(py, &work, affected.clone())?.into_bound(py);
    if merge {
        work = pp_merge(py, &work, None)?.into_bound(py);
    }
    work = pp_invalid_scoped(py, &work, affected.clone())?.into_bound(py);
    work = pp_usable_scoped(py, &work, affected.clone())?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let changed = work.len()? != count || !affected.is_empty();
    Ok((work.unbind(), changed))
}
#[pyfunction]
pub fn pp_scoped(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let points = target.getattr("points")?.extract::<Vec<Point>>()?;
    if points.len() < 3 || !points.into_iter().all(pp_finite) {
        return Ok(py.None());
    }
    pp_refresh(target)?;
    let mut work = list(py, vec![target.call_method0("clone")?])?.into_bound(py);
    if hole(target)? {
        work = pp_filter_usable(py, &work)?.into_bound(py);
    } else {
        work = pp_dissolve_holes(py, &work, number(settings, "min_hole_area_to_remove_px2")?)?
            .into_bound(py);
        work = pp_filter_usable(py, &work)?.into_bound(py);
        work =
            pp_drop_small(py, &work, number(settings, "min_outer_area_px2")?, None)?.into_bound(py);
        work = pp_drop_triangles(
            py,
            &work,
            settings
                .getattr("drop_three_vertex_triangle_artifacts")?
                .extract()?,
            number(settings, "min_outer_area_px2")?,
            None,
        )?
        .into_bound(py);
    }
    Ok(if work.len()? == 0 {
        py.None()
    } else {
        work.get_item(0)?.unbind()
    })
}
#[pyfunction]
pub fn pp_changed_edit(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    pid: Option<i64>,
) -> PyResult<(Py<PyAny>, bool, bool)> {
    let Some(pid) = pid else {
        return Ok((clones(py, polygons)?, true, false));
    };
    let Some(original) = first(polygons, pid)? else {
        return Ok((clones(py, polygons)?, true, false));
    };
    let before = pp_signature(py, &original)?.into_bound(py);
    let before_layer = pp_signatures(py, polygons)?.into_bound(py);
    let work = list(py, objects(polygons)?)?.into_bound(py);
    let mut work = pp_topology_edit(py, &work, HashSet::from([pid]))?.into_bound(py);
    let Some(trial) = first(&work, pid)? else {
        work = pp_drop_orphans(py, &work)?.into_bound(py);
        let mut usable = work.len()? > 0;
        for p in objects(&work)? {
            if !pp_usable(p.getattr("points")?.extract()?) {
                usable = false;
                break;
            }
        }
        if !usable {
            return Ok((clones(py, polygons)?, false, false));
        }
        let changed = !before_layer.eq(pp_signatures(py, &work)?.into_bound(py))?;
        return Ok((work.unbind(), true, changed));
    };
    let replacement = pp_scoped(py, &trial, settings)?.into_bound(py);
    let trial_points = trial.getattr("points")?.extract::<Vec<Point>>()?;
    let duplicate = duplicate_closure(&trial_points, 3);
    let removed_closure = !replacement.is_none()
        && duplicate
        && replacement.getattr("points")?.len()? + 1 == trial_points.len();
    if replacement.is_none()
        || (replacement.getattr("points")?.len()? < trial_points.len() && !removed_closure)
    {
        return Ok((clones(py, polygons)?, false, false));
    }
    if removed_closure {
        let mut points = replacement.getattr("points")?.extract::<Vec<Point>>()?;
        points.push(points[0]);
        replacement.setattr("points", points)?;
        pp_refresh(&replacement)?;
    }
    replacement.setattr("id", trial.getattr("id")?)?;
    replacement.setattr("parent_id", trial.getattr("parent_id")?)?;
    work = pp_replace(py, &work, &replacement)?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let changed = !before.eq(pp_signature(py, &replacement)?.into_bound(py))?;
    Ok((work.unbind(), true, changed))
}
#[pyfunction]
pub fn pp_changed_only(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    pid: Option<i64>,
) -> PyResult<(Py<PyAny>, bool)> {
    let Some(pid) = pid else {
        return Ok((clones(py, polygons)?, false));
    };
    let by_id = polygon_map(py, polygons)?;
    let Some(target) = by_id.get_item(pid)? else {
        return Ok((clones(py, polygons)?, false));
    };
    let before = pp_signature(py, &target)?.into_bound(py);
    let mut work = clones(py, polygons)?.into_bound(py);
    let by_id = polygon_map(py, &work)?;
    let Some(target) = by_id.get_item(pid)? else {
        return Ok((work.unbind(), false));
    };
    let replacement = pp_scoped(py, &target, settings)?.into_bound(py);
    if replacement.is_none() {
        return Ok((clones(py, polygons)?, false));
    }
    replacement.setattr("id", target.getattr("id")?)?;
    replacement.setattr("parent_id", target.getattr("parent_id")?)?;
    work = pp_replace(py, &work, &replacement)?.into_bound(py);
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let changed = !before.eq(pp_signature(py, &replacement)?.into_bound(py))?;
    Ok((work.unbind(), changed))
}
#[pyfunction]
pub fn pp_after_vertex(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    pid: Option<i64>,
) -> PyResult<(Py<PyAny>, bool)> {
    let (work, accepted, mut changed) = pp_changed_edit(py, polygons, settings, pid)?;
    if !accepted {
        return Ok((clones(py, polygons)?, false));
    }
    let mut work = work.into_bound(py);
    let merge = settings.getattr("merge_overlapping_on_edit")?.is_truthy()?;
    if let Some(pid) = pid.filter(|_| merge) {
        let before = pp_signatures(py, &work)?.into_bound(py);
        let candidates = pp_near(py, &work, HashSet::from([pid]), false)?;
        work = pp_merge(py, &work, Some(candidates))?.into_bound(py);
        work = pp_drop_invalid(py, &work)?.into_bound(py);
        work = pp_filter_usable(py, &work)?.into_bound(py);
        work = pp_drop_orphans(py, &work)?.into_bound(py);
        if !before.eq(pp_signatures(py, &work)?.into_bound(py))? {
            changed = true;
        }
    }
    Ok((work.unbind(), changed))
}
#[pyfunction]
pub fn pp_vertex_edit(
    py: Python<'_>,
    polygons: &Bound<'_, PyAny>,
    settings: &Bound<'_, PyAny>,
    pid: i64,
    index: isize,
    point: Point,
) -> PyResult<(Py<PyAny>, bool, Option<i64>)> {
    let source = first(polygons, pid)?;
    let duplicate = if let Some(source) = source {
        duplicate_closure(&source.getattr("points")?.extract::<Vec<Point>>()?, 3)
    } else {
        false
    };
    let (work, moved) = pp_vertex_scoped(py, polygons, pid, index, point)?;
    if !moved {
        return Ok((list(py, objects(polygons)?)?, false, Some(pid)));
    }
    let (work, accepted, _) = pp_changed_edit(py, &work.into_bound(py), settings, Some(pid))?;
    if !accepted {
        return Ok((list(py, objects(polygons)?)?, false, Some(pid)));
    }
    let mut work = work.into_bound(py);
    if first(&work, pid)?.is_some() {
        work = pp_collapse_scoped(py, &work, &PySet::new(py, [pid])?)?
            .0
            .into_bound(py);
        if duplicate {
            let moved = first(&work, pid)?.ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "Edited polygon disappeared during collapse",
                )
            })?;
            let mut points = moved.getattr("points")?.extract::<Vec<Point>>()?;
            if !points.is_empty() && points.last() != points.first() {
                points.push(points[0]);
                moved.setattr("points", points)?;
                pp_refresh(&moved)?;
            }
        }
        if settings.getattr("merge_overlapping_on_edit")?.is_truthy()? {
            let before = pp_signatures(py, &work)?.into_bound(py);
            let candidates = pp_near(py, &work, HashSet::from([pid]), false)?;
            work = pp_merge(py, &work, Some(candidates))?.into_bound(py);
            work = pp_drop_invalid(py, &work)?.into_bound(py);
            work = pp_filter_usable(py, &work)?.into_bound(py);
            work = pp_drop_orphans(py, &work)?.into_bound(py);
            if !before.eq(pp_signatures(py, &work)?.into_bound(py))? && first(&work, pid)?.is_none()
            {
                let focus = pp_focus(py, polygons, pid, &work)?;
                return Ok((work.unbind(), true, focus));
            }
        }
        return Ok((work.unbind(), true, Some(pid)));
    }
    work = pp_drop_orphans(py, &work)?.into_bound(py);
    let focus = pp_focus(py, polygons, pid, &work)?;
    Ok((work.unbind(), true, focus))
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pp_editor, m)?)?;
    m.add_function(wrap_pyfunction!(pp_navigation, m)?)?;
    m.add_function(wrap_pyfunction!(pp_layer_patch, m)?)?;
    m.add_function(wrap_pyfunction!(pp_scoped, m)?)?;
    m.add_function(wrap_pyfunction!(pp_changed_edit, m)?)?;
    m.add_function(wrap_pyfunction!(pp_changed_only, m)?)?;
    m.add_function(wrap_pyfunction!(pp_after_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(pp_vertex_edit, m)?)?;
    Ok(())
}
