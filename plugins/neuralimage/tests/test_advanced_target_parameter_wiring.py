"""Prove advanced target controls reach real target generation and trainer losses."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PyQt6.QtWidgets import QApplication

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services.workflow_mapper import build_workflow_parameters
from neuralimage.losses.distance_boundary import compute_distance_boundary_loss
from neuralimage.model.NeuralNetwork.model_train_and_recognition import TrainerProcess
from neuralimage.targets import registry
from neuralimage.targets.dataset_hooks import maybe_build_supervision_target
from neuralimage.view.settings_panel import SettingsPanel


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qapp, monkeypatch, tmp_path):
    monkeypatch.setenv('NEURALIMAGE_SETTINGS_DIR', str(tmp_path))
    widget = SettingsPanel()
    widget.model_type_init(['FrameUnet'])
    widget.set_model('FrameUnet')
    yield widget
    widget.close()
    widget.deleteLater()


def _mapped(panel):
    settings = SettingsState(model='FrameUnet', sem_segmentation_config=panel.get_sem_segmentation_config())
    _, training, _ = build_workflow_parameters(MainWindowState(work_mode='train_only'), settings)
    return training.supervision_targets


def _mask():
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[12:48, 12:48] = 1.0
    mask[27:34, :60] = 1.0
    mask[4:56, 28:35] = 1.0
    return mask


@pytest.mark.parametrize('key,target,output,first,second', [
    ('target_boundary_kernel', 'boundary', 'boundary', 1, 5),
    ('target_skeleton_iterations', 'skeleton', 'skeleton', 1, 0),
    ('target_sdf_clip', 'sdf', 'sdf', 4.0, 16.0),
    ('target_distance_clip', 'distance_transform', 'distance_transform', 4.0, 16.0),
    ('target_thickness_max', 'thickness', 'thickness', 8.0, 64.0),
    ('target_border_ignore', 'boundary', 'boundary__valid', 0, 8),
    ('geometry_corner_sigma', 'corner', 'corner', 0.5, 3.0),
    ('geometry_junction_degree', 'junction', 'junction', 3, 8),
    ('geometry_orientation_radius', 'orientation', 'orientation', 1, 8),
    ('geometry_orientation_radius', 'tangent', 'tangent', 1, 8),
    ('geometry_orientation_radius', 'curvature', 'curvature', 2, 10),
    ('geometry_border_ignore', 'orientation', 'orientation__valid', 0, 8),
])
def test_advanced_target_control_changes_dataset_output(panel, key, target, output, first, second):
    panel.sem_segmentation_controls[f'target_{target}'].setChecked(True)
    control = panel.sem_segmentation_controls[key]
    control.setValue(first)
    baseline = maybe_build_supervision_target(_mask(), _mapped(panel))[output]
    control.setValue(second)
    changed = maybe_build_supervision_target(_mask(), _mapped(panel))[output]
    difference = int(torch.count_nonzero(baseline != changed))
    print(f'{key}:{target} {first}->{second}: changed_values={difference}')
    assert difference > 0
    assert torch.isfinite(baseline).all() and torch.isfinite(changed).all()


def _trainer(supervision, loss='bce'):
    trainer = TrainerProcess.__new__(TrainerProcess)
    trainer._train_dataloader = SimpleNamespace(dataset=SimpleNamespace(_supervision_targets=supervision))
    trainer._loss_weighting_strategy = 'static'
    trainer._loss_function = loss
    trainer._loss_term_weights = {}
    trainer._dice_loss_weight = 0.5
    trainer._iou_loss_weight = 0.5
    trainer._hard_mining_params = SimpleNamespace(pixel_enabled=False)
    return trainer


def test_cldice_iterations_reach_actual_trainer_loss_without_auxiliary_heads(panel):
    labels = torch.from_numpy(_mask())[None, None]
    outputs = torch.full_like(labels, -2.0)
    outputs[:, :, 18:42, 18:42] = 2.0
    values = []
    for iterations in (1, 15):
        panel.sem_segmentation_controls['target_cldice_iterations'].setValue(iterations)
        parameters = _mapped(panel)
        assert not parameters.any_enabled()
        assert parameters.basic.cldice_iterations == iterations
        trainer = _trainer(parameters, 'cldice')
        values.append(trainer._compute_per_sample_loss(outputs, labels, torch.nn.BCEWithLogitsLoss(reduction='none')))
    print('cldice_iterations losses:', [v.item() for v in values])
    assert not torch.allclose(*values)


def test_distance_boundary_weight_changes_actual_trainer_loss_and_gradient(panel):
    panel.sem_segmentation_controls['target_sdf'].setChecked(True)
    values, gradients = [], []
    for weight in (0.0, 0.7):
        panel.sem_segmentation_controls['target_distance_boundary_weight'].setValue(weight)
        parameters = _mapped(panel)
        assert parameters.distance_boundary_weight == weight
        targets = {key: tensor[None] for key, tensor in maybe_build_supervision_target(_mask(), parameters).items()}
        logits = torch.full_like(targets['mask'], 1.0, requires_grad=True)
        loss = _trainer(parameters)._compute_per_sample_loss(
            logits, targets, torch.nn.BCEWithLogitsLoss(reduction='none'),
        )
        loss.sum().backward()
        values.append(loss.detach())
        gradients.append(logits.grad.clone())
    expected = 0.7 * compute_distance_boundary_loss(logits.detach(), targets['sdf'], valid_mask=targets['sdf__valid'])
    assert torch.allclose(values[1] - values[0], expected, atol=1e-6)
    assert not torch.allclose(*gradients)
    print('distance_boundary_weight losses:', [v.item() for v in values])


@pytest.fixture
def counted_boundary(monkeypatch):
    monkeypatch.setattr(registry, '_TARGET_CACHE', registry.OrderedDict())
    original = registry.TargetGeneratorRegistry.get('boundary')
    calls = []

    def counted(mask, **kwargs):
        calls.append(True)
        return original(mask, **kwargs)

    monkeypatch.setitem(registry.TargetGeneratorRegistry._generators, 'boundary', counted)
    return calls


def test_cache_toggle_reuses_computation_and_keeps_returned_values_independent(panel, counted_boundary):
    controls = panel.sem_segmentation_controls
    controls['target_boundary'].setChecked(True)
    for enabled, expected_calls in ((False, 2), (True, 3)):
        parameters = replace(_mapped(panel), cache_enabled=enabled)
        assert parameters.cache_enabled is enabled
        first = maybe_build_supervision_target(_mask(), parameters)
        second = maybe_build_supervision_target(_mask(), parameters)
        assert len(counted_boundary) == expected_calls
        assert torch.equal(first['boundary'], second['boundary'])
        first['boundary'].zero_()
        assert second['boundary'].sum() > 0
    print('cache toggle generator calls:', len(counted_boundary))


def test_cache_size_controls_eviction_and_shrinks_on_hit(panel, counted_boundary):
    controls = panel.sem_segmentation_controls
    controls['target_boundary'].setChecked(True)
    parameters = replace(_mapped(panel), cache_enabled=True, cache_size=2)
    first, second, third = (_mask(), np.roll(_mask(), 1, axis=0), np.roll(_mask(), 2, axis=0))
    for mask in (first, second, first, third, second):
        maybe_build_supervision_target(mask, parameters)
    assert len(counted_boundary) == 4  # first hit keeps it ahead of second in LRU
    assert len(registry._TARGET_CACHE) == 2
    parameters = replace(parameters, cache_size=1)
    assert parameters.cache_size == 1
    maybe_build_supervision_target(second, parameters)  # cache hit with a lower capacity
    assert len(counted_boundary) == 4
    assert len(registry._TARGET_CACHE) == 1
    maybe_build_supervision_target(third, parameters)
    assert len(counted_boundary) == 5
    print('cache capacity=1; generator calls:', len(counted_boundary))


def test_cache_invalidates_on_target_parameters_and_mask_changes(panel, counted_boundary):
    controls = panel.sem_segmentation_controls
    controls['target_boundary'].setChecked(True)
    parameters = replace(_mapped(panel), cache_enabled=True)
    first = maybe_build_supervision_target(_mask(), parameters)['boundary']
    controls['target_boundary_kernel'].setValue(7)
    updated = replace(_mapped(panel), cache_enabled=True)
    second = maybe_build_supervision_target(_mask(), updated)['boundary']
    maybe_build_supervision_target(np.roll(_mask(), 1, axis=0), updated)
    assert len(counted_boundary) == 3
    assert not torch.equal(first, second)


def test_legacy_orientation_bins_preserved_but_not_an_editable_setting(panel):
    payload = panel.get_sem_segmentation_config()
    payload['targets']['geometry'].update(orientation=True, orientation_bins=24)
    payload['heads']['enabled'] = ['orientation']
    panel.set_sem_segmentation_config(payload)
    panel.show_settings_page('training')
    panel.show()
    QApplication.processEvents()
    assert panel.sem_segmentation_controls['geometry_orientation_bins'].isHidden()
    assert 'sem:geometry_orientation_bins' not in panel._settings_registry
    parameters = _mapped(panel)
    assert parameters.geometry.orientation_bins == 24
    first = maybe_build_supervision_target(_mask(), parameters)['orientation']
    second = maybe_build_supervision_target(
        _mask(), replace(parameters, geometry=replace(parameters.geometry, orientation_bins=0)),
    )['orientation']
    assert first.shape[0] == 2  # axial-vector representation retained for old configs
    assert torch.equal(first, second)



def test_legacy_patch_storage_settings_round_trip_without_exposing_controls(panel):
    payload = panel.get_sem_segmentation_config()
    payload.setdefault('targets', {}).update(precompute_to_disk=True, cache_enabled=True, cache_size=13)
    panel.set_sem_segmentation_config(payload)
    actual = panel.get_sem_segmentation_config()['targets']
    assert actual['precompute_to_disk'] and actual['cache_enabled'] and actual['cache_size'] == 13
    for key in ('target_precompute', 'target_cache', 'target_cache_size'):
        assert panel.sem_segmentation_controls[key].isHidden()
        assert f'sem:{key}' not in panel._settings_registry
