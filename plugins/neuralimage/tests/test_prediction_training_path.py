"""Qt -> presenter -> runtime target heads -> real CPU train-step coverage."""
from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PyQt6.QtWidgets import QApplication
from torch.utils.data import DataLoader, Dataset

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services.workflow_mapper import build_workflow_parameters
from neuralimage.model.NeuralNetwork.model_train_and_recognition import TrainerProcess
from neuralimage.model.NeuralNetwork.model_train_and_recognition_parts.epoch_stats import (
    _PreparedTrainBatch, _RunContext, _TrainLoopStrides,
)
from neuralimage.model.NeuralNetwork.registrator import create_model, get_registered_model_names_by_type
from neuralimage.model.general_neural_handler_parts.resolve_model_creation_kwargs import ResolveModelCreationKwargsMixin
from neuralimage.presenter.state_sync import update_settings_window_state
from neuralimage.targets.config import BASIC_TARGET_NAMES, GEOMETRY_TARGET_NAMES
from neuralimage.targets.dataset_hooks import maybe_build_supervision_target
from neuralimage.view.settings_panel import SettingsPanel

TARGETS = BASIC_TARGET_NAMES + GEOMETRY_TARGET_NAMES


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qapp):
    widget = SettingsPanel()
    widget.model_type_init(get_registered_model_names_by_type())
    widget.sync_business_logic_controls('train_only')
    widget.set_model('FrameUnet')
    widget.train_patch_size_widget.set_target_size(64, 64)
    widget.sem_segmentation_controls['context_enabled'].setChecked(False)
    widget.sem_segmentation_controls['confidence_training_enabled'].setChecked(False)
    widget.deep_supervision_check_box.setChecked(False)
    widget.optimizer_type.setCurrentText('adam')
    widget.learning_rate_spinbox.setValue(0.001)
    widget.weight_decay_spinbox.setValue(0.0)
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def _parameters(panel):
    presenter = SimpleNamespace(settings_panel=panel, settings_state=SettingsState(),
                                main_window_state=MainWindowState(work_mode='train_only'),
                                view=SimpleNamespace(is_batch_preview_enabled=lambda: False))
    update_settings_window_state(presenter)
    _, training, _ = build_workflow_parameters(presenter.main_window_state, presenter.settings_state)
    return training


class _TargetDataset(Dataset):
    def __init__(self, training):
        self._supervision_targets = training.supervision_targets
        self._uncertainty = training.uncertainty
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[8:54, 18:23] = 1
        mask[29:34, 7:57] = 1
        mask[7:15, 38:55] = 1
        mask[7:25, 49:55] = 1
        mask[42:57, 38:56] = 1
        mask[46:53, 42:52] = 0
        self.target = maybe_build_supervision_target(mask, self._supervision_targets)
        self.image = torch.from_numpy(mask[None]) * 0.8 + torch.rand(1, 64, 64) * 0.2

    def __len__(self):
        return 1

    def __getitem__(self, index):
        del index
        return self.image, self.target


def _model(training, *, local_base_channels=4):
    kwargs = ResolveModelCreationKwargsMixin._resolve_model_creation_kwargs(
        SimpleNamespace(tranining_parameters=training), 'FrameUnet')
    # Full production architecture, narrower channels to keep a 26-case CPU test practical.
    kwargs.update(local_base_channels=local_base_channels, dropout_stem=0, dropout_down=0,
                  dropout_bottleneck=0, dropout_up=0)
    return create_model('FrameUnet', 1, **kwargs)


def _trainer(training, model, dataset, tmp_path):
    loader = DataLoader(dataset, batch_size=1)
    trainer = TrainerProcess(loader, None, model, tmp_path / 'model.pt', 1, Queue(),
                             optimizer_params=training.optimizer, loss_term_weights={'bce': 1.0},
                             loss_weighting_strategy=training.loss_weighting_strategy,
                             mask_loss_weight_floor=training.mask_loss_weight_floor)
    trainer._prepare_loss_weighter(torch.device('cpu'))
    return trainer, next(iter(loader))


def _write_evidence(tmp_path, name, payload):
    destination = Path(os.environ.get('NEURALIMAGE_PREDICTION_EVIDENCE_DIR', str(tmp_path)))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f'{name}.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


@pytest.mark.parametrize('name', TARGETS)
@pytest.mark.parametrize('strategy', ['static', 'homoscedastic_uncertainty'])
def test_prediction_switch_weight_gradient_and_real_train_step(panel, tmp_path, name, strategy):
    torch.manual_seed(1729)
    controls = panel.sem_segmentation_controls
    anchor = 'boundary' if name != 'boundary' else 'skeleton'
    controls['loss_strategy'].setCurrentIndex(controls['loss_strategy'].findData(strategy))
    controls[f'target_{name}'].setChecked(True)
    controls[f'target_{anchor}'].setChecked(True)
    controls[f'weight_{name}'].setValue(0.2)
    controls[f'weight_{anchor}'].setValue(0.8)
    training = _parameters(panel)
    assert set(training.supervision_targets.enabled_targets()) == {name, anchor}
    assert training.supervision_targets.auxiliary_head_weights[name] == pytest.approx(0.2)
    dataset = _TargetDataset(training)
    assert name in dataset.target and f'{name}__valid' in dataset.target
    model = _model(training).train()
    trainer, (image, labels) = _trainer(training, model, dataset, tmp_path)
    outputs = model(image)
    assert name in outputs and anchor in outputs
    assert outputs[name].shape == labels[name].shape
    assert labels[f'{name}__valid'].shape[1] in (1, labels[name].shape[1])
    assert labels[f'{name}__valid'].shape[-2:] == labels[name].shape[-2:]
    assert labels[f'{name}__valid'].sum().item() > 0
    assert torch.isfinite(outputs[name]).all()
    parameter = next(model.supervision_heads[name].parameters())
    criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
    low_loss = trainer._compute_per_sample_loss(outputs, labels, criterion).mean()
    low_gradient = torch.autograd.grad(low_loss, parameter, retain_graph=True)[0]
    assert torch.isfinite(low_gradient).all() and low_gradient.norm().item() > 0

    controls[f'weight_{name}'].setValue(0.8)
    higher = _parameters(panel)
    dataset._supervision_targets = higher.supervision_targets
    high_loss = trainer._compute_per_sample_loss(outputs, labels, criterion).mean()
    high_gradient = torch.autograd.grad(high_loss, parameter, retain_graph=True)[0]
    expected_ratio = 2.5 if strategy == 'static' else 1.0
    torch.testing.assert_close(high_gradient, low_gradient * expected_ratio, rtol=2e-4, atol=1e-7)
    if strategy != 'static':
        torch.testing.assert_close(high_loss, low_loss)

    optimizer = trainer._create_optimizer()
    before = parameter.detach().clone()
    learned_before = ({key: value.detach().clone() for key, value in trainer._loss_weighter.log_variances.items()}
                      if trainer._loss_weighter is not None else {})
    context = _RunContext(criterion, optimizer, torch.amp.GradScaler('cpu', enabled=False), nullcontext,
                          None, 1, None, False, _TrainLoopStrides(1, 1, 1, 1), enable_cuda_event_timing=False)
    batch = _PreparedTrainBatch(image, labels, None, None, None, image, image, None, labels, 0.0, 0.0)
    result = trainer._run_train_step(run_context=context, batch=batch)
    assert result is not None and torch.isfinite(result.metric_loss)
    delta = (parameter.detach() - before).abs().max().item()
    assert delta > 0
    learned_changes = {}
    if trainer._loss_weighter is not None:
        optimized_ids = {id(param) for group in optimizer.param_groups for param in group['params']}
        for key, value in trainer._loss_weighter.log_variances.items():
            assert id(value) in optimized_ids
            assert value.grad is not None and torch.isfinite(value.grad)
            learned_changes[key] = float((value.detach() - learned_before[key]).abs())
        assert learned_changes[name] > 0

    controls[f'target_{name}'].setChecked(False)
    disabled = _parameters(panel)
    disabled_model = _model(disabled).train()
    assert name not in disabled_model.supervision_heads
    assert name not in disabled_model(image)
    assert name not in _TargetDataset(disabled).target
    _write_evidence(tmp_path, f'{strategy}-{name}', {
        'target': name, 'strategy': strategy, 'output_shape': list(outputs[name].shape),
        'target_nonzero_values': int(torch.count_nonzero(labels[name])),
        'valid_pixels': float(labels[f'{name}__valid'].sum()), 'loss_low': float(low_loss.detach()),
        'loss_high': float(high_loss.detach()), 'gradient_norm_low': low_gradient.norm().item(),
        'gradient_norm_high': high_gradient.norm().item(), 'expected_gradient_ratio': expected_ratio,
        'head_parameter_max_update': delta, 'learned_log_variance_updates': learned_changes,
        'disabled_head_absent': True,
    })


def test_mixed_zero_weight_survives_qt_presenter_mapping(panel, tmp_path):
    for name, weight in (('boundary', 0.0), ('skeleton', 0.8)):
        panel.sem_segmentation_controls[f'target_{name}'].setChecked(True)
        panel.sem_segmentation_controls[f'weight_{name}'].setValue(weight)
    snapshot = panel.get_sem_segmentation_config()
    assert snapshot['targets']['auxiliary_head_weights']['boundary'] == 0.0
    training = _parameters(panel)
    assert training.supervision_targets.auxiliary_head_weights['boundary'] == 0.0
    torch.manual_seed(1729)
    dataset = _TargetDataset(training)
    model = _model(training).train()
    trainer, (image, labels) = _trainer(training, model, dataset, tmp_path)
    assert trainer._resolved_auxiliary_head_weights() == {'boundary': 0.0, 'skeleton': 1.0}
    output = model(image)
    loss = trainer._compute_per_sample_loss(output, labels, torch.nn.BCEWithLogitsLoss(reduction='none')).mean()
    head = next(model.supervision_heads['boundary'].parameters())
    assert torch.autograd.grad(loss, head, allow_unused=True)[0] is None
    _write_evidence(tmp_path, 'zero-weight', {'stored_zero': True, 'runtime_zero': True,
                                           'boundary_gradient_absent': True})


def test_all_zero_and_singleton_static_weights_keep_normalized_contract(panel, tmp_path):
    for name in ('boundary', 'skeleton'):
        panel.sem_segmentation_controls[f'target_{name}'].setChecked(True)
        panel.sem_segmentation_controls[f'weight_{name}'].setValue(0.0)
    training = _parameters(panel)
    dataset = _TargetDataset(training)
    trainer, _ = _trainer(training, _model(training), dataset, tmp_path)
    assert trainer._resolved_auxiliary_head_weights() == {'boundary': 0.5, 'skeleton': 0.5}
    panel.sem_segmentation_controls['target_skeleton'].setChecked(False)
    for weight in (0.0, 0.1, 1.0):
        panel.sem_segmentation_controls['weight_boundary'].setValue(weight)
        dataset._supervision_targets = _parameters(panel).supervision_targets
        assert trainer._resolved_auxiliary_head_weights() == {'boundary': 1.0}


@pytest.mark.parametrize('strategy', ['static', 'homoscedastic_uncertainty'])
def test_all_thirteen_heads_train_together_at_production_width(panel, tmp_path, strategy):
    torch.manual_seed(991)
    controls = panel.sem_segmentation_controls
    for name in TARGETS:
        controls[f'target_{name}'].setChecked(True)
        controls[f'weight_{name}'].setValue(0.1)
    controls['loss_strategy'].setCurrentIndex(controls['loss_strategy'].findData(strategy))
    training = _parameters(panel)
    dataset = _TargetDataset(training)
    model = _model(training, local_base_channels=32).train()
    trainer, (image, labels) = _trainer(training, model, dataset, tmp_path)
    parameters = {name: next(model.supervision_heads[name].parameters()) for name in TARGETS}
    parameters['mask'] = next(model.head.parameters())
    before = {name: value.detach().clone() for name, value in parameters.items()}
    optimizer = trainer._create_optimizer()
    criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
    context = _RunContext(criterion, optimizer, torch.amp.GradScaler('cpu', enabled=False), nullcontext,
                          None, 1, None, False, _TrainLoopStrides(1, 1, 1, 1), enable_cuda_event_timing=False)
    batch = _PreparedTrainBatch(image, labels, None, None, None, image, image, None, labels, 0.0, 0.0)
    result = trainer._run_train_step(run_context=context, batch=batch)
    assert result is not None and 0 < result.metric_loss.item() < 50
    changes = {}
    for name, parameter in parameters.items():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0
        changes[name] = (parameter.detach() - before[name]).abs().max().item()
        assert changes[name] > 0
    _write_evidence(tmp_path, f'all-heads-{strategy}', {
        'production_base_channels': 32, 'enabled_heads': list(TARGETS),
        'loss': result.metric_loss.item(), 'head_parameter_max_updates': changes,
        'finite_nonzero_head_gradients': True,
    })
