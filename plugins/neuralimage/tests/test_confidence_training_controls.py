from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from neuralimage.application.dto import MainWindowState, SettingsState
from neuralimage.application.services.workflow_mapper import build_workflow_parameters
from neuralimage.model.NeuralNetwork.model_train_and_recognition import TrainerProcess
from neuralimage.model.general_neural_handler_parts.composite_dataset import CompositeDataset
from neuralimage.model.general_neural_handler_parts.indexed_dataset import IndexedDataset
from neuralimage.view.settings_panel import SettingsPanel


@pytest.mark.parametrize('strategy', ['static', 'homoscedastic_uncertainty'])
def test_confidence_switch_and_weight_change_training_gradient(qapp, strategy):
    panel = SettingsPanel()
    controls = panel.sem_segmentation_controls
    controls['loss_strategy'].setCurrentIndex(controls['loss_strategy'].findData(strategy))
    criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
    gradients = []
    for enabled, weight in ((False, 0.2), (True, 0.2), (True, 0.6)):
        controls['confidence_training_enabled'].setChecked(enabled)
        controls['confidence_training_loss_weight'].setValue(weight)
        assert controls['confidence_training_loss_weight'].isEnabled() == (strategy == 'static' and enabled)
        settings = SettingsState(model='FrameUnet', sem_segmentation_config=panel.get_sem_segmentation_config())
        _, training, _ = build_workflow_parameters(MainWindowState(work_mode='train_only'), settings)
        assert training.uncertainty.uses_confidence_head() == enabled
        dataset = TensorDataset(torch.zeros(1))
        dataset._uncertainty = training.uncertainty
        loader = DataLoader(IndexedDataset(CompositeDataset(Subset(dataset, [0]))))
        trainer = TrainerProcess.__new__(TrainerProcess)
        trainer._train_dataloader = loader
        trainer._loss_weighting_strategy = training.loss_weighting_strategy
        trainer._mask_loss_weight_floor = training.mask_loss_weight_floor
        trainer._loss_function = 'bce'
        trainer._loss_term_weights = {'bce': 1.0}
        trainer._hard_mining_params = SimpleNamespace(pixel_enabled=False)
        trainer._prepare_loss_weighter(torch.device('cpu'))
        mask = torch.ones(1, 1, 4, 4, requires_grad=True)
        confidence = torch.zeros_like(mask, requires_grad=True)
        loss = trainer._compute_per_sample_loss({'mask': mask, 'confidence': confidence}, torch.ones_like(mask), criterion)
        loss.mean().backward()
        gradients.append(confidence.grad.abs().sum().item() if confidence.grad is not None else 0)
    assert gradients[0] == 0
    assert gradients[1] > 0
    assert gradients[2] == pytest.approx(gradients[1] * (3 if strategy == 'static' else 1))


def test_missing_requested_output_is_reported_before_optimizer_step():
    from neuralimage.targets.config import build_supervision_targets_parameters

    trainer = TrainerProcess.__new__(TrainerProcess)
    config = build_supervision_targets_parameters({'basic': {'boundary': True}})
    trainer._train_dataloader = SimpleNamespace(dataset=SimpleNamespace(_supervision_targets=config))
    mask = torch.zeros((1, 1, 4, 4))
    with pytest.raises(ValueError, match='boundary'):
        trainer._validate_training_predictions({'mask': mask}, {'mask': mask, 'boundary': mask})
