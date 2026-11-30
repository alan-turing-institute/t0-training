"""Tests for local OLMo-core patches."""

import contextlib
from types import SimpleNamespace

import torch

from olmo_core.nn.lm_head import LMOutputWithLoss
from olmo_core.train.train_module.transformer.pipeline.pipeline_stage import (
    CustomPipelineStage,
)
from olmo_core.train.train_module.transformer.pipeline_train_module import (
    TransformerPipelineTrainModule,
)

from t0_training.olmo.olmo_core_patches import apply_patches


def _out(ce: float, z: float) -> LMOutputWithLoss:
    return LMOutputWithLoss(
        logits=None,
        loss=torch.tensor(ce + z),
        ce_loss=torch.tensor(ce),
        z_loss=torch.tensor(z),
    )


class _Schedule:
    def __init__(self, outputs):
        self.outputs = outputs
        self.kwargs = None

    def step(self, *args, **kwargs):
        self.kwargs = kwargs
        return self.outputs


def _fake_module(stages, outputs, z_loss_multiplier=1e-5):
    return SimpleNamespace(
        _pp_stages=stages,
        train_pp_schedule=_Schedule(outputs),
        z_loss_multiplier=z_loss_multiplier,
        _model_forward_context=contextlib.nullcontext,
    )


def test_custom_stages_sum_losses_from_stage_outputs():
    apply_patches()
    stages = [object.__new__(CustomPipelineStage) for _ in range(2)]
    # Rank holds a middle stage (no outputs) and the last stage (2 micro-batches).
    outputs = [[None, None], [_out(1.0, 0.1), _out(2.0, 0.2)]]
    module = _fake_module(stages, outputs)
    labels = torch.zeros(2, 4, dtype=torch.long)

    ce, z = TransformerPipelineTrainModule.run_pipeline(
        module, torch.zeros(2, 4, dtype=torch.long), labels, 8, loss_reduction="sum"
    )

    assert torch.isclose(ce, torch.tensor(3.0))
    assert torch.isclose(z, torch.tensor(0.3))
    assert module.train_pp_schedule.kwargs["labels"] is labels
    assert module.train_pp_schedule.kwargs["loss_div_factor"] == 8


def test_custom_stages_without_last_stage_return_none():
    apply_patches()
    stages = [object.__new__(CustomPipelineStage)]
    module = _fake_module(stages, [[None, None]])

    ce, z = TransformerPipelineTrainModule.run_pipeline(
        module, torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long), 8
    )

    assert ce is None and z is None


def test_no_z_loss_when_multiplier_unset():
    apply_patches()
    stages = [object.__new__(CustomPipelineStage)]
    module = _fake_module(stages, [[_out(1.5, 0.0)]], z_loss_multiplier=None)

    ce, z = TransformerPipelineTrainModule.run_pipeline(
        module, torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long), 4
    )

    assert torch.isclose(ce, torch.tensor(1.5))
    assert z is None
