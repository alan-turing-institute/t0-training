"""Local fixes for bugs in the pinned OLMo-core commit (see pyproject.toml).

Each patch is applied once via :func:`apply_patches` before the train module is built.
Remove a patch once the upstream pin includes the fix.
"""

import logging
from typing import Any, Optional, Tuple, Union

import torch

from olmo_core.distributed.utils import get_local_tensor
from olmo_core.nn.lm_head import LMOutputWithLoss
from olmo_core.train.train_module.transformer.pipeline.pipeline_stage import (
    CustomPipelineStage,
)
from olmo_core.train.train_module.transformer.pipeline_train_module import (
    TransformerPipelineTrainModule,
)

log = logging.getLogger(__name__)

_applied = False


def _run_pipeline_custom_stages(
    self: TransformerPipelineTrainModule,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    batch_num_tokens_for_loss: Union[int, float],
    **kwargs: Any,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """PP ``run_pipeline`` that works with ``CustomPipelineStage``.

    Upstream registers a forward hook (``capture_losses``) that replaces the last stage's
    ``LMOutputWithLoss`` with ``loss.unsqueeze(0)``. ``CustomPipelineStage.forward_one_chunk``
    asserts the last-stage output is still an ``LMOutputWithLoss``, so every custom schedule
    (``CustomInterleaved1F1B``, ``Custom1F1BV``) fails on the first forward. The custom stages
    already keep a detached ``LMOutputWithLoss`` per micro-batch and ``step()`` returns them,
    so we skip the hook and sum the losses from those outputs instead.
    """
    with self._model_forward_context():
        stage_outputs = self.train_pp_schedule.step(
            input_ids,
            target=labels,
            loss_div_factor=batch_num_tokens_for_loss,
            labels=labels,
            **kwargs,
        )

    ce_batch_loss: Optional[torch.Tensor] = None
    z_batch_loss: Optional[torch.Tensor] = None
    for outputs in stage_outputs:
        for output in outputs:
            if output is None:  # non-last stage
                continue
            assert isinstance(output, LMOutputWithLoss)
            ce_loss = get_local_tensor(output.ce_loss.detach())
            ce_batch_loss = ce_loss if ce_batch_loss is None else ce_batch_loss + ce_loss
            if self.z_loss_multiplier is not None:
                assert output.z_loss is not None
                z_loss = get_local_tensor(output.z_loss.detach())
                z_batch_loss = z_loss if z_batch_loss is None else z_batch_loss + z_loss
    return ce_batch_loss, z_batch_loss


def _patch_pp_run_pipeline() -> None:
    original = TransformerPipelineTrainModule.run_pipeline

    def run_pipeline(self, input_ids, labels, batch_num_tokens_for_loss, **kwargs):
        stages = self._pp_stages or []
        if stages and all(isinstance(s, CustomPipelineStage) for s in stages):
            return _run_pipeline_custom_stages(
                self, input_ids, labels, batch_num_tokens_for_loss, **kwargs
            )
        return original(self, input_ids, labels, batch_num_tokens_for_loss, **kwargs)

    TransformerPipelineTrainModule.run_pipeline = run_pipeline  # type: ignore[method-assign]


def apply_patches() -> None:
    global _applied
    if _applied:
        return
    _patch_pp_run_pipeline()
    _applied = True
    log.info("Applied local OLMo-core patches: PP run_pipeline for custom stages")
