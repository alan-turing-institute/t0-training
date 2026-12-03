"""DPO log-probs, loss and reward metrics, following open-instruct's DPO
(`dpo_utils.py` / `model_utils.py` as used for OLMo 3).

Batches come from PreferenceCollator: 2B rows (B chosen, then B rejected),
labels aligned with input_ids and IGNORE_INDEX on the prompt and padding.
"""

from typing import Literal

import torch
import torch.nn.functional as F

from t0_training.data.preference_dataset import IGNORE_INDEX

LossType = Literal["dpo", "dpo_norm"]


@torch.compile(dynamic=True)
def log_softmax_and_gather(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log_softmax over the vocab, then the value at each target id.

    Compiled so the two ops fuse and the full positions x vocab log-prob tensor
    is never materialised (open-instruct PR #584). dynamic=True avoids a
    recompile for every sequence length.

    Parameters
    ----------
    logits : torch.Tensor
        The model's output logits, shape [N, T, vocab_size]. N = 2B (B chosen, B rejected).
    targets : torch.Tensor
        The target token ids, shape [N, T], aligned with the logits.
    """
    # logits.log_softmax(-1) is [N, T-1, vocab_size], this gives negative log probs
    # targets.unsqueeze(-1) is [N, T-1, 1], this contains the index of the target token ids for each position.
    # gather on vocab_size dim and returns [N, T-1, 1] where the value gathered is the negative log prob at the target token id index.
    return torch.gather(logits.log_softmax(-1), -1, targets.unsqueeze(-1)).squeeze(-1)


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor, real_vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed log-prob of the trainable tokens, and their count, per row.

    logits: [N, T, vocab_size] (bf16 from the model); labels: [N, T], aligned
    with the inputs. Returns (logp_sum [N] fp32, n_tokens [N]).
    """
    if real_vocab > logits.shape[-1]:
        raise ValueError(f"real_vocab={real_vocab} exceeds the model's vocab_size={logits.shape[-1]}")

    logits = logits[:, :-1, :real_vocab].float() # Position t predicts token t+1 - we don't have a target for this so drop it. Slice to real vocab size so it doesn't affect softmax.
    targets = labels[:, 1:] # Each token predicts t+1'th token, so shift everything left by 1.
    mask = targets != IGNORE_INDEX # True if target is trainable, False if its -1
    token_logp = log_softmax_and_gather(logits, targets.clamp(min=0))  # [N, T-1]
    token_logp = token_logp * mask # zero out masked positions, [N, T-1]
    return token_logp.sum(-1), mask.sum(-1) # [N] -log probabilities of the target sequence, [N] no. of trainable tokens in the sequence

# model(batched_input_ids) returns [N, T, vocab_size] logits, where N = 2B (B chosen, B rejected).
# logp_sum is shape [N] 
# logp_sum_n for one sequence (n) = log P(tok_1 | prompt) + log P(tok_2 | prompt, tok_1) + ... + log P(EOS | prompt, ..., tok_n-1)

def sequence_logp(logp_sum: torch.Tensor, n_tokens: torch.Tensor, loss_type: LossType) -> torch.Tensor:
    """The per-sequence value the loss uses: the per-token average for
    dpo_norm (paper A.6.2), the sum for dpo.
    
    Parameters
    ----------
    logp_sum : torch.Tensor
        The summed log-prob of the trainable tokens, per row (chosen or rejected sequence).
    n_tokens : torch.Tensor
        The count of trainable tokens, per row.
    loss_type : LossType
        The type of loss to compute. Can be either "dpo" or "dpo_norm".
    """
    if loss_type == "dpo_norm":
        return logp_sum / n_tokens.clamp(min=1) # clamp to avoid division by zero
    if loss_type == "dpo":
        return logp_sum
    raise ValueError(f"unknown loss_type {loss_type!r}")


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean DPO loss over the pairs, plus per-pair chosen/rejected rewards
    (detached). Inputs are per-pair values from `sequence_logp`.
    
    Parameters
    ----------
    policy_chosen : torch.Tensor
        Log probabilities of the chosen sequences under the policy model. Shape [B].
    policy_rejected : torch.Tensor
        Log probabilities of the rejected sequences under the policy model. Shape [B].
    ref_chosen : torch.Tensor
        Log probabilities of the chosen sequences under the reference model. Shape [B].
    ref_rejected : torch.Tensor
        Log probabilities of the rejected sequences under the reference model. Shape [B].
    beta : float
        Parameter controlling penalty for divergence from the reference model. Higher beta means more penalty for divergence.
    """
    # (policy_chosen - policy_rejected) is how much more likely the policy thinks the chosen sequence is than the rejected one.
    # (ref_chosen - ref_rejected) ""
    # Difference between these is how much more the policy prefers the chosen sequence over the rejected one compared to the reference model.
    logits = (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected)
    losses = -F.logsigmoid(beta * logits) # sigmoid compresses -inf to +inf to values between 0 and 1. negative log then means we minimise the loss.
    chosen_rewards = beta * (policy_chosen - ref_chosen).detach() # how much more likely the policy thinks the chosen sequence is vs the reference model
    rejected_rewards = beta * (policy_rejected - ref_rejected).detach() # ""
    return losses.mean(), chosen_rewards, rejected_rewards


def reward_metrics(chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> dict[str, torch.Tensor]:
    """Batch means of open-instruct's reward metrics. Accuracy is the fraction
    of pairs where the chosen reward beats the rejected one (strict >, so ties
    count as wrong), i.e. DPO's learned margin, not the SFT model's own
    preference."""
    return {
        "rewards/chosen": chosen_rewards.mean(),
        "rewards/rejected": rejected_rewards.mean(),
        "rewards/average": ((chosen_rewards + rejected_rewards) / 2).mean(),
        "rewards/margin": (chosen_rewards - rejected_rewards).mean(),
        "rewards/accuracy": (chosen_rewards > rejected_rewards).float().mean(),
    }
