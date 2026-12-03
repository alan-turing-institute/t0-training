"""Phase 6 validation: per-token log-probs and the DPO loss."""

import math

import pytest
import torch
import torch.nn.functional as F

from t0_training.data.preference_dataset import IGNORE_INDEX
from t0_training.train.dpo_loss import (
    dpo_loss,
    log_softmax_and_gather,
    reward_metrics,
    sequence_logp,
    sequence_logps,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_type", ["dpo", "dpo_norm"])
def test_identical_policy_and_reference_gives_ln2(loss_type):
    logp_sum = torch.tensor([-50.0, -12.5, -300.0, -7.0])
    n_tokens = torch.tensor([10, 5, 100, 7])
    v = sequence_logp(logp_sum, n_tokens, loss_type)
    chosen, rejected = v[:2], v[2:]
    loss, cr, rr = dpo_loss(chosen, rejected, chosen.clone(), rejected.clone(), beta=5.0)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-7)
    assert torch.equal(cr, torch.zeros(2)) and torch.equal(rr, torch.zeros(2))


def _softplus(x):
    return math.log1p(math.exp(x))  # -logsigmoid(z) == softplus(-z)


def test_hand_calculated_dpo_and_dpo_norm():
    # One pair. Chosen has 5 trainable tokens, rejected 4.
    n_c, n_r = torch.tensor([5]), torch.tensor([4])
    pol_c, pol_r = torch.tensor([-10.0]), torch.tensor([-12.0])
    ref_c, ref_r = torch.tensor([-11.0]), torch.tensor([-11.0])
    beta = 5.0

    # dpo (sums): margin = (-10 - -12) - (-11 - -11) = 2
    loss, cr, rr = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta)
    assert loss.item() == pytest.approx(_softplus(-beta * 2.0), rel=1e-6)
    assert cr.item() == pytest.approx(beta * 1.0) and rr.item() == pytest.approx(beta * -1.0)

    # dpo_norm (per-token averages): policy -2, -3; reference -2.2, -2.75
    # margin = (-2 - -3) - (-2.2 - -2.75) = 1 - 0.55 = 0.45
    s = lambda x, n: sequence_logp(x, n, "dpo_norm")  # noqa: E731
    loss, cr, rr = dpo_loss(s(pol_c, n_c), s(pol_r, n_r), s(ref_c, n_c), s(ref_r, n_r), beta)
    assert loss.item() == pytest.approx(_softplus(-beta * 0.45), rel=1e-6)
    assert cr.item() == pytest.approx(beta * 0.2, rel=1e-5)  # -2 - -2.2
    assert rr.item() == pytest.approx(beta * -0.25, rel=1e-5)  # -3 - -2.75


def test_loss_gradient_flows_to_policy_only():
    pol_c = torch.tensor([-1.0], requires_grad=True)
    pol_r = torch.tensor([-2.0], requires_grad=True)
    loss, cr, rr = dpo_loss(pol_c, pol_r, torch.tensor([-1.5]), torch.tensor([-1.5]), beta=5.0)
    loss.backward()
    assert pol_c.grad.item() < 0 < pol_r.grad.item()  # descent raises chosen, lowers rejected
    assert not cr.requires_grad and not rr.requires_grad


def test_reward_metrics():
    m = reward_metrics(torch.tensor([1.0, 0.0, -1.0]), torch.tensor([0.0, 0.0, 1.0]))
    assert m["rewards/chosen"].item() == pytest.approx(0.0)
    assert m["rewards/rejected"].item() == pytest.approx(1 / 3)
    assert m["rewards/average"].item() == pytest.approx(1 / 6)
    assert m["rewards/margin"].item() == pytest.approx(-1 / 3)
    assert m["rewards/accuracy"].item() == pytest.approx(1 / 3)  # the tie (0 vs 0) counts as wrong


def test_unknown_loss_type_raises():
    with pytest.raises(ValueError, match="loss_type"):
        sequence_logp(torch.tensor([1.0]), torch.tensor([1]), "simpo")


# ---------------------------------------------------------------------------
# Per-token log-probs
# ---------------------------------------------------------------------------


def _reference_logps(logits, labels):
    """Slow per-position loop in float64: position t scores token t+1."""
    sums, counts = [], []
    for row_logits, row_labels in zip(logits.double(), labels):
        total, n = 0.0, 0
        for t in range(len(row_labels) - 1):
            target = row_labels[t + 1].item()
            if target != IGNORE_INDEX:
                total += torch.log_softmax(row_logits[t], -1)[target].item()
                n += 1
        sums.append(total)
        counts.append(n)
    return torch.tensor(sums, dtype=torch.float64), torch.tensor(counts)


def test_sequence_logps_shift_mask_and_fp32():
    torch.manual_seed(0)
    V, T = 50, 12
    logits = torch.randn(2, T, V, device=DEVICE).to(torch.bfloat16)
    labels = torch.randint(0, V, (2, T), device=DEVICE)
    labels[0, :4] = IGNORE_INDEX  # prompt
    labels[1, :2] = IGNORE_INDEX
    labels[1, 9:] = IGNORE_INDEX  # right padding

    logp_sum, n_tokens = sequence_logps(logits, labels, real_vocab=V)
    assert logp_sum.dtype == torch.float32
    ref_sum, ref_n = _reference_logps(logits.cpu(), labels.cpu())
    assert n_tokens.tolist() == ref_n.tolist() == [T - 4, 9 - 2]
    torch.testing.assert_close(logp_sum.cpu().double(), ref_sum, rtol=1e-5, atol=1e-5)


def test_ignored_positions_contribute_nothing():
    torch.manual_seed(0)
    V, T = 50, 10
    logits = torch.randn(1, T, V, device=DEVICE).to(torch.bfloat16)
    labels = torch.randint(0, V, (1, T), device=DEVICE)
    labels[0, :5] = IGNORE_INDEX
    base_sum, base_n = sequence_logps(logits, labels, real_vocab=V)
    # Logits at positions 0..3 predict tokens 1..4, which are all ignored:
    # changing them must not change the result.
    perturbed = logits.clone()
    perturbed[0, :4] = torch.randn(4, V, device=DEVICE).to(torch.bfloat16) * 10
    p_sum, p_n = sequence_logps(perturbed, labels, real_vocab=V)
    assert torch.equal(base_sum, p_sum) and torch.equal(base_n, p_n)


def test_compiled_matches_eager_values_and_grads_across_lengths():
    torch.manual_seed(0)
    V = 64
    for T in (7, 19, 33):  # several lengths: dynamic=True, no recompile error
        logits = torch.randn(2, T, V, device=DEVICE, requires_grad=True)
        targets = torch.randint(0, V, (2, T), device=DEVICE)
        compiled = log_softmax_and_gather(logits, targets)
        (g_compiled,) = torch.autograd.grad(compiled.sum(), logits)

        eager = torch.gather(logits.log_softmax(-1), -1, targets.unsqueeze(-1)).squeeze(-1)
        (g_eager,) = torch.autograd.grad(eager.sum(), logits)
        torch.testing.assert_close(compiled, eager)
        torch.testing.assert_close(g_compiled, g_eager)


def test_padded_vocab_rows_are_excluded():
    torch.manual_seed(0)
    real_vocab, padded_vocab, d, T = 40, 48, 16, 9
    hidden = torch.randn(2, T, d, device=DEVICE)
    lm_head = torch.randn(real_vocab, d, device=DEVICE)
    lm_head_padded = torch.cat([lm_head, torch.zeros(padded_vocab - real_vocab, d, device=DEVICE)])
    labels = torch.randint(0, real_vocab, (2, T), device=DEVICE)
    labels[:, :3] = IGNORE_INDEX

    unpadded = sequence_logps(hidden @ lm_head.T, labels, real_vocab)
    padded = sequence_logps(hidden @ lm_head_padded.T, labels, real_vocab)
    torch.testing.assert_close(padded, unpadded)
    # Without the slice, the zero-logit rows enter the softmax and lower every log-prob.
    no_slice, _ = sequence_logps(hidden @ lm_head_padded.T, labels, padded_vocab)
    assert (no_slice < unpadded[0]).all()


def test_real_vocab_larger_than_model_vocab_raises():
    with pytest.raises(ValueError, match="real_vocab"):
        sequence_logps(torch.zeros(1, 4, 10), torch.zeros(1, 4, dtype=torch.long), real_vocab=11)


def test_end_to_end_chosen_rejected_split():
    """Collator-layout batch (chosen rows then rejected rows) through to the loss."""
    torch.manual_seed(0)
    V, T, B = 30, 8, 2
    logits = torch.randn(2 * B, T, V, device=DEVICE, requires_grad=True)
    labels = torch.randint(0, V, (2 * B, T), device=DEVICE)
    labels[:, :3] = IGNORE_INDEX
    logp_sum, n = sequence_logps(logits, labels, V)
    v = sequence_logp(logp_sum, n, "dpo_norm")
    ref = v.detach()
    loss, cr, rr = dpo_loss(v[:B], v[B:], ref[:B], ref[B:], beta=5.0)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)  # policy == reference
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
