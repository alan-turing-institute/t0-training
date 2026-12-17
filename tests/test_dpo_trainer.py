"""Phase 8 validation, single process: LR schedule, attention FLOPs, the
preference data loader, and the DPO training loop on a tiny model (step-0
loss, learning, activation checkpointing, resume). The FSDP + compile checks
are in tests/test_dpo_trainer_dist.py (run with torchrun).
"""

import math
from dataclasses import replace

import pytest
import torch

from t0_training.data.preference_dataset import PreferenceCollator, PreferenceDataLoader, PreferencePairDataset
from t0_training.distributed import apply_activation_checkpointing, compile_model
from t0_training.model.config import TransformerConfig
from t0_training.model.transformer import Transformer
from t0_training.train import DPOTrainer, DPOTrainingConfig, build_dpo_optimizer, get_linear_lr
from t0_training.train.dpo_loss import dpo_loss, dpo_logp, sequence_logps
from t0_training.train.dpo_trainer import attention_flops
from t0_training.train.reference_cache import compute_reference_cache
from tests.test_reference_cache_dist import CONFIG, PAD_ID, REAL_VOCAB, write_tiny_dataset

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA (flash-attn)")

N_PAIRS = 16

# global 4 pairs = 1 rank x 2 pairs x 2 accumulation steps
TRAIN_CFG = DPOTrainingConfig(
    global_batch_pairs=4, microbatch_pairs=2, max_steps=6, max_lr=1e-4, warmup_ratio=0.0,
    activation_checkpointing=False, log_interval=1000, save_interval=1000,
)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


def test_linear_schedule_warmup_peak_and_end():
    warmup, max_steps, max_lr = 10, 100, 8e-8
    lrs = [get_linear_lr(s, warmup, max_steps, max_lr) for s in range(max_steps + 5)]
    assert lrs[0] == 0.0
    assert lrs[5] == pytest.approx(max_lr / 2)
    assert lrs[warmup] == pytest.approx(max_lr)  # peak at the end of warmup
    assert lrs[55] == pytest.approx(max_lr / 2)  # halfway through the decay
    assert lrs[max_steps] == 0.0 and lrs[-1] == 0.0  # 0 at max_steps, held after
    assert lrs[: warmup + 1] == sorted(lrs[: warmup + 1])
    assert lrs[warmup:] == sorted(lrs[warmup:], reverse=True)


def test_linear_schedule_without_warmup_starts_at_max():
    assert get_linear_lr(0, 0, 10, 1.0) == 1.0
    assert get_linear_lr(5, 0, 10, 1.0) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# MFU's attention term
# ---------------------------------------------------------------------------


def test_attention_flops_matches_brute_force():
    # CONFIG: windows (16, 16, 16, -1), last layer forced full.
    for T in (1, 5, 16, 17, 40):
        expected = 0
        for layer in range(CONFIG.n_layers):
            w = CONFIG.window_size_for_layer(layer)
            expected += sum(min(i + 1, w) if w else i + 1 for i in range(T))
        assert attention_flops(CONFIG, T) == 12.0 * CONFIG.d_model * expected


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("dpo") / "data"
    write_tiny_dataset(d, n_pairs=N_PAIRS)
    return d


def _indices(loader, n_batches):
    return [i for _ in range(n_batches) for i in next(loader)["index"].tolist()]


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_loader_epoch_covers_each_pair_once_across_ranks(data_dir, world_size):
    ds = PreferencePairDataset(data_dir)
    seen = []
    for rank in range(world_size):
        loader = PreferenceDataLoader(ds, 1, rank, world_size, num_workers=0)
        seen += _indices(iter(loader), loader.batches_per_epoch)
    assert len(seen) == len(set(seen)) == (N_PAIRS // world_size) * world_size


def test_loader_shuffles_differently_each_epoch(data_dir):
    loader = iter(PreferenceDataLoader(PreferencePairDataset(data_dir), 2, 0, 1, num_workers=0))
    first, second = _indices(loader, N_PAIRS // 2), _indices(loader, N_PAIRS // 2)
    assert sorted(first) == sorted(second) == list(range(N_PAIRS)) and first != second


def test_loader_resume_continues_the_same_order(data_dir):
    ds = PreferencePairDataset(data_dir)
    full = _indices(iter(PreferenceDataLoader(ds, 2, 0, 1, num_workers=0)), 12)  # crosses into epoch 1
    for stop in (3, 8):  # mid-epoch, and exactly at the epoch boundary
        loader = iter(PreferenceDataLoader(ds, 2, 0, 1, num_workers=0))
        head = _indices(loader, stop)
        resumed = PreferenceDataLoader(ds, 2, 0, 1, num_workers=0)
        resumed.load_state_dict(loader.state_dict())
        assert head + _indices(iter(resumed), 12 - stop) == full


def test_loader_resume_rejects_different_world_size(data_dir):
    ds = PreferencePairDataset(data_dir)
    state = PreferenceDataLoader(ds, 1, 0, 2, num_workers=0).state_dict()
    with pytest.raises(ValueError, match="world_size"):
        PreferenceDataLoader(ds, 1, 0, 4, num_workers=0).load_state_dict(state)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def initial_weights():
    torch.manual_seed(0)
    return {k: v.to(torch.bfloat16) for k, v in Transformer(CONFIG).state_dict().items()}


def _model(initial_weights, checkpointing=False):
    model = Transformer(CONFIG).cuda()
    model.load_state_dict(initial_weights)
    if checkpointing:
        apply_activation_checkpointing(model)
    return model.to(torch.bfloat16)


def _trainer(model, data_dir, cfg, cache=None):
    ds = PreferencePairDataset(data_dir)
    cache = cache if cache is not None else compute_reference_cache(model, ds)
    loader = PreferenceDataLoader(ds, cfg.microbatch_pairs, 0, 1, seed=cfg.seed, num_workers=0)
    return DPOTrainer(model, build_dpo_optimizer(model, cfg), loader, cache, cfg, world_size=1, rank=0)


@requires_gpu
def test_trainer_derived_quantities(initial_weights, data_dir):
    trainer = _trainer(_model(initial_weights), data_dir, replace(TRAIN_CFG, max_steps=None, warmup_ratio=0.1))
    assert trainer.grad_accum_steps == 2
    assert trainer.max_steps == N_PAIRS // 4  # one epoch, full batches only
    assert trainer.warmup_steps == 0  # int(0.1 * 4)


@requires_gpu
def test_trainer_rejects_indivisible_batch(initial_weights, data_dir):
    with pytest.raises(ValueError, match="divisible"):
        _trainer(_model(initial_weights), data_dir, replace(TRAIN_CFG, global_batch_pairs=5))


@requires_gpu
def test_step0_loss_is_ln2(initial_weights, data_dir):
    trainer = _trainer(_model(initial_weights), data_dir, replace(TRAIN_CFG, max_steps=1))
    trainer.train()
    step0 = trainer.history[0]
    assert step0["train/loss"] == pytest.approx(math.log(2), abs=5e-3)
    assert abs(step0["rewards/margin"]) < 5e-3
    assert math.isfinite(step0["train/grad_norm"]) and step0["train/grad_norm"] > 0


@requires_gpu
def test_loss_falls_and_accuracy_rises(initial_weights, data_dir):
    cfg = replace(TRAIN_CFG, max_steps=40, max_lr=1e-3, warmup_ratio=0.1)
    trainer = _trainer(_model(initial_weights), data_dir, cfg)
    trainer.train()
    last = trainer.history[-5:]
    assert sum(m["train/loss"] for m in last) / 5 < math.log(2) - 0.1
    assert sum(m["rewards/accuracy"] for m in last) / 5 > 0.5
    assert trainer.history[-1]["train/lr"] == pytest.approx(cfg.max_lr / (40 - 4))  # last step before 0


@requires_gpu
def test_skip_step_adamw_runs(initial_weights, data_dir):
    trainer = _trainer(_model(initial_weights), data_dir, replace(TRAIN_CFG, optimizer="skip_step_adamw", max_steps=2))
    trainer.train()
    assert all(math.isfinite(m["train/loss"]) for m in trainer.history)


def _loss_and_grads(model, batch):
    model.zero_grad(set_to_none=True)
    input_ids, labels = batch["input_ids"].cuda(), batch["labels"].cuda()
    logp_sum, n_tokens = sequence_logps(model(input_ids), labels, REAL_VOCAB)
    policy = dpo_logp(logp_sum, n_tokens, "dpo_norm")
    B = batch["index"].numel()
    # A fixed, non-trivial reference so the gradient isn't the symmetric step-0 one.
    ref = policy.detach() + torch.linspace(-0.5, 0.5, 2 * B, device="cuda")
    loss, _, _ = dpo_loss(policy[:B], policy[B:], ref[:B], ref[B:], beta=5.0)
    loss.backward()
    return loss.item(), {_plain_name(n): p.grad.float().clone() for n, p in model.named_parameters()}


def _plain_name(name):
    """Parameter name without the compile / checkpoint-wrapper prefixes."""
    return name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")


def _rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


@requires_gpu
def test_activation_checkpointing_matches(initial_weights, data_dir):
    ds = PreferencePairDataset(data_dir)
    batch = PreferenceCollator(PAD_ID)([ds[i] for i in range(3)])
    loss_plain, grads_plain = _loss_and_grads(_model(initial_weights), batch)
    ckpt = _model(initial_weights, checkpointing=True)
    assert list(ckpt.state_dict()) == list(_model(initial_weights).state_dict())  # wrapper strips its prefix
    loss_ckpt, grads_ckpt = _loss_and_grads(ckpt, batch)
    assert loss_ckpt == pytest.approx(loss_plain, rel=1e-3)
    assert grads_ckpt.keys() == grads_plain.keys()
    worst = max(_rel_err(grads_ckpt[n], g) for n, g in grads_plain.items())
    assert worst < 1e-2, worst


@requires_gpu
def test_checkpointed_compiled_dynamic_matches_eager(initial_weights, data_dir):
    ds = PreferencePairDataset(data_dir)
    eager = _model(initial_weights)
    compiled = compile_model(_model(initial_weights, checkpointing=True), dynamic=True)
    for items in ([0, 1], [2], [3, 4, 5]):  # three different padded lengths
        batch = PreferenceCollator(PAD_ID)([ds[i] for i in items])
        loss_e, grads_e = _loss_and_grads(eager, batch)
        loss_c, grads_c = _loss_and_grads(compiled, batch)
        assert loss_c == pytest.approx(loss_e, rel=1e-2)
        assert grads_c.keys() == grads_e.keys()
        # Compiling alone moves bf16 gradients by a few % (fused kernels round differently).
        worst = max(_rel_err(grads_c[n], g) for n, g in grads_e.items())
        assert worst < 0.1, worst


@requires_gpu
def test_resume_matches_uninterrupted(initial_weights, data_dir, tmp_path):
    cfg = replace(TRAIN_CFG, max_steps=6, warmup_ratio=0.5, max_lr=1e-3)

    ref_model = _model(initial_weights)
    cache = compute_reference_cache(ref_model, PreferencePairDataset(data_dir))
    uninterrupted = _trainer(ref_model, data_dir, cfg, cache)
    uninterrupted.train()

    # Train 3 steps, checkpoint, "restart" with fresh objects, resume to 6.
    save = replace(cfg, save_dir=str(tmp_path / "ckpts"), save_interval=3)
    first = _trainer(_model(initial_weights), data_dir, save, cache)
    first.train(stop_step=3)  # the schedule still spans max_steps=6
    resumed = _trainer(_model(initial_weights), data_dir, save, cache)
    assert resumed.resume_from_latest() == 3
    resumed.train(start_step=3)

    for a, b in zip(uninterrupted.history[3:], resumed.history):
        assert a["train/loss"] == pytest.approx(b["train/loss"], abs=1e-3)
        assert a["train/lr"] == b["train/lr"]
    final_a, final_b = uninterrupted.model.state_dict(), resumed.model.state_dict()
    for name, t in final_a.items():
        torch.testing.assert_close(final_b[name], t, rtol=0, atol=1e-3, msg=name)
