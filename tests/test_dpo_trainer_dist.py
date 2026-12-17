"""Phase 8 validation across ranks: the DPO training loop with the real model
setup (initial weights -> activation checkpointing -> compile(dynamic=True) ->
FSDP), fused AdamW on sharded params, and resume.

Run with torchrun (needs one GPU per rank):
    torchrun --nproc_per_node=2 tests/test_dpo_trainer_dist.py

Checks, on a tiny model and a 16-pair dataset:
- the step-0 loss (averaged over ranks) is ln 2 within tolerance;
- after the reference-cache pass (a forward with no backward), the optimizer
  still trains every parameter, including the FSDP root's embedding, final
  norm and lm_head, and the trainer rejects an optimizer holding the
  temporary unsharded copies of them;
- the loss falls over a few steps, with finite gradient norms;
- training 3 steps, checkpointing and resuming to 6 matches an uninterrupted
  6-step run (metrics and final weights);
- syncing gradients only on the last micro-batch gives the same training as
  syncing after every micro-batch (the default).
"""

import math
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from t0_training.data.preference_dataset import PreferenceCollator, PreferenceDataLoader, PreferencePairDataset
from t0_training.distributed import apply_activation_checkpointing, compile_model, init_distributed, wrap_model_fsdp
from t0_training.model.transformer import Transformer
from t0_training.train import DPOTrainer, DPOTrainingConfig, build_dpo_optimizer, load_initial_weights
from t0_training.train.reference_cache import compute_reference_cache, load_or_build_reference_cache
from tests.test_reference_cache_dist import CONFIG, write_tiny_dataset

N_PAIRS = 16
FAILURES: list[str] = []


def _check(ok: bool, msg: str) -> None:
    if not ok:
        FAILURES.append(msg)
    if dist.get_rank() == 0:
        print(f"  {'PASS' if ok else 'FAIL'}: {msg}", flush=True)


def _build_model(initial_path):
    model = Transformer(CONFIG).cuda()
    load_initial_weights(model, initial_path)
    apply_activation_checkpointing(model)
    return wrap_model_fsdp(compile_model(model, dynamic=True))


def _trainer(model, dataset, cache, cfg, world_size, rank):
    loader = PreferenceDataLoader(dataset, cfg.microbatch_pairs, rank, world_size, seed=cfg.seed, num_workers=0)
    return DPOTrainer(model, build_dpo_optimizer(model, cfg), loader, cache, cfg, world_size, rank, model_config=CONFIG)


def dataset_batch(dataset):
    return PreferenceCollator(dataset.pad_token_id)([dataset[0]])["input_ids"].cuda()


def _full_weights(model):
    return {k: v.full_tensor().float() for k, v in model.state_dict().items()}


def main():
    world_size, rank, _ = init_distributed()
    if rank == 0:
        print(f"\nRunning DPO trainer tests on {world_size} rank(s)...", flush=True)

    holder = [tempfile.mkdtemp() if rank == 0 else None]
    dist.broadcast_object_list(holder, src=0)
    tmp = Path(holder[0])
    data_dir, initial_path = tmp / "data", tmp / "initial.pt"
    if rank == 0:
        write_tiny_dataset(data_dir, n_pairs=N_PAIRS)
        torch.manual_seed(0)
        torch.save({k: v.to(torch.bfloat16) for k, v in Transformer(CONFIG).state_dict().items()}, initial_path)
    dist.barrier()

    dataset = PreferencePairDataset(data_dir)
    cfg = DPOTrainingConfig(
        global_batch_pairs=2 * world_size, microbatch_pairs=1,  # 2 accumulation steps
        max_steps=6, max_lr=1e-3, warmup_ratio=0.0, log_interval=1000, save_interval=1000,
    )

    # 1. Learning: the reference cache is built by the same model at step 0, as
    # in the real run, then 3 epochs over the 16 pairs.
    model = _build_model(initial_path)
    cache = load_or_build_reference_cache(model, dataset, tmp / "cache", initial_path, data_dir, resuming=False)
    learn = _trainer(model, dataset, cache, replace(cfg, max_steps=3 * N_PAIRS // cfg.global_batch_pairs),
                     world_size, rank)
    learn.train()
    h = learn.history
    _check(abs(h[0]["train/loss"] - math.log(2)) < 5e-3,
           f"step-0 loss is ln 2 within tolerance ({h[0]['train/loss']:.5f})")
    _check(all(math.isfinite(m["train/grad_norm"]) and m["train/grad_norm"] > 0 for m in h),
           "gradient norms finite and positive")
    late = [m["train/loss"] for m in h[-4:]]
    _check(sum(late) / 4 < math.log(2) - 0.1, f"loss falls ({h[0]['train/loss']:.4f} -> {late[-1]:.4f})")
    initial = torch.load(initial_path, weights_only=True)
    learned = _full_weights(learn.model)
    unchanged = [k for k, v in learned.items() if torch.equal(v, initial[k.replace("_orig_mod.", "")].float().cuda())]
    _check(not unchanged, f"every parameter is trained after the cache pass (unchanged: {unchanged})")
    del learn, model

    # Uninterrupted 6-step run, also built after a cache pass, for the resume check.
    model = _build_model(initial_path)
    compute_reference_cache(model, dataset)
    full = _trainer(model, dataset, cache, cfg, world_size, rank)
    full.train()
    h = full.history
    full_weights = _full_weights(full.model)

    # An optimizer built while the root's parameters are unsharded is rejected.
    stale = _build_model(initial_path)
    with torch.no_grad():
        stale(dataset_batch(dataset))
    stale_opt = build_dpo_optimizer(stale, cfg)
    loader = PreferenceDataLoader(dataset, 1, rank, world_size, num_workers=0)
    try:
        DPOTrainer(stale, stale_opt, loader, cache, cfg, world_size, rank, model_config=CONFIG)
        _check(False, "trainer rejects an optimizer built from unsharded parameters")
    except ValueError:
        _check(True, "trainer rejects an optimizer built from unsharded parameters")
    del stale, stale_opt

    # 2. Interrupted at step 3, resumed with fresh objects, to step 6.
    save = replace(cfg, save_dir=str(tmp / "ckpts"), save_interval=3)
    first = _trainer(_build_model(initial_path), dataset, cache, save, world_size, rank)
    first.train(stop_step=3)
    resumed = _trainer(_build_model(initial_path), dataset, cache, save, world_size, rank)
    start = resumed.resume_from_latest()
    _check(start == 3, f"resume starts at step 3 (got {start})")
    resumed.train(start_step=start)
    worst_loss = max(abs(a["train/loss"] - b["train/loss"]) for a, b in zip(h[3:], resumed.history))
    _check(len(resumed.history) == 3 and worst_loss < 1e-3,
           f"resumed losses match the uninterrupted run (max diff {worst_loss:.2e})")
    resumed_weights = _full_weights(resumed.model)
    worst_w = max((resumed_weights[k] - v).abs().max().item() for k, v in full_weights.items())
    _check(worst_w < 1e-3, f"resumed final weights match (max abs diff {worst_w:.2e})")

    # 3. Sync only on the last micro-batch vs every micro-batch (the uninterrupted run above).
    model = _build_model(initial_path)
    last_only = _trainer(model, dataset, cache, replace(cfg, grad_sync_every_microbatch=False), world_size, rank)
    last_only.train()
    worst_loss = max(abs(a["train/loss"] - b["train/loss"]) for a, b in zip(h, last_only.history))
    last_weights = _full_weights(last_only.model)
    worst_w = max((last_weights[k] - v).abs().max().item() for k, v in full_weights.items())
    _check(worst_loss < 1e-3 and worst_w < 1e-3,
           f"sync on last micro-batch only matches sync every micro-batch "
           f"(max loss diff {worst_loss:.2e}, max weight diff {worst_w:.2e})")

    dist.barrier()
    if rank == 0:
        shutil.rmtree(tmp)
        print("\nAll tests passed." if not FAILURES else f"\n{len(FAILURES)} test(s) FAILED.", flush=True)
    dist.destroy_process_group()
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    main()
