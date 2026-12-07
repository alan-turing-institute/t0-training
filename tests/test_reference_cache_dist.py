"""Phase 7 validation across ranks: reference log-prob cache with the initial,
compiled, FSDP-wrapped policy.

Run with torchrun (needs one GPU per rank):
    torchrun --nproc_per_node=2 tests/test_reference_cache_dist.py

Checks, on a tiny model and a 7-pair dataset (so ranks get uneven shares and
the last micro-batch is partial):
- every index is cached, and matches that pair's log-probs computed directly;
- a second call loads the saved file instead of recomputing;
- at step 0 (train mode, with gradients) the policy matches the cache, so the
  DPO loss is ln 2 within tolerance;
- resuming with no cache file raises.
"""

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from t0_training.data.preference_dataset import PAIR_DTYPE, PreferenceCollator, PreferencePairDataset
from t0_training.distributed import compile_model, init_distributed, wrap_model_fsdp
from t0_training.model.config import TransformerConfig
from t0_training.model.transformer import Transformer
from t0_training.train import load_initial_weights
from t0_training.train.dpo_loss import dpo_loss, sequence_logp, sequence_logps
from t0_training.train.reference_cache import cache_key, cache_path, load_or_build_reference_cache

CONFIG = TransformerConfig(
    d_model=128, n_heads=4, n_kv_heads=2, n_layers=4, ffn_hidden_dim=256,
    vocab_size=512, max_seq_len=128, sliding_window_pattern=(16, 16, 16, -1),
)
REAL_VOCAB = 500  # < vocab_size, so the padded-vocab slice is exercised
PAD_ID = 0
N_PAIRS = 7

FAILURES: list[str] = []


def write_tiny_dataset(out_dir: Path, n_pairs: int = N_PAIRS, seed: int = 0) -> None:
    """A tokenized dataset in the Phase 4 on-disk format, with random tokens."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = np.zeros(n_pairs, dtype=PAIR_DTYPE)
    chunks, offset = [], 0
    for i in range(n_pairs):
        for side in ("chosen", "rejected"):
            length = int(rng.integers(20, 90))
            toks = rng.integers(1, REAL_VOCAB, size=length).astype(np.uint32)
            pairs[i][f"{side}_offset"] = offset
            pairs[i][f"{side}_len"] = length
            pairs[i][f"{side}_label_start"] = int(rng.integers(3, 15))
            chunks.append(toks)
            offset += length
    np.concatenate(chunks).tofile(out_dir / "tokens.bin")
    np.save(out_dir / "pairs.npy", pairs)
    meta = {"real_vocab": REAL_VOCAB, "pad_token_id": PAD_ID, "max_seq_len": CONFIG.max_seq_len,
            "n_pairs": n_pairs, "n_tokens": offset}
    (out_dir / "meta.json").write_text(json.dumps(meta))


def _check(ok: bool, msg: str) -> None:
    if not ok:
        FAILURES.append(msg)
    if dist.get_rank() == 0:
        print(f"  {'PASS' if ok else 'FAIL'}: {msg}", flush=True)


def _direct_logps(model, dataset, i):
    """Pair i on its own (B=1), no cache involved."""
    batch = PreferenceCollator(PAD_ID)([dataset[i]])
    logits = model(batch["input_ids"].cuda())
    return sequence_logps(logits, batch["labels"].cuda(), REAL_VOCAB)


def main():
    world_size, rank, _ = init_distributed()
    if rank == 0:
        print(f"\nRunning reference-cache tests on {world_size} rank(s)...", flush=True)

    # Shared temp dir: created on rank 0, path broadcast to the others.
    holder = [tempfile.mkdtemp() if rank == 0 else None]
    dist.broadcast_object_list(holder, src=0)
    tmp = Path(holder[0])
    data_dir, ref_path, cache_dir = tmp / "data", tmp / "ref.pt", tmp / "cache"
    if rank == 0:
        write_tiny_dataset(data_dir)
        torch.manual_seed(0)
        torch.save({k: v.to(torch.bfloat16) for k, v in Transformer(CONFIG).state_dict().items()}, ref_path)
    dist.barrier()

    dataset = PreferencePairDataset(data_dir)
    model = Transformer(CONFIG).cuda()
    load_initial_weights(model, ref_path)
    model = wrap_model_fsdp(compile_model(model))

    # 1. Build: every index filled, matching the direct per-pair computation.
    cache = load_or_build_reference_cache(
        model, dataset, cache_dir, ref_path, data_dir, resuming=False, microbatch_pairs=2,
    )
    worst = 0.0
    counts_ok = True
    with torch.no_grad():
        for i in range(N_PAIRS):  # every rank runs every pair: FSDP forwards are collective
            logp_sum, n_tokens = _direct_logps(model, dataset, i)
            c_sum, c_n, r_sum, r_n = cache.lookup(torch.tensor([i]), "cuda")
            counts_ok &= n_tokens.tolist() == [c_n.item(), r_n.item()]
            cached = torch.cat([c_sum, r_sum])
            worst = max(worst, ((logp_sum - cached).abs() / logp_sum.abs()).max().item())
    _check(len(cache) == N_PAIRS and counts_ok, "every index cached with the right token counts")
    _check(worst < 1e-2, f"cached log-probs match direct per-pair computation (max rel diff {worst:.2e})")

    # 2. A second call loads the saved file rather than recomputing.
    path = cache_path(cache_dir, cache_key(ref_path, data_dir, dataset.max_seq_len))
    reloaded = load_or_build_reference_cache(model, dataset, cache_dir, ref_path, data_dir, resuming=False)
    _check(path.exists() and torch.equal(reloaded.chosen_logp_sum, cache.chosen_logp_sum),
           "second call reuses the saved cache")

    # 3. Step 0: policy (train mode, with grad) vs cache gives loss ~ ln 2.
    model.train()
    worst_loss = 0.0
    for i in range(N_PAIRS):
        batch = PreferenceCollator(PAD_ID)([dataset[i]])
        logp_sum, n_tokens = sequence_logps(model(batch["input_ids"].cuda()), batch["labels"].cuda(), REAL_VOCAB)
        policy = sequence_logp(logp_sum, n_tokens, "dpo_norm")
        c_sum, c_n, r_sum, r_n = cache.lookup(batch["index"], "cuda")
        loss, _, _ = dpo_loss(policy[:1], policy[1:], sequence_logp(c_sum, c_n, "dpo_norm"),
                              sequence_logp(r_sum, r_n, "dpo_norm"), beta=5.0)
        loss.backward()
        worst_loss = max(worst_loss, abs(loss.item() - math.log(2)))
    _check(worst_loss < 5e-3, f"step-0 loss is ln 2 within tolerance (max |loss - ln 2| = {worst_loss:.2e})")

    # 4. Resuming without a cache file raises.
    try:
        load_or_build_reference_cache(model, dataset, tmp / "empty", ref_path, data_dir, resuming=True)
        _check(False, "resuming with no cache file raises")
    except FileNotFoundError:
        _check(True, "resuming with no cache file raises")

    dist.barrier()
    if rank == 0:
        shutil.rmtree(tmp)
        print("\nAll tests passed." if not FAILURES else f"\n{len(FAILURES)} test(s) FAILED.", flush=True)
    dist.destroy_process_group()
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    main()
