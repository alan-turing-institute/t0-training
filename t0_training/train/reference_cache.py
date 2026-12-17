"""Reference log-prob cache for DPO.

There is no separate reference model. Before the first optimizer step, the
policy loaded from the reference checkpoint (at step 0 it *is* the reference) runs once over the whole
training set under torch.no_grad(), and each pair's reference values are
stored by the pair's `index` (its position in the tokenized dataset).
Training then looks them up instead of running a second model. Follows
open-instruct's `build_reference_logprobs_cache`.

Stored per pair: chosen/rejected summed log-prob (fp32) and trainable-token
count, so either loss type can be computed from the same cache.

The cache is saved to disk under a key derived from the reference checkpoint, the
tokenized dataset and max_seq_len. It is only ever built at step 0: when
resuming a run, a missing cache is an error, so it is never computed from a
partly trained policy.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from t0_training.data.preference_dataset import PreferenceCollator, PreferencePairDataset
from t0_training.train.dpo_loss import sequence_logps

CACHE_FORMAT_VERSION = 1
_FIELDS = ("chosen_logp_sum", "chosen_n_tokens", "rejected_logp_sum", "rejected_n_tokens")


@dataclass
class ReferenceCache:
    chosen_logp_sum: torch.Tensor  # [N_pairs] fp32
    chosen_n_tokens: torch.Tensor  # [N_pairs] int64
    rejected_logp_sum: torch.Tensor  # [N_pairs] fp32
    rejected_n_tokens: torch.Tensor  # [N_pairs] int64

    def __len__(self) -> int:
        return len(self.chosen_logp_sum)

    def lookup(self, index: torch.Tensor, device: torch.device | str) -> tuple[torch.Tensor, ...]:
        """(chosen_logp_sum, chosen_n_tokens, rejected_logp_sum, rejected_n_tokens)
        for the given pair indices (the collator's batch["index"]), on `device`.
        
        Parameters
        ----------
        index : torch.Tensor
            A 1D tensor of pair indices to look up in the cache.
        device : torch.device | str
            The device to return the tensors on.
        
        Notes
        -----
        If `index` is a n-length tensor, the returned tuple contains n-length tensors.
        e.g. index = tensor([x, x, x, x]) says we want values for these 4 pair indices, returns a tuple of (4,4,4,4) on the target device.
        """

        index = index.cpu()
        return tuple(getattr(self, f)[index].to(device) for f in _FIELDS)


def cache_key(ref_checkpoint: str | Path, tokenized_data: str | Path, max_seq_len: int) -> str:
    """Identifies the (reference model, dataset, max_seq_len) a cache was built from.

    The reference checkpoint (tens of GB) is identified by its resolved path, size
    and modification time rather than by hashing its contents. The dataset by
    its meta.json, the full pairs.npy (offsets, lengths, label starts) and the
    size of tokens.bin.
    """
    ref = Path(ref_checkpoint).resolve()
    data = Path(tokenized_data).resolve()
    ref_stat = ref.stat()
    h = hashlib.sha256()
    h.update(json.dumps({
        "format_version": CACHE_FORMAT_VERSION,
        "ref_checkpoint": str(ref),
        "ref_size": ref_stat.st_size,
        "ref_mtime_ns": ref_stat.st_mtime_ns,
        "data_meta": json.loads((data / "meta.json").read_text()),
        "tokens_size": (data / "tokens.bin").stat().st_size,
        "max_seq_len": max_seq_len,
    }, sort_keys=True).encode())
    h.update((data / "pairs.npy").read_bytes())
    return h.hexdigest()[:16]


def cache_path(cache_dir: str | Path, key: str) -> Path:
    return Path(cache_dir) / f"reference_logps_{key}.pt"


def rank_indices(n: int, rank: int, world_size: int) -> list[int]:
    """This rank's contiguous share of indices 0..n-1, in order.

    Shares differ in size by at most one; every rank's list is padded (by
    repeating its last index) to the same length, ceil(n / world_size), because
    with FSDP every rank must run the same number of forward passes. A padded
    entry recomputes a pair this rank already has, so it changes nothing.
    """
    base, extra = divmod(n, world_size)
    start = rank * base + min(rank, extra)
    share = list(range(start, start + base + (rank < extra))) # list of indices for which this rank is responsible, from start to end, (rank < extra) is 1 for any ranks which take extra data
    length = math.ceil(n / world_size) # how many pieces of data each rank should have
    pad = share[-1] if len(share) else 0
    return share + ([pad] * (length - len(share))) # pad to `length` by repeating the last index so every rank has the same no. of pieces of data.

@torch.no_grad()
def compute_reference_cache(
    model: torch.nn.Module,
    dataset: PreferencePairDataset,
    microbatch_pairs: int = 1,
    log_every: int | None = None,
) -> ReferenceCache:
    """Runs `model` over every pair once and gathers each pair's summed
    log-prob and token count on every rank.

    Each rank fills its share into tensors initialised to a sentinel (-inf
    for log-probs, -1 for counts); an all-reduce (max) combines them, and any
    index still holding a sentinel raises.
    """
    distributed = dist.is_available() and dist.is_initialized() # bool
    rank, world_size = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    device = torch.device("cuda", torch.cuda.current_device())
    n = len(dataset) # no. of pairs, i.e. 2n = no of sequences

    chosen_sum = torch.full((n,), float("-inf"), device=device)
    rejected_sum = torch.full((n,), float("-inf"), device=device)
    chosen_n = torch.full((n,), -1, dtype=torch.long, device=device)
    rejected_n = torch.full((n,), -1, dtype=torch.long, device=device)

    collator = PreferenceCollator(dataset.pad_token_id)
    indices = rank_indices(n, rank, world_size)
    batches = [indices[i : i + microbatch_pairs] for i in range(0, len(indices), microbatch_pairs)]

    was_training = model.training # bool
    model.eval()
    for step, batch_indices in enumerate(batches):
        batch = collator([dataset[i] for i in batch_indices])
        logits = model(batch["input_ids"].to(device, non_blocking=True)) # non_blocking uses cudaMemcpyAsync 
        logp_sum, n_tokens = sequence_logps(logits, batch["labels"].to(device, non_blocking=True), dataset.real_vocab) # [N] -log probabilities of the target sequence, [N] no. of trainable tokens in the sequence
        b = len(batch_indices) # no. of pairs in the batch
        idx = batch["index"].to(device)
        chosen_sum[idx] = logp_sum[:b]
        rejected_sum[idx] = logp_sum[b:]
        chosen_n[idx] = n_tokens[:b]
        rejected_n[idx] = n_tokens[b:]
        if log_every and rank == 0 and (step + 1) % log_every == 0:
            print(f"  reference cache: {step + 1}/{len(batches)} batches on rank 0", flush=True)
    model.train(was_training)
    # reshard() to drop bf16 gathered copies of the top level model weights
    if hasattr(model, "reshard"):
        model.reshard()

    if distributed:
        for t in (chosen_sum, rejected_sum, chosen_n, rejected_n):
            dist.all_reduce(t, op=dist.ReduceOp.MAX)

    missing = (chosen_sum == float("-inf")) | (rejected_sum == float("-inf")) | (chosen_n < 0) | (rejected_n < 0)
    if missing.any():
        raise RuntimeError(f"reference cache is missing {int(missing.sum())} of {n} pairs after the all-reduce")

    return ReferenceCache(chosen_sum.cpu(), chosen_n.cpu(), rejected_sum.cpu(), rejected_n.cpu())


def save_reference_cache(cache: ReferenceCache, path: str | Path, key: str) -> None:
    """Writes to a temporary file and renames it, so a crash never leaves a
    partial file under the real name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format_version": CACHE_FORMAT_VERSION, "key": key, **{f: getattr(cache, f) for f in _FIELDS}}, tmp)
    os.replace(tmp, path)


def load_reference_cache(path: str | Path, expected_key: str, expected_len: int) -> ReferenceCache:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != CACHE_FORMAT_VERSION or saved.get("key") != expected_key:
        raise ValueError(f"reference cache {path} does not match this run (format or key differs)")
    cache = ReferenceCache(**{f: saved[f] for f in _FIELDS})
    if len(cache) != expected_len:
        raise ValueError(f"reference cache {path} has {len(cache)} pairs, dataset has {expected_len}")
    return cache


def load_or_build_reference_cache(
    model: torch.nn.Module,
    dataset: PreferencePairDataset,
    cache_dir: str | Path,
    ref_checkpoint: str | Path,
    tokenized_data: str | Path,
    resuming: bool,
    microbatch_pairs: int = 1,
    log_every: int | None = None,
) -> ReferenceCache:
    """Loads the cache for this (reference, dataset, max_seq_len) if it exists;
    otherwise builds it with `model`, which must be the policy freshly loaded
    from `ref_checkpoint`.

    When `resuming`, the model has been trained, so a missing cache raises
    rather than being rebuilt from it.

    Parameters
    ----------
    ref_checkpoint : str | Path
        The initial policy weights (the SFT model), which are also the reference
        model. The cached log-probs depend on it, so it is part of the cache key.
    tokenized_data : str | Path
        The tokenized dataset, used to identify the cache.
    resuming : bool
        True if the model has been trained and is being resumed.
    """
    key = cache_key(ref_checkpoint, tokenized_data, dataset.max_seq_len)
    path = cache_path(cache_dir, key)
    # load
    if path.exists():
        return load_reference_cache(path, key, len(dataset))
    if resuming:
        # if we are resuming then we should have pre-existing reference cache so raise error
        raise FileNotFoundError(
            f"Resuming, but the reference cache {path} does not exist. It must be built from the reference "
            f"checkpoint, not the partly trained policy: run scripts/train_dpo.py --build-reference-cache-only."
        )

    # build
    cache = compute_reference_cache(model, dataset, microbatch_pairs, log_every)
    distributed = dist.is_available() and dist.is_initialized()
    if not distributed or dist.get_rank() == 0:
        save_reference_cache(cache, path, key)
    if distributed:
        dist.barrier()
    return cache
