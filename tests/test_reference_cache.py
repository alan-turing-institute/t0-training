"""Phase 7 validation, single process: reference cache sharding, key, storage,
load-or-build behaviour and the step-0 loss. The multi-rank FSDP checks are in
tests/test_reference_cache_dist.py (run with torchrun).
"""

import math

import pytest
import torch

from t0_training.data.preference_dataset import PreferenceCollator, PreferencePairDataset
from t0_training.model.transformer import Transformer
from t0_training.train.dpo_loss import dpo_loss, sequence_logp, sequence_logps
from t0_training.train import reference_cache as rc
from tests.test_reference_cache_dist import CONFIG, N_PAIRS, PAD_ID, REAL_VOCAB, write_tiny_dataset

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA (flash-attn)")


# ---------------------------------------------------------------------------
# Sharding across ranks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 7, 16, 17])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 16])
def test_rank_indices_cover_every_index_once_in_order(n, world_size):
    shares = [rc.rank_indices(n, r, world_size) for r in range(world_size)]
    assert len({len(s) for s in shares}) == 1  # equal length: same number of forwards per rank
    assert len(shares[0]) == math.ceil(n / world_size)
    assert set().union(*map(set, shares)) == set(range(n))  # every index covered
    for s in shares:
        assert s == sorted(s)  # in index order; padding only repeats the last index
    if n >= world_size:  # every rank has a real share: contiguous, disjoint, in rank order
        assert [i for s in shares for i in sorted(set(s))] == list(range(n))


# ---------------------------------------------------------------------------
# Key
# ---------------------------------------------------------------------------


def _files(tmp_path):
    data, ref = tmp_path / "data", tmp_path / "ref.pt"
    write_tiny_dataset(data)
    torch.save({"w": torch.zeros(1)}, ref)
    return data, ref


def test_cache_key_stable_and_sensitive(tmp_path):
    data, ref = _files(tmp_path)
    key = rc.cache_key(ref, data, 128)
    assert rc.cache_key(ref, data, 128) == key
    assert rc.cache_key(ref, data, 64) != key  # max_seq_len
    write_tiny_dataset(data, seed=1)
    assert rc.cache_key(ref, data, 128) != key  # dataset
    key = rc.cache_key(ref, data, 128)
    torch.save({"w": torch.ones(2)}, ref)
    assert rc.cache_key(ref, data, 128) != key  # reference checkpoint


# ---------------------------------------------------------------------------
# Build, save, load
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rc")
    data, ref = tmp / "data", tmp / "ref.pt"
    write_tiny_dataset(data)
    torch.manual_seed(0)
    torch.save({k: v.to(torch.bfloat16) for k, v in Transformer(CONFIG).state_dict().items()}, ref)
    return tmp, data, ref


def _model(ref):
    model = Transformer(CONFIG).cuda()
    model.load_state_dict(torch.load(ref, weights_only=True))
    return model.to(torch.bfloat16)


@requires_gpu
def test_compute_matches_direct_per_pair(tiny):
    _, data, ref = tiny
    model, dataset = _model(ref), PreferencePairDataset(data)
    cache = rc.compute_reference_cache(model, dataset, microbatch_pairs=3)  # partial last micro-batch
    assert len(cache) == N_PAIRS
    with torch.no_grad():
        for i in range(N_PAIRS):
            batch = PreferenceCollator(PAD_ID)([dataset[i]])
            logp_sum, n_tokens = sequence_logps(model(batch["input_ids"].cuda()), batch["labels"].cuda(), REAL_VOCAB)
            c_sum, c_n, r_sum, r_n = cache.lookup(torch.tensor([i]), "cuda")
            assert n_tokens.tolist() == [c_n.item(), r_n.item()]
            torch.testing.assert_close(logp_sum, torch.cat([c_sum, r_sum]), rtol=1e-2, atol=1e-2)
    assert model.training  # train/eval mode restored


@requires_gpu
def test_load_or_build_builds_once_then_reuses(tiny, tmp_path, monkeypatch):
    _, data, ref = tiny
    model, dataset = _model(ref), PreferencePairDataset(data)
    built = rc.load_or_build_reference_cache(model, dataset, tmp_path, ref, data, resuming=False)
    path = rc.cache_path(tmp_path, rc.cache_key(ref, data, dataset.max_seq_len))
    assert path.exists() and not path.with_suffix(".tmp").exists()

    def _fail(*args, **kwargs):
        raise AssertionError("should have loaded the saved cache")

    monkeypatch.setattr(rc, "compute_reference_cache", _fail)
    loaded = rc.load_or_build_reference_cache(model, dataset, tmp_path, ref, data, resuming=False)
    for f in rc._FIELDS:
        assert torch.equal(getattr(loaded, f), getattr(built, f))
    # Loading also works when resuming, as long as the file exists.
    rc.load_or_build_reference_cache(model, dataset, tmp_path, ref, data, resuming=True)


def test_resuming_without_cache_raises(tmp_path):
    data, ref = _files(tmp_path)
    with pytest.raises(FileNotFoundError, match="build-reference-cache-only"):
        rc.load_or_build_reference_cache(None, PreferencePairDataset(data), tmp_path / "c", ref, data, resuming=True)


def test_load_rejects_wrong_key_or_length(tmp_path):
    cache = rc.ReferenceCache(torch.zeros(3), torch.ones(3, dtype=torch.long), torch.zeros(3), torch.ones(3, dtype=torch.long))
    path = tmp_path / "c.pt"
    rc.save_reference_cache(cache, path, key="abc")
    assert torch.equal(rc.load_reference_cache(path, "abc", 3).chosen_n_tokens, cache.chosen_n_tokens)
    with pytest.raises(ValueError, match="key"):
        rc.load_reference_cache(path, "xyz", 3)
    with pytest.raises(ValueError, match="pairs"):
        rc.load_reference_cache(path, "abc", 4)


# ---------------------------------------------------------------------------
# Step 0
# ---------------------------------------------------------------------------


@requires_gpu
def test_step0_loss_is_ln2(tiny):
    _, data, ref = tiny
    model, dataset = _model(ref), PreferencePairDataset(data)
    cache = rc.compute_reference_cache(model, dataset)
    model.train()
    for i in range(N_PAIRS):
        batch = PreferenceCollator(PAD_ID)([dataset[i]])
        logp_sum, n_tokens = sequence_logps(model(batch["input_ids"].cuda()), batch["labels"].cuda(), REAL_VOCAB)
        policy = sequence_logp(logp_sum, n_tokens, "dpo_norm")
        c_sum, c_n, r_sum, r_n = cache.lookup(batch["index"], "cuda")
        loss, _, _ = dpo_loss(policy[:1], policy[1:], sequence_logp(c_sum, c_n, "dpo_norm"),
                              sequence_logp(r_sum, r_n, "dpo_norm"), beta=5.0)
        assert loss.item() == pytest.approx(math.log(2), abs=5e-3)
