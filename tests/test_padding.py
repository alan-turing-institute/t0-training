"""Phase 5 validation: right-padded batches.

Two sequences of different lengths run alone and then together in one
right-padded batch (built by PreferenceCollator) give the same real-token
logits, up to bf16 kernel rounding. A left-padded batch of the same sequences
differs, which confirms the test can tell the two apart.

Uses a tiny model with YaRN RoPE and a sliding window shorter than the
sequences, so full-attention, sliding-window and YaRN paths are all covered.
"""

import pytest
import torch

from t0_training.data.preference_dataset import PreferenceCollator, make_labels
from t0_training.model.config import TransformerConfig
from t0_training.model.transformer import Transformer

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA (flash-attn)")

PAD_ID = 0
LONG, SHORT = 96, 41

_CFG = TransformerConfig(
    d_model=128,
    n_heads=4,
    n_kv_heads=4,
    n_layers=4,
    ffn_hidden_dim=256,
    vocab_size=512,
    max_seq_len=128,
    sliding_window_pattern=(16, 16, 16, -1),
    rope_scaling_factor=8.0,
    rope_beta_fast=32.0,
    rope_beta_slow=1.0,
    rope_original_max_position_embeddings=32,
    rope_attention_factor=1.2079441541679836,
)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    model = Transformer(_CFG).cuda().to(torch.bfloat16).eval()
    # Real tokens avoid the pad id, so a pad can never be mistaken for one.
    chosen = torch.randint(1, _CFG.vocab_size, (LONG,))
    rejected = torch.randint(1, _CFG.vocab_size, (SHORT,))
    return model, chosen, rejected


@torch.no_grad()
def _logits(model, input_ids):
    return model(input_ids.cuda()).float()


def _max_rel_diff(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


@requires_gpu
def test_right_padded_batch_matches_unpadded(setup):
    model, chosen, rejected = setup
    item = {
        "chosen_input_ids": chosen, "chosen_labels": make_labels(chosen, 5),
        "rejected_input_ids": rejected, "rejected_labels": make_labels(rejected, 5),
        "index": 0,
    }
    batch = PreferenceCollator(PAD_ID)([item])
    assert batch["input_ids"].shape == (2, LONG) # [2B, T], B = 1
    assert (batch["input_ids"][1, SHORT:] == PAD_ID).all()  # rejected row right-padded

    batched = _logits(model, batch["input_ids"])
    alone_chosen = _logits(model, chosen.unsqueeze(0))[0] 
    alone_rejected = _logits(model, rejected.unsqueeze(0))[0]

    # bf16 rounding only: a batch of 2 can pick different matmul kernels than a batch of 1.
    assert _max_rel_diff(batched[0], alone_chosen) < 2e-2 # batched[0] is the chosen row
    assert _max_rel_diff(batched[1, :SHORT], alone_rejected) < 2e-2 # batched[1] is the rejected row, [:SHORT] slices it to only the actual tokens
    # Same argmax at every real position.
    assert torch.equal(batched[0].argmax(-1), alone_chosen.argmax(-1))
    assert torch.equal(batched[1, :SHORT].argmax(-1), alone_rejected.argmax(-1))



@requires_gpu
def test_left_padded_batch_differs(setup):
    model, chosen, rejected = setup
    n_pad = LONG - SHORT
    left = torch.cat([torch.full((n_pad,), PAD_ID), rejected]) # this does left padding, with PAD_ID * n_pad tokens followed by rejected tokens
    batched = _logits(model, torch.stack([chosen, left]))
    alone_rejected = _logits(model, rejected.unsqueeze(0))[0]

    # Pads come first, so real tokens attend to them and sit at shifted RoPE positions.
    assert _max_rel_diff(batched[1, n_pad:], alone_rejected) > 0.2
