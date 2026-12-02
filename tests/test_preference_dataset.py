"""Phase 4 validation: preference-pair tokenization, storage, dataset and collator.

Uses the real Olmo-3-7B-Think-SFT tokenizer (from the local HF cache), since
the masking depends on its exact chat template.
"""

import json
import sys

import pytest
import torch

from t0_training.data.preference_dataset import (
    DROP_EOS_IN_CHOSEN,
    DROP_NO_TRAINABLE,
    IGNORE_INDEX,
    PreferenceCollator,
    PreferencePairDataset,
    make_labels,
    tokenize_pair,
    tokenize_side,
)

TOKENIZER_ID = "allenai/Olmo-3-7B-Think-SFT"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    except OSError:
        pytest.skip(f"{TOKENIZER_ID} tokenizer not in the local HF cache")


def _row(prompt="What is 2+2?", chosen="<think> 2 plus 2 is 4. </think>The answer is 4.",
         rejected="<think> maybe 5 </think>The answer is 5.", row_id="row-0"):
    user = {"role": "user", "content": prompt}
    return {
        "id": row_id,
        "prompt": prompt,
        "chosen": [user, {"role": "assistant", "content": chosen}],
        "rejected": [user, {"role": "assistant", "content": rejected}],
    }


# ---------------------------------------------------------------------------
# Tokenizing one side
# ---------------------------------------------------------------------------


def test_rendering_structure(tok):
    side = tokenize_side(_row()["chosen"], tok, max_seq_len=16384)
    text = tok.decode(side.input_ids)
    assert text.startswith("<|im_start|>system\nYou are Olmo")  # default system prompt
    assert "<|im_start|>user\nWhat is 2+2?<|im_end|>" in text
    assert side.input_ids[-1] == tok.eos_token_id
    assert not side.truncated


def test_prompt_appears_once(tok):
    side = tokenize_side(_row(prompt="UNIQUE-PROMPT-XYZ")["chosen"], tok, max_seq_len=16384)
    assert tok.decode(side.input_ids).count("UNIQUE-PROMPT-XYZ") == 1


def test_trainable_span_starts_after_think_tag(tok):
    side = tokenize_side(_row()["chosen"], tok, max_seq_len=16384)
    masked = tok.decode(side.input_ids[: side.label_start])
    trainable = tok.decode(side.input_ids[side.label_start :])
    # The generation prompt, including the opening <think>, is masked...
    assert masked.endswith("<|im_start|>assistant\n<think>")
    # ...and training starts at the first reasoning token and runs through
    # </think>, the answer and EOS.
    assert trainable == " 2 plus 2 is 4. </think>The answer is 4.<|endoftext|>"


def test_labels_aligned_and_masked(tok):
    side = tokenize_side(_row()["chosen"], tok, max_seq_len=16384)
    ids = torch.tensor(side.input_ids)
    labels = make_labels(ids, side.label_start)
    assert labels.shape == ids.shape  # aligned, not shifted
    assert (labels[: side.label_start] == IGNORE_INDEX).all()
    assert torch.equal(labels[side.label_start :], ids[side.label_start :])


def test_right_truncation_keeps_prefix(tok):
    full = tokenize_side(_row()["chosen"], tok, max_seq_len=16384)
    max_len = full.label_start + 3
    cut = tokenize_side(_row()["chosen"], tok, max_seq_len=max_len)
    assert cut.truncated and cut.full_len == len(full.input_ids)
    assert cut.input_ids == full.input_ids[:max_len]  # right-truncated: start kept, end lost
    assert cut.label_start == full.label_start
    assert cut.input_ids[-1] != tok.eos_token_id


# ---------------------------------------------------------------------------
# Tokenizing a pair: consistency checks and filters
# ---------------------------------------------------------------------------


def test_pair_kept(tok):
    out = tokenize_pair(_row(), tok, max_seq_len=16384)
    assert out["drop_reason"] == ""


def test_over_long_side_truncated_and_kept(tok):
    long_answer = "<think> " + "step " * 200 + "</think>Done."
    row = _row(chosen=long_answer)
    prompt_len = tokenize_side(row["chosen"], tok, 16384).label_start
    out = tokenize_pair(row, tok, max_seq_len=prompt_len + 50)
    assert out["drop_reason"] == ""
    assert out["chosen_truncated"] and not out["rejected_truncated"]
    assert len(out["chosen_input_ids"]) == prompt_len + 50


def test_no_trainable_tokens_dropped(tok):
    row = _row()
    prompt_len = tokenize_side(row["chosen"], tok, 16384).label_start
    out = tokenize_pair(row, tok, max_seq_len=prompt_len)  # prompt fills the whole budget
    assert out["drop_reason"] == DROP_NO_TRAINABLE


def test_literal_eos_in_chosen_dropped(tok):
    row = _row(chosen="<think> GPT-2 adds <|endoftext|> tokens </think>Yes.")
    assert tokenize_pair(row, tok, 16384)["drop_reason"] == DROP_EOS_IN_CHOSEN


def test_literal_eos_in_rejected_kept(tok):
    row = _row(rejected="<think> GPT-2 adds <|endoftext|> tokens </think>No.")
    assert tokenize_pair(row, tok, 16384)["drop_reason"] == ""


def test_prompt_mismatch_raises(tok):
    row = _row()
    row["prompt"] = "something else"
    with pytest.raises(ValueError, match="prompt"):
        tokenize_pair(row, tok, 16384)


def test_multi_turn_raises(tok):
    row = _row()
    extra = [{"role": "user", "content": "follow-up"}, {"role": "assistant", "content": "<think> x </think>y"}]
    row["chosen"] = row["chosen"] + extra
    row["rejected"] = row["rejected"] + extra
    with pytest.raises(ValueError, match="single-turn"):
        tokenize_pair(row, tok, 16384)


def test_different_prompts_between_sides_raises(tok):
    row = _row()
    row["rejected"][0] = {"role": "user", "content": "different"}
    with pytest.raises(ValueError, match="different prompts"):
        tokenize_pair(row, tok, 16384)


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------


def _item(chosen, rejected, index, label_start=1):
    c, r = torch.tensor(chosen), torch.tensor(rejected)
    return {
        "chosen_input_ids": c, "chosen_labels": make_labels(c, label_start),
        "rejected_input_ids": r, "rejected_labels": make_labels(r, label_start),
        "index": index,
    }


def test_collator_right_pads_chosen_then_rejected():
    batch = PreferenceCollator(pad_token_id=99)([_item([1, 2, 3, 4], [5, 6], index=7), _item([8, 9], [10, 11, 12], index=3)])
    assert batch["input_ids"].tolist() == [
        [1, 2, 3, 4],    # chosen 0
        [8, 9, 99, 99],  # chosen 1
        [5, 6, 99, 99],  # rejected 0
        [10, 11, 12, 99],  # rejected 1
    ]
    assert batch["labels"].tolist() == [
        [-1, 2, 3, 4],
        [-1, 9, -1, -1],
        [-1, 6, -1, -1],
        [-1, 11, 12, -1],
    ]
    assert batch["index"].tolist() == [7, 3]


# ---------------------------------------------------------------------------
# End to end: tokenization script -> files -> dataset
# ---------------------------------------------------------------------------


def test_tokenize_script_end_to_end(tok, tmp_path, monkeypatch):
    rows = [
        _row(row_id="a"),
        _row(chosen="<think> mentions <|endoftext|> </think>x", row_id="b"),  # dropped: EOS in chosen
        _row(prompt="Second question?", row_id="c"),
    ]
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out_dir = tmp_path / "tokenized"

    from scripts import tokenize_dpo_data

    monkeypatch.setattr(sys, "argv", [
        "tokenize_dpo_data.py", "--dataset", str(data_dir), "--tokenizer", TOKENIZER_ID,
        "--output", str(out_dir), "--num-proc", "1", "--max-seq-len", "16384",
    ])
    tokenize_dpo_data.main()

    meta = json.loads((out_dir / "meta.json").read_text())
    report = json.loads((out_dir / "report.json").read_text())
    assert meta["real_vocab"] == len(tok) and meta["pad_token_id"] == tok.pad_token_id
    assert report["rows"] == 3 and report["pairs_kept"] == 2
    assert report["dropped"] == {DROP_EOS_IN_CHOSEN: 1}
    assert json.loads((out_dir / "ids.json").read_text()) == ["a", "c"]

    ds = PreferencePairDataset(out_dir)
    assert len(ds) == 2
    for i, row in enumerate([rows[0], rows[2]]):
        item = ds[i]
        assert item["index"] == i  # index runs 0..N-1 over kept pairs
        expected = tokenize_side(row["chosen"], tok, 16384)
        assert item["chosen_input_ids"].tolist() == expected.input_ids
        assert torch.equal(item["chosen_labels"], make_labels(item["chosen_input_ids"], expected.label_start))
        assert item["rejected_input_ids"][-1].item() == tok.eos_token_id
