"""
Each pair has a `chosen` and a `rejected` side, each a full conversation
(list of {role, content} messages ending in an assistant turn). A side is
stored as its token ids plus `label_start`: the position where the trainable
span begins. Everything before it is the prompt, rendered with the chat
template's generation prompt (for Olmo 3 Think this ends in
`<|im_start|>assistant\\n<think>`), and is masked. Everything from it to the
end of the (possibly truncated) sequence is the model's own output and is
trainable, ending in EOS unless truncated.

Labels are aligned with the input tokens (label t is token t, or
IGNORE_INDEX); they are NOT pre-shifted like the pretraining loader's. The
shift happens once, when computing log-probs.

On disk (written by scripts/tokenize_dpo_data.py):
    tokens.bin   flat uint32 token ids, chosen then rejected for each pair
    pairs.npy    one PAIR_DTYPE record per pair (offsets, lengths, label starts)
    ids.json     the original dataset `id` of each pair, by index
    meta.json    tokenizer, real_vocab, pad_token_id, max_seq_len, counts
The pair's position in pairs.npy is its `index` (0..N-1), the key the
reference log-prob cache is looked up by.
"""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

IGNORE_INDEX = -1  # matches the pretraining trainer's ignore_index

PAIR_DTYPE = np.dtype(
    [
        ("chosen_offset", np.int64),
        ("chosen_len", np.int32),
        ("chosen_label_start", np.int32),
        ("rejected_offset", np.int64),
        ("rejected_len", np.int32),
        ("rejected_label_start", np.int32),
    ]
)

# Reasons a pair is dropped (keys of the tokenization report's drop counts).
DROP_NO_TRAINABLE = "no_trainable_tokens"
DROP_EOS_IN_CHOSEN = "literal_eos_in_chosen"


@dataclass
class TokenizedSide:
    input_ids: list[int]
    label_start: int  # first trainable position
    full_len: int  # length before truncation
    truncated: bool


def tokenize_side(messages: list[dict], tokenizer, max_seq_len: int) -> TokenizedSide:
    """Render a conversation with the tokenizer's chat template and find where
    the final assistant turn's generated part starts.

    The masked prefix is the conversation up to the last message, rendered with
    `add_generation_prompt=True`; it must be a token-exact prefix of the full
    rendering, otherwise masking would be misaligned and this raises. The
    sequence is right-truncated to `max_seq_len` (the tokenizer's own
    truncation side), as open-instruct does.
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("last message must be the assistant turn")

    # Apply chat template returns something like this:
    #
    # <|im_start|>system
    # blah blah
    # <|im_start|>user
    # blah blah<|im_end|>
    # <|im_start|>assistant
    # <think> blah blah </think>
    # <|endoftext|>
    #
    # The prompt ends at `assistant\n<think>`, full text is end to end, trainable part is everything after `<think>`

    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("generation-prompt tokens are not a prefix of the full conversation's tokens")
    
    return TokenizedSide(
        input_ids=full_ids[:max_seq_len], # truncate to max_seq_len
        label_start=len(prompt_ids), # everything after the prompt is trainable
        full_len=len(full_ids), # the length before truncation (for reporting)
        truncated=len(full_ids) > max_seq_len, # whether the full conversation was truncated (for reporting)
    )


def tokenize_pair(row: dict[str, Any], tokenizer, max_seq_len: int) -> dict[str, Any]:
    """Tokenize one Dolci-style row ({prompt, chosen, rejected}).

    Returns the tokenized sides plus `drop_reason` ("" if the pair is kept).
    Raises if the row is malformed (not a single-turn [user, assistant]
    conversation, prompt mismatch between the two sides, or `prompt` not
    matching the user turn), since that indicates a data problem rather than
    a pair to skip.
    """
    chosen, rejected = row["chosen"], row["rejected"]
    # only single-turn data is supported,
    # each side must be exactly one user prompt and one assistant response
    for side in (chosen, rejected):
        if [m["role"] for m in side] != ["user", "assistant"]:
            raise ValueError(f"expected a single-turn [user, assistant] conversation (id={row.get('id')})")
    # both sides must share the same user turn (prompt)
    if chosen[0] != rejected[0]:
        raise ValueError(f"chosen and rejected have different prompts (id={row.get('id')})")
    # check the prompt in the chosen/rejected data is the same as the `prompt` field
    # only check chosen here since we have already checked chosen[0] == rejected[0]
    if "prompt" in row and chosen[0]["content"] != row["prompt"]:
        raise ValueError(f"`prompt` does not match the user turn (id={row.get('id')})")

    # c and r are TokenizedSide objects containing tokenized input_ids, label_start, full_len, and truncated
    c = tokenize_side(chosen, tokenizer, max_seq_len)
    r = tokenize_side(rejected, tokenizer, max_seq_len)

    drop_reason = ""
    # avoid EOS string appearing mid-response in chosen content 
    if tokenizer.eos_token in chosen[-1]["content"]:
        drop_reason = DROP_EOS_IN_CHOSEN
    # if the tokenized user prompt is longer than max_seq_len, then we have no trainable tokens
    elif c.label_start >= len(c.input_ids) or r.label_start >= len(r.input_ids):
        drop_reason = DROP_NO_TRAINABLE

    return {
        "chosen_input_ids": c.input_ids,
        "chosen_label_start": c.label_start,
        "chosen_full_len": c.full_len,
        "chosen_truncated": c.truncated,
        "rejected_input_ids": r.input_ids,
        "rejected_label_start": r.label_start,
        "rejected_full_len": r.full_len,
        "rejected_truncated": r.truncated,
        "drop_reason": drop_reason,
    }


def make_labels(input_ids: torch.Tensor, label_start: int) -> torch.Tensor:
    labels = input_ids.clone()
    labels[:label_start] = IGNORE_INDEX # everything before label_start has value -1 (not trainable)
    return labels


class PreferencePairDataset(Dataset):
    """Reads the tokenized pairs written by scripts/tokenize_dpo_data.py.

    Item i is pair `index` i: chosen/rejected input ids and aligned labels
    (int64), plus the index itself for the reference-cache lookup.
    """

    def __init__(self, path: str | Path):
        path = Path(path)
        self.meta = json.loads((path / "meta.json").read_text())
        self._tokens = np.memmap(path / "tokens.bin", dtype=np.uint32, mode="r")
        self._pairs = np.load(path / "pairs.npy")
        self.real_vocab: int = self.meta["real_vocab"]
        self.pad_token_id: int = self.meta["pad_token_id"]
        self.max_seq_len: int = self.meta["max_seq_len"]

    def __len__(self) -> int:
        return len(self._pairs)

    def _side(self, offset: int, length: int, label_start: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.from_numpy(np.asarray(self._tokens[offset : offset + length]).astype(np.int64))
        return ids, make_labels(ids, label_start)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        p = self._pairs[idx]
        chosen_ids, chosen_labels = self._side(p["chosen_offset"], p["chosen_len"], p["chosen_label_start"])
        rejected_ids, rejected_labels = self._side(p["rejected_offset"], p["rejected_len"], p["rejected_label_start"])
        return {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_ids,
            "rejected_labels": rejected_labels,
            "index": idx,
        }


class PreferenceCollator:
    """Right-pads a list of pairs into one batch of 2B rows: the B chosen
    sequences first, then the B rejected ones, all padded to the longest.

    Pad positions get `pad_token_id` as input and IGNORE_INDEX as label. Right
    padding needs no attention mask: attention is causal, so real tokens (which
    come first) never attend to the trailing pads, and each row starts at
    position 0 so RoPE positions are unaffected.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, items: list[dict]) -> dict[str, torch.Tensor]:
        seqs = [it["chosen_input_ids"] for it in items] + [it["rejected_input_ids"] for it in items] # [chosen, chosen, chosen, ..., rejected, rejected, rejected, ...], len(seqs) = 2B
        labs = [it["chosen_labels"] for it in items] + [it["rejected_labels"] for it in items]
        T = max(len(s) for s in seqs) # find longest sequence length in items, T = max sequence length for the batch
        
        input_ids = torch.full((len(seqs), T), fill_value=self.pad_token_id, dtype=torch.long) # [2B, T] matrix filled with pad_token_id
        labels = torch.full((len(seqs), T), IGNORE_INDEX, dtype=torch.long) # [2B, T] matrix filled with -1

        for row, (s, l) in enumerate(zip(seqs, labs)): # s = input_ids for a sequence, l = labels for that sequence
            input_ids[row, : len(s)] = s
            labels[row, : len(l)] = l
        return {
            "input_ids": input_ids, # [2B, T]
            "labels": labels, # [2B, T]
            "index": torch.tensor([it["index"] for it in items], dtype=torch.long), # [B]
        }


class _SkipFirst(Sampler):
    """Yields `sampler`'s indices, skipping the first `start` of them (resume)."""

    def __init__(self, sampler: Sampler):
        self.sampler = sampler
        self.start = 0

    def __len__(self) -> int:
        return len(self.sampler) - self.start

    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.start, None)


class PreferenceDataLoader:
    """Yields collated micro-batches of `microbatch_pairs` pairs for this rank.

    Order: PyTorch's shuffled DistributedSampler, seeded, with drop_last=True so
    every rank gets the same number of pairs (n_pairs // world_size); each rank
    takes every world_size-th index of the epoch's shuffle. When an epoch runs
    out, the next one starts with a new shuffle (set_epoch).

    Resume: the state records the epoch and how many micro-batches this rank
    has consumed in it; the restored loader re-creates that epoch's order and
    skips those micro-batches without loading them. Resuming with a different
    world size or micro-batch size would change which pairs were consumed, so
    it raises.
    """

    def __init__(
        self,
        dataset: PreferencePairDataset,
        microbatch_pairs: int,
        rank: int,
        world_size: int,
        seed: int = 42,
        num_workers: int = 2,
    ):
        self.dataset = dataset
        self.batch_size = microbatch_pairs
        self.rank = rank
        self.world_size = world_size

        self._sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=True
        )
        self._skip = _SkipFirst(self._sampler)
        self._loader = DataLoader(
            dataset,
            batch_size=microbatch_pairs,
            sampler=self._skip,
            collate_fn=PreferenceCollator(dataset.pad_token_id),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
        self._epoch = 0
        self._batches_this_epoch = 0 # number of batches consumed in the current epoch (for resume)
        self._pending_skip_batches = 0 # number of batches to skip at the start of the next epoch (for resume)
        self._iter = None

    @property
    def batches_per_epoch(self) -> int:
        """Micro-batches per rank per epoch."""
        return len(self._sampler) // self.batch_size

    def _reset_iter(self) -> None:
        self._sampler.set_epoch(self._epoch)
        self._skip.start = self._pending_skip_batches * self.batch_size
        self._pending_skip_batches = 0
        self._iter = iter(self._loader)

    def __iter__(self) -> "PreferenceDataLoader":
        if self._iter is None:
            self._reset_iter()
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._iter is None:
            self._reset_iter()
        try:
            batch = next(self._iter)
        except StopIteration:
            self._epoch += 1
            self._batches_this_epoch = 0
            self._reset_iter()
            batch = next(self._iter)
        self._batches_this_epoch += 1
        return batch

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self._epoch,
            "batches_this_epoch": self._batches_this_epoch,
            "world_size": self.world_size,
            "microbatch_pairs": self.batch_size,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        if state["world_size"] != self.world_size or state["microbatch_pairs"] != self.batch_size:
            raise ValueError(
                f"cannot resume the data order: checkpoint has world_size={state['world_size']}, "
                f"microbatch_pairs={state['microbatch_pairs']}; this run has world_size={self.world_size}, "
                f"microbatch_pairs={self.batch_size}"
            )
        self._epoch = state["epoch"]
        self._batches_this_epoch = state["batches_this_epoch"]
        self._pending_skip_batches = self._batches_this_epoch
        self._iter = None
