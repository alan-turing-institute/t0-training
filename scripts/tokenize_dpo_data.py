"""Tokenizes a preference dataset and saves to
disk for DPO training, and writes a length / filtering report.

Usage:
    uv run --no-sync python scripts/tokenize_dpo_data.py \\
        --output data/dpo/dolci-think-dpo-7b

Output files are described in t0_training/data/preference_dataset.py.
"""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from t0_training.data.preference_dataset import PAIR_DTYPE, tokenize_pair
from t0_training.model.config import config_7b_yarn

DEFAULT_DATASET = "allenai/Dolci-Think-DPO-7B"
DEFAULT_TOKENIZER = "allenai/Olmo-3-7B-Think-SFT"


def _percentiles(x: np.ndarray) -> dict[str, float]:
    qs = [50, 90, 99, 100]
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | {"mean": float(x.mean())}


def build_report(ds, kept: np.ndarray, max_seq_len: int) -> dict:
    """Length and filtering statistics over all rows (lengths before
    truncation) and over the kept pairs (lengths as stored)."""
    c_full = np.asarray(ds["chosen_full_len"]) # length of chosen seq before truncation
    r_full = np.asarray(ds["rejected_full_len"]) # length of rejected seq before truncation
    c_trunc = np.asarray(ds["chosen_truncated"]) # bool
    r_trunc = np.asarray(ds["rejected_truncated"]) # bool
    c_len = np.minimum(c_full, max_seq_len)[kept] # mimimum of c_full vs max_seq_len for each value in c_full, then slice the array to only include the kept rows
    r_len = np.minimum(r_full, max_seq_len)[kept] # mimimum of r_full vs max_seq_len for each value in r_full, then slice the array to only include the kept rows
    longest = np.maximum(c_len, r_len) # max length of either pair (after truncation)
    return {
        "rows": len(ds),
        "pairs_kept": int(kept.sum()),
        "dropped": dict(Counter(r for r in ds["drop_reason"] if r)), # count of dropped rows by reason
        "truncated": {
            "chosen_sides": int(c_trunc.sum()), # count of truncated chosen sides
            "rejected_sides": int(r_trunc.sum()), # count of truncated rejected sides
            "pairs_with_any_truncated_side": int((c_trunc | r_trunc).sum()),
        },
        "full_length_before_truncation": {"chosen": _percentiles(c_full), "rejected": _percentiles(r_full)},
        "chosen_longer_than_rejected_frac": float((c_full > r_full).mean()),
        # One pair per micro-step, right-padded to the longer side.
        "padding_frac_of_computed_tokens": float(1 - (c_len + r_len).sum() / (2 * longest).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-seq-len", type=int, default=config_7b_yarn.max_seq_len)
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--num-proc", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Only tokenize the first N rows (for testing).")
    args = parser.parse_args()

    # create output directory
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    # load dataset
    raw = load_dataset(args.dataset, split=args.split)
    if args.limit is not None:
        raw = raw.select(range(args.limit))
    print(f"Tokenizing {len(raw)} rows with {args.tokenizer} (max_seq_len={args.max_seq_len})...")

    # tokenize and add new columns to dataset
    ds = raw.map(
        partial(tokenize_pair, tokenizer=tokenizer, max_seq_len=args.max_seq_len),
        remove_columns=[c for c in raw.column_names if c != "id"], # drop columns except id
        num_proc=args.num_proc,
    )

    drop_reason = np.asarray(ds["drop_reason"]) # array with "" or drop reason, len(ds)
    kept = drop_reason == "" # True (1) if drop reason is "", otherwise False (0), len(ds)
    kept_rows = np.flatnonzero(kept) # return all True indices (row numbers), len(no. of kept rows)

    pairs = np.zeros(len(kept_rows), dtype=PAIR_DTYPE) # array of zeros, each element is six zeros, keeps track of offset, length, and label start for each side of the pair
    ids = []
    offset = 0
    with open(out / "tokens.bin", "wb") as f:
        for i, row_idx in enumerate(kept_rows):
            row = ds[int(row_idx)]
            ids.append(row["id"]) # id column is preserved from the original dataset
            for side in ("chosen", "rejected"):
                toks = np.asarray(row[f"{side}_input_ids"], dtype=np.uint32)
                f.write(toks.tobytes())
                pairs[i][f"{side}_offset"] = offset
                pairs[i][f"{side}_len"] = len(toks)
                pairs[i][f"{side}_label_start"] = row[f"{side}_label_start"]
                offset += len(toks)
            if (i + 1) % 20_000 == 0:
                print(f"  wrote {i + 1}/{len(kept_rows)} pairs")

    np.save(out / "pairs.npy", pairs)
    (out / "ids.json").write_text(json.dumps(ids))
    meta = {
        "dataset": args.dataset,
        "split": args.split,
        "limit": args.limit,
        "tokenizer": args.tokenizer,
        "real_vocab": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_seq_len": args.max_seq_len,
        "n_pairs": len(kept_rows),
        "n_tokens": offset,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    report = build_report(ds, kept, args.max_seq_len)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {len(kept_rows)} pairs ({offset} tokens) to {out}")


if __name__ == "__main__":
    main()
