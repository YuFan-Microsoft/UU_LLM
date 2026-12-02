#!/usr/bin/env python3
"""Layer-2 GRPO data: RL_User_Profile_Layer2_inferred -> verl parquet with fixed batches.

Each user row becomes one Layer-2 merge prompt (already built by l2/data_prepare/prepare_l2_data.py).
Rows are ordered deterministically by rl_data.row_key(seed, user_id). Training rows come from `train_1w`, cut into
single-language batches of --batch_size (each language's remainder dropped, batches shuffled with --seed), mirroring
l1/prepare_data.py so future batch-level rewards can reuse the exact same batch alignment. Validation rows come from
`test_1w` (held-out users, distinct prompts, grouped by language).

    <output_dir>/train.parquet   verl RL rows, batch after batch (train with data.shuffle=False)
    <output_dir>/val.parquet     validation rows from test_1w
    <output_dir>/meta.json       settings, dataset, and batch / prompt-length metadata checked by run_l2_grpo.sh
"""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
GRPO_DIR = HERE.parents[1]
UU_LLM = GRPO_DIR.parents[2]
for _path in (str(UU_LLM / "code" / "inference"), str(GRPO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from l2.rl_trainer import rl_data as l2_rl_data  # noqa: E402
from utils import build_prompt_ids  # noqa: E402

DATA_SOURCE = "user_profile_l2"
VAL_BATCH_ID = "val"
FORMAT_VERSION = 2
DATASET = f"{l2_rl_data.HF_REPO}/{l2_rl_data.HF_CONFIG_NAME}"


def build_example(row: dict, encode, max_prompt_length: int) -> dict | None:
    """Turn one RL_User_Profile_Layer2_inferred row into a verl RL row, or None when overlong / empty."""
    content = row.get("prompt") or ""
    prev_snapshot = l2_rl_data.normalize_interests(row.get("prev_snapshot"))
    delta = l2_rl_data.normalize_interests(row.get("delta"))
    if not content or not prev_snapshot or not delta:
        return None
    prompt_tokens = len(encode(content)) if encode is not None else int(row.get("prompt_tokens") or 0)
    if prompt_tokens <= 0 or prompt_tokens > max_prompt_length:
        return None
    future = [
        {"date": str(b.get("date", ""))[:10], "source": str(b.get("source", "")), "action": str(b.get("action", ""))}
        for b in (row.get("future_behaviors") or [])
        if isinstance(b, dict) and b.get("action")
    ]
    ref_decisions = l2_rl_data.normalize_ref_decisions(row.get("ref_decisions"))
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": content}],
        "ability": "user_profile",
        "reward_model": {"style": "rule", "ground_truth": [b["action"] for b in future]},
        "extra_info": {
            "user_id": str(row["user_id"]),
            "language": row.get("language") or "und",
            "date": str(row.get("date") or ""),
            "content": content,
            "prompt_tokens": int(prompt_tokens),
            "n_snapshot": len(prev_snapshot),
            "n_delta": len(delta),
            "prev_snapshot": prev_snapshot,
            "delta": delta,
            "future": future,
            "ref_decisions": ref_decisions,
        },
    }


def make_encoder(tokenizer_path: str):
    from transformers import AutoProcessor

    chat_tokenizer = AutoProcessor.from_pretrained(tokenizer_path, trust_remote_code=True).tokenizer

    def encode(content: str) -> list[int]:
        return build_prompt_ids(chat_tokenizer, [{"role": "user", "content": content}])

    return encode


def accepted(
    rows: list[dict],
    seed: int,
    max_prompt_length: int,
    wanted: int | None,
    distinct: bool,
    language_filter: set[str] | None = None,
    encode=None,
    log_every: int = 5000,
) -> tuple[list[dict], int]:
    """Build up to `wanted` accepted verl rows in seeded row_key(seed, user_id) order."""
    if language_filter:
        rows = [row for row in rows if row.get("language") in language_filter]
    ordered = sorted(rows, key=lambda row: l2_rl_data.row_key(seed, str(row["user_id"]).encode()))
    kept, contents, skipped = [], set(), 0
    start = time.time()
    for idx, row in enumerate(ordered, 1):
        example = build_example(row, encode, max_prompt_length)
        if example is None or (distinct and example["extra_info"]["content"] in contents):
            skipped += 1
        else:
            contents.add(example["extra_info"]["content"])
            kept.append(example)
            if wanted is not None and len(kept) == wanted:
                break
        if log_every and idx % log_every == 0:
            rate = idx / max(time.time() - start, 1e-6)
            print(f"processed {idx}/{len(ordered)} rows ({len(kept)} kept, {skipped} skipped, {rate:.0f} rows/s)",
                  flush=True)
    return kept, skipped


def language_batches(rows: list[dict], batch_size: int, seed: int) -> list[list[dict]]:
    """Single-language batches of batch_size rows (each language's remainder dropped), in seeded batch order."""
    by_language: dict[str, list[dict]] = {}
    for row in rows:
        by_language.setdefault(row["extra_info"]["language"], []).append(row)
    batches = [
        group[start:start + batch_size]
        for group in by_language.values()
        for start in range(0, len(group) - batch_size + 1, batch_size)
    ]
    random.Random(seed).shuffle(batches)
    return batches


def assign_batches(rows: list[dict], split: str, batch_size: int | None) -> None:
    """Attach index / split / batch_id to every row's extra_info."""
    if batch_size is None:
        rows.sort(key=lambda row: row["extra_info"]["language"])
    for index, row in enumerate(rows):
        extra = row["extra_info"]
        batch_id = f"{VAL_BATCH_ID}-{extra['language']}" if batch_size is None else f"train-{index // batch_size:06d}"
        extra.update(index=index, split=split, batch_id=batch_id)


def select(args: argparse.Namespace, encode=None) -> tuple[list[dict], list[dict]]:
    """Select (val rows from test_1w, train rows from train_1w)."""
    if encode is None and not args.use_cached_prompt_tokens:
        encode = make_encoder(args.tokenizer)
    language_filter = {lang.strip() for lang in args.language.split(",") if lang.strip()} if args.language else None

    with l2_rl_data.rl_data_files(args.data_dir, args.val_split) as paths:
        test_rows = l2_rl_data.load_source_rows(paths)
    val, val_skipped = accepted(
        test_rows, args.seed, args.max_prompt_length, args.num_val or None, distinct=True,
        language_filter=language_filter, encode=encode, log_every=args.log_every,
    )

    with l2_rl_data.rl_data_files(args.data_dir, args.train_split) as paths:
        train_source = l2_rl_data.load_source_rows(paths)
    wanted_train = 4 * args.num_train_batches * args.batch_size + 1024 if args.num_train_batches else None
    rows, train_skipped = accepted(
        train_source, args.seed, args.max_prompt_length, wanted_train, distinct=False,
        language_filter=language_filter, encode=encode, log_every=args.log_every,
    )
    batches = language_batches(rows, args.batch_size, args.seed)
    if args.num_train_batches:
        batches = batches[:args.num_train_batches]
    train = [row for batch in batches for row in batch]
    if (args.num_val and len(val) < args.num_val) or not train or (
        args.num_train_batches and len(batches) < args.num_train_batches
    ):
        raise SystemExit(f"Not enough rows: {len(val)} val, {len(batches)} train batches")
    print(
        f"kept {len(val)} val ({args.val_split}, {val_skipped} skipped) + "
        f"{len(train)} train ({args.train_split}, {len(batches)} single-language batches of {args.batch_size}, "
        f"{train_skipped} skipped, {len(rows) - len(train)} beyond the batches)",
        flush=True,
    )
    return val, train


def write(args: argparse.Namespace, val: list[dict], train: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    assign_batches(val, "val", None)
    assign_batches(train, "train", args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train), args.output_dir / "train.parquet")
    pq.write_table(pa.Table.from_pylist(val), args.output_dir / "val.parquet")

    tokens = [row["extra_info"]["prompt_tokens"] for row in val + train]
    languages: dict[str, int] = {}
    for row in train[::args.batch_size]:
        lang = row["extra_info"]["language"]
        languages[lang] = languages.get(lang, 0) + 1

    def ref_stats(split_rows: list[dict]) -> dict:
        labeled = sum(1 for r in split_rows if r["extra_info"].get("ref_decisions"))
        n_merge = sum(
            1 for r in split_rows for d in r["extra_info"].get("ref_decisions", []) if d.get("action") == "merge"
        )
        n_add = sum(
            1 for r in split_rows for d in r["extra_info"].get("ref_decisions", []) if d.get("action") == "add"
        )
        total = n_merge + n_add
        return {
            "labeled_rows": labeled,
            "ref_merge_ratio": round(n_merge / total, 4) if total else 0.0,
        }

    train_ref = ref_stats(train)
    val_ref = ref_stats(val)
    meta = {
        "dataset": DATASET,
        "format_version": FORMAT_VERSION,
        "seed": args.seed,
        "splits": {"train": args.train_split, "val": args.val_split},
        "batch_size": args.batch_size,
        "train_rows": len(train),
        "train_batches": len(train) // args.batch_size,
        "val_rows": len(val),
        "train_labeled_rows": train_ref["labeled_rows"],
        "val_labeled_rows": val_ref["labeled_rows"],
        "train_ref_merge_ratio": train_ref["ref_merge_ratio"],
        "val_ref_merge_ratio": val_ref["ref_merge_ratio"],
        "train_batches_per_language": dict(sorted(languages.items(), key=lambda item: -item[1])),
        "max_prompt_length": args.max_prompt_length,
        "max_prompt_tokens": max(tokens),
        "tokenizer": args.tokenizer,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"-> {args.output_dir}/{{train,val}}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default=l2_rl_data.DEFAULT_CHECKPOINT,
                        help="Checkpoint whose tokenizer / chat template measures prompt length")
    parser.add_argument("--data_dir", type=Path,
                        help="Local RL_User_Profile_Layer2_inferred folder (<split>-*.parquet or <split>.jsonl); "
                             "default downloads from Hugging Face to a temporary directory")
    parser.add_argument("--train_split", choices=l2_rl_data.SPLITS, default="train_1w")
    parser.add_argument("--val_split", choices=l2_rl_data.SPLITS, default="test_1w")
    parser.add_argument("--batch_size", type=int, default=64, help="data.train_batch_size of the run (prompts)")
    parser.add_argument("--num_train_batches", type=int, default=0, help="Training batches to keep (0 = all)")
    parser.add_argument("--num_val", type=int, default=64, help="Validation prompts from val_split (0 = all)")
    parser.add_argument("--max_prompt_length", type=int, default=17408, help="data.max_prompt_length of the run")
    parser.add_argument("--language", default="", help="Optional comma-separated language filter, e.g. 'zh,en'")
    parser.add_argument("--use_cached_prompt_tokens", action="store_true",
                        help="Trust source prompt_tokens column instead of re-tokenizing with --tokenizer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=5000)
    args = parser.parse_args()
    write(args, *select(args))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
