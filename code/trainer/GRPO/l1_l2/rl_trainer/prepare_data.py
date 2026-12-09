#!/usr/bin/env python3
"""Joint Layer-1 + Layer-2 GRPO data: merge prepared L1 and L2 verl parquets into interleaved multi-task batches.

Training batch i (data.train_batch_size = --l1_batch + --l2_batch prompts, read with data.shuffle=False) holds:
  - One complete single-language Layer-1 batch of --l1_batch prompts (sharing one batch_id = one L1 candidate pool in
    <l1_dir>/pools.parquet), and
  - One Layer-2 batch of --l2_batch prompts (carrying fixed SFT `ref_decisions` from HF),
interleaved in proportion (L1, L2, L1, L2, ... for equal sizes) so every reward worker receives both tasks evenly.
Stops when either task runs out (or at --num_steps). Validation concatenates both tasks' val.parquet rows.

Outputs under --output_dir:
    train.parquet   interleaved L1 + L2 verl rows, batch after batch
    val.parquet     combined L1 + L2 validation rows
    meta.json       settings, source dirs, pool_file, and row/label counts verified by run_l1_l2_grpo.sh
"""

import argparse
import json
from pathlib import Path
import sys

GRPO_DIR = Path(__file__).resolve().parents[2]
if str(GRPO_DIR) not in sys.path:
    sys.path.insert(0, str(GRPO_DIR))

from l1.prepare_data import DATA_SOURCE as L1_SOURCE, DATASET as L1_DATASET, POOL_FORMAT_VERSION as L1_FORMAT_VERSION
from l2.rl_trainer.prepare_data import (
    DATA_SOURCE as L2_SOURCE,
    DATASET as L2_DATASET,
    FORMAT_VERSION as L2_FORMAT_VERSION,
)

FORMAT_VERSION = 1


def union_schema(l1_schema, l2_schema):
    """Widen L1's Parquet schema with L2's extra_info fields (preserving shared column types)."""
    import pyarrow as pa

    for name in ("data_source", "prompt", "ability", "reward_model"):
        if not l1_schema.field(name).type.equals(l2_schema.field(name).type):
            raise SystemExit(f"{name}: Layer-1 {l1_schema.field(name).type} != Layer-2 {l2_schema.field(name).type}")
    l1_extra = l1_schema.field("extra_info").type
    l2_extra = l2_schema.field("extra_info").type
    fields = list(l1_extra)
    for field in l2_extra:
        idx = l1_extra.get_field_index(field.name)
        if idx < 0:
            fields.append(field)
        elif not l1_extra.field(idx).type.equals(field.type):
            raise SystemExit(
                f"extra_info.{field.name}: Layer-1 {l1_extra.field(idx).type} != Layer-2 {field.type}"
            )
    if all(field.name != "index" for field in fields):
        fields.append(pa.field("index", pa.int64()))
    return pa.schema([
        pa.field("extra_info", pa.struct(fields)) if field.name == "extra_info" else field
        for field in l1_schema
    ])


def chunks(path: Path, size: int):
    """Yield lists of exactly `size` rows from a Parquet file in order (trailing partial chunk dropped)."""
    import pyarrow.parquet as pq

    buffer = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size):
        buffer.extend(batch.to_pylist())
        while len(buffer) >= size:
            yield buffer[:size]
            buffer = buffer[size:]


def interleave(a: list, b: list) -> list:
    """Merge `a` and `b` in proportion while preserving each list's internal order (`a` first on ties)."""
    if not a:
        return list(b)
    if not b:
        return list(a)
    tagged = (
        [(i / len(a), 0, row) for i, row in enumerate(a)]
        + [(j / len(b), 1, row) for j, row in enumerate(b)]
    )
    tagged.sort(key=lambda item: item[:2])
    return [row for _, _, row in tagged]


def normalize_rows(rows: list[dict], schema, start_index: int):
    """Align every row's extra_info to the union schema (None for missing task fields) and assign fresh index."""
    import pyarrow as pa

    names = [field.name for field in schema.field("extra_info").type]
    out = []
    for offset, row in enumerate(rows):
        extra = row["extra_info"]
        normalized_extra = {name: extra.get(name) for name in names}
        normalized_extra["index"] = start_index + offset
        out.append({**row, "extra_info": normalized_extra})
    return pa.Table.from_pylist(out, schema=schema)


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--l1_dir", type=Path, required=True, help="l1/prepare_data.py output directory")
    parser.add_argument("--l2_dir", type=Path, required=True, help="l2/rl_trainer/prepare_data.py output directory")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--l1_batch", type=int, default=64, help="L1 prompts per joint training batch")
    parser.add_argument("--l2_batch", type=int, default=64, help="L2 prompts per joint training batch")
    parser.add_argument("--num_steps", type=int, default=0, help="Joint training batches to write (0 = max available)")
    args = parser.parse_args()

    l1_meta = json.loads((args.l1_dir / "meta.json").read_text(encoding="utf-8"))
    if l1_meta.get("dataset") != L1_DATASET or l1_meta.get("pool_format_version") != L1_FORMAT_VERSION:
        raise SystemExit(
            f"{args.l1_dir}/meta.json: expected {L1_DATASET} (pool v{L1_FORMAT_VERSION}), "
            f"got {l1_meta.get('dataset')} (v{l1_meta.get('pool_format_version')})"
        )
    if l1_meta["batch_size"] != args.l1_batch:
        raise SystemExit(f"{args.l1_dir}: L1 batch_size {l1_meta['batch_size']} != --l1_batch {args.l1_batch}")

    l2_meta = json.loads((args.l2_dir / "meta.json").read_text(encoding="utf-8"))
    if l2_meta.get("dataset") != L2_DATASET or l2_meta.get("format_version") != L2_FORMAT_VERSION:
        raise SystemExit(
            f"{args.l2_dir}/meta.json: expected {L2_DATASET} (v{L2_FORMAT_VERSION}), "
            f"got {l2_meta.get('dataset')} (v{l2_meta.get('format_version')})"
        )
    if l2_meta["batch_size"] != args.l2_batch:
        raise SystemExit(f"{args.l2_dir}: L2 batch_size {l2_meta['batch_size']} != --l2_batch {args.l2_batch}")

    schema = union_schema(
        pq.read_schema(args.l1_dir / "train.parquet"),
        pq.read_schema(args.l2_dir / "train.parquet"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    steps = 0
    l2_train_labeled = 0
    max_prompt_tokens = 0
    train_path = args.output_dir / "train.parquet"
    train_tmp = train_path.with_name(train_path.name + ".tmp")
    with pq.ParquetWriter(train_tmp, schema) as writer:
        for l1_rows, l2_rows in zip(
            chunks(args.l1_dir / "train.parquet", args.l1_batch),
            chunks(args.l2_dir / "train.parquet", args.l2_batch),
        ):
            if (
                {row["data_source"] for row in l1_rows} != {L1_SOURCE}
                or len({row["extra_info"]["batch_id"] for row in l1_rows}) != 1
            ):
                raise SystemExit(f"L1 rows of joint batch {steps}: expected one single-language {L1_SOURCE} pool")
            if {row["data_source"] for row in l2_rows} != {L2_SOURCE}:
                raise SystemExit(f"L2 rows of joint batch {steps}: expected all {L2_SOURCE}")
            l2_train_labeled += sum(1 for r in l2_rows if r["extra_info"].get("ref_decisions"))
            batch_rows = interleave(l1_rows, l2_rows)
            max_prompt_tokens = max(
                max_prompt_tokens, max(int(r["extra_info"]["prompt_tokens"]) for r in batch_rows)
            )
            start = steps * (args.l1_batch + args.l2_batch)
            writer.write_table(normalize_rows(batch_rows, schema, start))
            steps += 1
            if args.num_steps and steps == args.num_steps:
                break
    if not steps or (args.num_steps and steps < args.num_steps):
        train_tmp.unlink(missing_ok=True)
        raise SystemExit(f"Only {steps} joint batches built, wanted {args.num_steps or 'at least 1'}")
    train_tmp.replace(train_path)

    l1_val = pq.read_table(args.l1_dir / "val.parquet").to_pylist()
    l2_val = pq.read_table(args.l2_dir / "val.parquet").to_pylist()
    val_rows = l1_val + l2_val
    max_prompt_tokens = max(max_prompt_tokens, max(int(r["extra_info"]["prompt_tokens"]) for r in val_rows))
    val_path = args.output_dir / "val.parquet"
    val_tmp = val_path.with_name(val_path.name + ".tmp")
    pq.write_table(normalize_rows(val_rows, schema, 0), val_tmp)
    val_tmp.replace(val_path)

    meta = {
        "format_version": FORMAT_VERSION,
        "l1_dir": str(args.l1_dir.resolve()),
        "l2_dir": str(args.l2_dir.resolve()),
        "pool_file": str((args.l1_dir / "pools.parquet").resolve()),
        "l1_batch": args.l1_batch,
        "l1_pool_batches": int(l1_meta.get("pool_batches", 1)),
        "l2_batch": args.l2_batch,
        "train_batch_size": args.l1_batch + args.l2_batch,
        "train_batches": steps,
        "train_rows": steps * (args.l1_batch + args.l2_batch),
        "val_rows": {L1_SOURCE: len(l1_val), L2_SOURCE: len(l2_val)},
        "l2_train_labeled_rows": l2_train_labeled,
        "l2_val_labeled_rows": sum(1 for r in l2_val if r["extra_info"].get("ref_decisions")),
        "max_prompt_length": max(int(l1_meta["max_prompt_length"]), int(l2_meta["max_prompt_length"])),
        "max_prompt_tokens": max_prompt_tokens,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    print(f"-> {args.output_dir}/{{train,val}}.parquet")


if __name__ == "__main__":
    main()
