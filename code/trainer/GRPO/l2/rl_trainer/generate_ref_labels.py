#!/usr/bin/env python3
"""Stage 1 of Layer-2 GRPO: generate per-delta reference merge/add labels using the SFT checkpoint.

Reads train.parquet and val.parquet produced by prepare_data.py, runs multi-GPU vLLM inference (one engine per visible
GPU, loaded once across splits) to sample --n Layer-2 outputs per prompt, filters to outputs passing the 3-rule gate
(l2_reward.check_gate), aggregates per-delta majority-vote (action, snapshot_interest_name) reference decisions, and
writes labeled train.parquet, val.parquet, and updated meta.json to --output_dir.

Each row's extra_info gains:
    ref_decisions: [
        {"delta_interest_name": str, "action": "merge" | "add", "snapshot_interest_name": str},
        ...
    ]
where snapshot_interest_name is "" when action == "add" (uniform non-null Parquet struct schema).
"""

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
GRPO_DIR = HERE.parents[1]
UU_LLM = GRPO_DIR.parents[2]
for _path in (str(UU_LLM / "code" / "inference"), str(GRPO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from l2.rl_trainer import l2_reward  # noqa: E402
from l2.rl_trainer.rl_data import DEFAULT_CHECKPOINT  # noqa: E402
import user_profile_rules  # noqa: E402
from utils import MAX_MODEL_LEN, build_prompt_ids, dumps, new_item  # noqa: E402

DEFAULT_SPLITS = ("val", "train")


def aggregate_ref_decisions(payload: dict, samples: list[dict]) -> tuple[list[dict], dict]:
    """Aggregate per-delta reference decisions via majority vote over gate-passing samples.

    Prefers samples that pass l2_reward.check_gate; falls back to JSON-valid samples only if none pass the gate.
    Tie-break is deterministic: higher vote count -> prefer "merge" over "add" -> lexicographical snapshot name.
    """
    snapshot_items = user_profile_rules.dicts(payload.get("snapshot"))
    delta_items = user_profile_rules.dicts(payload.get("delta"))
    snapshot_names = [i["interest_name"] for i in snapshot_items if isinstance(i.get("interest_name"), str)]
    delta_names = [i["interest_name"] for i in delta_items if isinstance(i.get("interest_name"), str)]
    snapshot_exact = set(snapshot_names)
    snapshot_by_norm: dict[str, str] = {}
    for name in snapshot_names:
        norm = user_profile_rules.normalize_name(name)
        if norm and norm not in snapshot_by_norm:
            snapshot_by_norm[norm] = name

    gate_passed: list[dict] = []
    json_valid: list[dict] = []
    for sample in samples:
        rules, output = l2_reward.check_gate(payload, sample.get("text", ""), sample.get("finish_reason"))
        if output is None:
            continue
        if rules["rule_pass"]:
            gate_passed.append(output)
        if rules["json_valid"]:
            json_valid.append(output)

    if gate_passed:
        pool = gate_passed
        source = "gate_pass"
    elif json_valid:
        pool = json_valid
        source = "json_valid_fallback"
    else:
        return [], {
            "source": "none",
            "n_samples": len(samples),
            "n_gate_pass": 0,
            "n_json_valid": 0,
            "n_ref_merge": 0,
            "n_ref_add": 0,
            "avg_vote_agreement": 0.0,
        }

    ref_decisions: list[dict] = []
    agreements: list[float] = []
    n_ref_merge = 0
    n_ref_add = 0

    for delta_name in delta_names:
        norm_delta = user_profile_rules.normalize_name(delta_name)
        votes: Counter[tuple[str, str]] = Counter()
        for output in pool:
            matched_decs = [
                d for d in output.get("decisions", [])
                if isinstance(d, dict) and d.get("delta_interest_name") == delta_name
            ]
            if len(matched_decs) != 1:
                continue
            dec = matched_decs[0]
            action = dec.get("action")
            if action == "add":
                if norm_delta and norm_delta in snapshot_by_norm:
                    continue
                votes[("add", "")] += 1
            elif action == "merge":
                snap_name = dec.get("snapshot_interest_name")
                norm_snap = user_profile_rules.normalize_name(snap_name)
                if snap_name in snapshot_exact and norm_snap in snapshot_by_norm:
                    votes[("merge", norm_snap)] += 1

        if not votes:
            if norm_delta and norm_delta in snapshot_by_norm:
                action, norm_snap = "merge", norm_delta
                agreement = 1.0
            else:
                continue
        else:
            (action, norm_snap), win_votes = min(
                votes.items(),
                key=lambda kv: (-kv[1], 0 if kv[0][0] == "merge" else 1, kv[0][1]),
            )
            agreement = win_votes / sum(votes.values())

        agreements.append(agreement)
        if action == "merge":
            n_ref_merge += 1
            canonical_snap = snapshot_by_norm[norm_snap]
        else:
            n_ref_add += 1
            canonical_snap = ""
        ref_decisions.append({
            "delta_interest_name": delta_name,
            "action": action,
            "snapshot_interest_name": canonical_snap,
        })

    return ref_decisions, {
        "source": source,
        "n_samples": len(samples),
        "n_gate_pass": len(gate_passed),
        "n_json_valid": len(json_valid),
        "n_ref_merge": n_ref_merge,
        "n_ref_add": n_ref_add,
        "avg_vote_agreement": float(statistics.mean(agreements)) if agreements else 0.0,
    }


def _label_engine(
    rank: int,
    gpu: str,
    args: argparse.Namespace,
    split_tasks: list[tuple[str, list[tuple[int, str, str]]]],
    shard_dir: Path,
) -> None:
    """One vLLM engine on one GPU: loads checkpoint once and labels its shard of every requested split."""
    try:
        from transformers import AutoProcessor
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        from vllm import LLM, SamplingParams

        import run_inference

        if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):  # transformers 5 + vLLM 0.24
            PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
        tokenizer = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True).tokenizer

        llm = LLM(
            model=args.checkpoint,
            hf_overrides={"architectures": ["Qwen3_5ForConditionalGeneration"]},
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            seed=args.seed + rank,
            trust_remote_code=True,
            disable_log_stats=True,
            **run_inference.engine_kwargs(args),
        )

        effective_top_p = 1.0 if args.temperature == 0 else args.top_p
        for split, rows in split_tasks:
            if not rows:
                continue
            started = time.time()
            items = []
            for row_idx, user_id, content in rows:
                prompt_ids = build_prompt_ids(tokenizer, [{"role": "user", "content": content}])
                item = new_item(f"{split}|{user_id}|{row_idx}", prompt_ids)
                budget = min(item["budget"], args.max_model_len - len(prompt_ids))
                if args.max_tokens:
                    budget = min(budget, args.max_tokens)
                if budget <= 0:
                    raise ValueError(
                        f"{split} row {row_idx} ({user_id}): prompt length {len(prompt_ids)} >= max_model_len "
                        f"{args.max_model_len}"
                    )
                item["budget"] = budget
                items.append({**item, "row_idx": row_idx, "content": content})

            params = [
                SamplingParams(
                    n=args.n,
                    max_tokens=item["budget"],
                    temperature=args.temperature,
                    top_p=effective_top_p,
                    seed=args.seed + item["row_idx"],
                )
                for item in items
            ]
            outputs = llm.generate(
                [{"prompt_token_ids": item["prompt_ids"]} for item in items],
                params,
                use_tqdm=rank == 0,
            )

            shard_path = shard_dir / f"{split}_{rank}.jsonl"
            tmp_path = shard_path.with_name(shard_path.name + ".tmp")
            n_gate_rows = 0
            with tmp_path.open("w", encoding="utf-8") as sink:
                for item, output in zip(items, outputs):
                    payload = l2_reward.input_payload(item["content"])
                    samples = [
                        {"text": s.text, "finish_reason": s.finish_reason}
                        for s in output.outputs
                    ]
                    ref_decisions, stats = aggregate_ref_decisions(payload, samples)
                    if stats["source"] == "gate_pass":
                        n_gate_rows += 1
                    sink.write(dumps({
                        "row_idx": item["row_idx"],
                        "ref_decisions": ref_decisions,
                        "stats": stats,
                    }) + "\n")
            os.replace(tmp_path, shard_path)
            print(
                f"[engine {rank} GPU {gpu}] {split}: labeled {len(items)} rows "
                f"({n_gate_rows} gate_pass) in {time.time() - started:.1f}s",
                flush=True,
            )
    except BaseException:
        print(
            f"\n===== vLLM label engine {rank} (GPU {gpu}) failed =====\n{traceback.format_exc()}"
            f"===== end of engine {rank} error =====\n",
            flush=True,
        )
        raise


def summarize_split(rows: list[dict], stats_by_idx: dict[int, dict]) -> dict:
    """Compute split-level summary stats for meta.json."""
    total_samples = sum(s["n_samples"] for s in stats_by_idx.values())
    total_gate_samples = sum(s["n_gate_pass"] for s in stats_by_idx.values())
    total_ref_merge = sum(s["n_ref_merge"] for s in stats_by_idx.values())
    total_ref_add = sum(s["n_ref_add"] for s in stats_by_idx.values())
    total_ref_decisions = total_ref_merge + total_ref_add
    agreements = [s["avg_vote_agreement"] for s in stats_by_idx.values() if s["source"] != "none"]
    sources = Counter(s["source"] for s in stats_by_idx.values())
    return {
        "rows": len(rows),
        "labeled_rows": sum(1 for row in rows if row["extra_info"].get("ref_decisions")),
        "gate_pass_rows": sources.get("gate_pass", 0),
        "fallback_rows": sources.get("json_valid_fallback", 0),
        "unlabeled_rows": sources.get("none", 0),
        "sample_gate_pass_rate": round(total_gate_samples / total_samples, 4) if total_samples else 0.0,
        "ref_merge_ratio": round(total_ref_merge / total_ref_decisions, 4) if total_ref_decisions else 0.0,
        "total_ref_merges": total_ref_merge,
        "total_ref_adds": total_ref_add,
        "avg_vote_agreement": round(float(statistics.mean(agreements)), 4) if agreements else 0.0,
    }


def run(args: argparse.Namespace) -> None:
    if args.temperature == 0:
        if args.n != 1:
            raise SystemExit("Greedy decoding (--temperature 0) requires --n 1 in vLLM")
        args.top_p = 1.0

    import pyarrow as pa
    import pyarrow.parquet as pq

    import run_inference
    from utils import visible_gpus

    for key, value in run_inference.ENGINE_PRESETS[args.engine_preset].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    splits = list(args.splits)
    tables_by_split: dict[str, list[dict]] = {}
    for split in splits:
        path = args.input_dir / f"{split}.parquet"
        if not path.is_file():
            raise SystemExit(f"Missing input parquet: {path}")
        tables_by_split[split] = pq.read_table(path).to_pylist()

    max_rows = max((len(rows) for rows in tables_by_split.values()), default=0)
    gpus = visible_gpus()[:args.num_gpus or None][:max(1, max_rows)]
    if not gpus:
        raise SystemExit("No visible GPUs found for Stage-1 reference labeling")

    print(
        f"Stage-1 labeling with {args.checkpoint} on {len(gpus)} GPU(s) ({','.join(gpus)}): "
        f"n={args.n}, temp={args.temperature}, top_p={args.top_p}, preset={args.engine_preset}",
        flush=True,
    )
    for split, rows in tables_by_split.items():
        print(f"  {split}: {len(rows)} prompts", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / ".label_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    context = mp.get_context("spawn")
    original_devices, original_port = os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("VLLM_PORT")
    port_base = int(original_port) if original_port and original_port.isdigit() else run_inference.DEFAULT_VLLM_PORT_BASE
    processes = []
    for rank, gpu in enumerate(gpus):
        split_tasks = [
            (
                split,
                [
                    (idx, str(rows[idx]["extra_info"]["user_id"]), rows[idx]["extra_info"]["content"])
                    for idx in range(rank, len(rows), len(gpus))
                ],
            )
            for split, rows in tables_by_split.items()
        ]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        os.environ["VLLM_PORT"] = str(port_base + rank * run_inference.PORTS_PER_ENGINE)
        process = context.Process(target=_label_engine, args=(rank, gpu, args, split_tasks, shard_dir))
        process.start()
        processes.append(process)
    for name, value in (("CUDA_VISIBLE_DEVICES", original_devices), ("VLLM_PORT", original_port)):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    while any(process.is_alive() for process in processes):
        if any(process.exitcode not in (None, 0) for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
            break
        time.sleep(2)
    for process in processes:
        process.join()
    errors = [(rank, process.exitcode) for rank, process in enumerate(processes) if process.exitcode != 0]
    if errors:
        raise RuntimeError(
            "vLLM label engine failed: "
            + ", ".join(f"engine {rank} (GPU {gpus[rank]}) exit code {code}" for rank, code in errors)
        )

    split_summaries: dict[str, dict] = {}
    for split, rows in tables_by_split.items():
        refs_by_idx: dict[int, list[dict]] = {}
        stats_by_idx: dict[int, dict] = {}
        for rank in range(len(gpus)):
            shard_path = shard_dir / f"{split}_{rank}.jsonl"
            if not shard_path.is_file():
                continue
            with shard_path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    refs_by_idx[rec["row_idx"]] = rec["ref_decisions"]
                    stats_by_idx[rec["row_idx"]] = rec["stats"]
        if len(refs_by_idx) != len(rows):
            raise RuntimeError(f"{split}: expected {len(rows)} labeled rows, got {len(refs_by_idx)}")

        for idx, row in enumerate(rows):
            row["extra_info"]["ref_decisions"] = refs_by_idx[idx]

        out_path = args.output_dir / f"{split}.parquet"
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp_path)
        os.replace(tmp_path, out_path)
        split_summaries[split] = summarize_split(rows, stats_by_idx)
        print(f"Wrote {out_path} ({json.dumps(split_summaries[split])})", flush=True)

    shutil.rmtree(shard_dir)

    meta_in = args.input_dir / "meta.json"
    meta = json.loads(meta_in.read_text(encoding="utf-8")) if meta_in.is_file() else {}
    meta["ref_labels"] = {
        "checkpoint": str(args.checkpoint),
        "n": args.n,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "splits": split_summaries,
    }
    meta_out = args.output_dir / "meta.json"
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"-> {meta_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="Unlabeled data directory from prepare_data.py (train.parquet, val.parquet, meta.json)")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output directory for labeled parquets and meta.json")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="SFT checkpoint used to generate reference merge/add labels")
    parser.add_argument("--splits", nargs="+", choices=DEFAULT_SPLITS, default=list(DEFAULT_SPLITS))
    parser.add_argument("--n", type=int, default=5,
                        help="Samples per prompt for per-delta majority vote (use --n 1 --temperature 0 for greedy)")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_model_len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=0, help="GPUs to use (0 = all visible)")
    parser.add_argument("--engine_preset", default="best", help="run_inference.ENGINE_PRESETS preset name")
    # Optional vLLM engine overrides (None -> filled from engine_preset)
    parser.add_argument("--gpu_memory_utilization", type=float, default=None)
    parser.add_argument("--max_num_seqs", type=int, default=None)
    parser.add_argument("--max_num_batched_tokens", type=int, default=None)
    parser.add_argument("--kv_cache_dtype", default=None)
    parser.add_argument("--mamba_ssm_cache_dtype", default=None)
    parser.add_argument("--attention_backend", default=None)
    parser.add_argument("--language_model_only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--async_scheduling", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(parse_args())
