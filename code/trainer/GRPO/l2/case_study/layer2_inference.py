#!/usr/bin/env python3
"""Layer-2 case study: sample rows from RL_User_Profile_Layer2_inferred, run inference with a checkpoint, and build a
self-contained HTML report to inspect merge vs add decisions.

    prepare   fixed seeded sample of RL_User_Profile_Layer2_inferred (default: 100 from test_1w) -> prompts.jsonl
    rollout   vLLM, --n (default 1) answer per prompt -> rollouts.jsonl, then report
    report    Layer-2 rule check (user_profile_rules) + merge/add stats -> summary.json, report.html
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
UU_LLM = HERE.parents[4]
sys.path.insert(0, str(UU_LLM / "code" / "inference"))
sys.path.insert(0, str(UU_LLM / "code" / "trainer" / "GRPO" / "l1"))

from rl_data import DEFAULT_CHECKPOINT, HF_REPO, hf_token, row_key  # noqa: E402
import user_profile_rules  # noqa: E402
from utils import MAX_MODEL_LEN, build_prompt_ids, dumps, new_item  # noqa: E402

HF_SUBDIR = "RL_User_Profile_Layer2_inferred"
SPLITS = ("test_1w", "train_1w")
TEMPLATE_PATH = HERE / "report_template.html"


# ---------------------------------------------------------------------------
# Data loading & normalization
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def normalize_interests(raw) -> list[dict]:
    """Accept either the simplified list of {interest_name, actual_activity, topics} or the legacy full dict."""
    items = raw.get("interests", []) if isinstance(raw, dict) else (raw or [])
    out = []
    for item in items:
        topics = [t["topic"] if isinstance(t, dict) else str(t) for t in (item.get("topics") or [])]
        out.append({
            "interest_name": item.get("interest_name", ""),
            "actual_activity": item.get("actual_activity") or "",
            "topics": topics,
        })
    return out


@contextmanager
def source_files(data_dir: Path | None, split: str):
    """Yield local parquet/jsonl paths for `split`, downloading from Hugging Face to a temporary directory if needed."""
    if data_dir is not None:
        paths = sorted(data_dir.glob(f"{split}-*.parquet")) or sorted(data_dir.glob(f"{split}.jsonl"))
        if not paths:
            raise SystemExit(f"No {split}-*.parquet or {split}.jsonl under {data_dir}")
        yield paths
        return

    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory(prefix=f"l2_case_study_{split}_") as tmp:
        print(f"Downloading {HF_REPO}/{HF_SUBDIR}/{split}-*.parquet ...", flush=True)
        snapshot_download(
            HF_REPO,
            repo_type="dataset",
            allow_patterns=[f"{HF_SUBDIR}/{split}-*.parquet"],
            local_dir=tmp,
            token=hf_token(),
        )
        paths = sorted((Path(tmp) / HF_SUBDIR).glob(f"{split}-*.parquet"))
        if not paths:
            raise SystemExit(f"No {split}-*.parquet downloaded from {HF_REPO}/{HF_SUBDIR}")
        yield paths


def load_source_rows(paths: list[Path]) -> list[dict]:
    if paths[0].suffix == ".jsonl":
        return [row for path in paths for row in read_jsonl(path)]
    import pyarrow.parquet as pq

    columns = ["user_id", "language", "date", "prompt", "prompt_tokens", "prev_snapshot", "delta", "future_behaviors"]
    rows = []
    for path in paths:
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return rows


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def prepare(args: argparse.Namespace) -> None:
    """Sample --num_prompts rows from RL_User_Profile_Layer2_inferred in seeded row_key(seed, user_id) order."""
    with source_files(args.data_dir, args.split) as paths:
        rows = load_source_rows(paths)
    if args.language:
        allowed = {lang.strip() for lang in args.language.split(",") if lang.strip()}
        rows = [row for row in rows if row.get("language") in allowed]
    rows.sort(key=lambda row: row_key(args.seed, str(row["user_id"]).encode()))
    selected = rows[:args.num_prompts] if args.num_prompts > 0 else rows
    if not selected:
        raise SystemExit("No rows matched the prepare selection")

    prompts = []
    for idx, row in enumerate(selected):
        prev_snapshot = normalize_interests(row["prev_snapshot"])
        delta = normalize_interests(row["delta"])
        future = [
            [str(b.get("date", ""))[:10], str(b.get("source", "")), str(b.get("action", ""))]
            for b in (row.get("future_behaviors") or [])
        ]
        prompts.append({
            "prompt_id": idx,
            "user_id": row["user_id"],
            "language": row.get("language", ""),
            "date": row.get("date", ""),
            "prompt": row["prompt"],
            "prompt_tokens": int(row.get("prompt_tokens") or 0),
            "prev_snapshot": prev_snapshot,
            "delta": delta,
            "future": future,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "prompts.jsonl"
    with out_path.open("w", encoding="utf-8") as sink:
        for prompt in prompts:
            sink.write(dumps(prompt) + "\n")
    langs = Counter(p["language"] for p in prompts).most_common(6)
    print(f"Prepared {len(prompts)} prompts from {HF_SUBDIR}/{args.split} "
          f"(top langs: {dict(langs)}) -> {out_path}")


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------

def rollout_engine(rank: int, gpu: str, args: argparse.Namespace, prompts: list[dict], shard_path: Path) -> None:
    """One vLLM engine on one GPU: generates --n Layer-2 answers per prompt."""
    try:
        from transformers import AutoProcessor
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        from vllm import LLM, SamplingParams

        import run_inference

        if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):  # transformers 5 + vLLM 0.24
            PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
        tokenizer = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True).tokenizer

        items = []
        for prompt in prompts:
            prompt_ids = build_prompt_ids(tokenizer, [{"role": "user", "content": prompt["prompt"]}])
            item = new_item(f"{prompt['user_id']}|{prompt['prompt_id']}", prompt_ids)
            if args.max_tokens:
                item["budget"] = min(item["budget"], args.max_tokens)
            items.append({**item, "prompt": prompt})

        llm = LLM(
            model=args.checkpoint,
            hf_overrides={"architectures": ["Qwen3_5ForConditionalGeneration"]},
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            seed=args.seed + rank,
            trust_remote_code=True,
            disable_log_stats=True,
            **run_inference.engine_kwargs(args),
        )
        params = [
            SamplingParams(
                n=args.n,
                max_tokens=item["budget"],
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + item["prompt"]["prompt_id"],
            )
            for item in items
        ]
        outputs = llm.generate([{"prompt_token_ids": item["prompt_ids"]} for item in items], params,
                               use_tqdm=rank == 0)

        with shard_path.open("w", encoding="utf-8") as sink:
            for item, output in zip(items, outputs):
                p = item["prompt"]
                sink.write(dumps({
                    "prompt_id": p["prompt_id"],
                    "user_id": p["user_id"],
                    "language": p["language"],
                    "date": p["date"],
                    "prompt": p["prompt"],
                    "model_input": tokenizer.decode(item["prompt_ids"]),
                    "prompt_tokens": len(item["prompt_ids"]),
                    "max_tokens": item["budget"],
                    "prev_snapshot": p["prev_snapshot"],
                    "delta": p["delta"],
                    "future": p["future"],
                    "samples": [
                        {"text": s.text, "finish_reason": s.finish_reason, "output_tokens": len(s.token_ids)}
                        for s in output.outputs
                    ],
                }) + "\n")
    except BaseException:
        print(f"\n===== vLLM engine {rank} (GPU {gpu}) failed =====\n{traceback.format_exc()}"
              f"===== end of engine {rank} error =====\n", flush=True)
        raise


def rollout(args: argparse.Namespace) -> None:
    """One spawned vLLM engine per visible GPU, then report."""
    import run_inference
    from utils import visible_gpus

    for key, value in run_inference.ENGINE_PRESETS[args.engine_preset].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    prompts = read_jsonl(args.output_dir / "prompts.jsonl")
    gpus = visible_gpus()[:args.num_gpus or None][:len(prompts)]
    print(f"Rolling out {len(prompts)} Layer-2 prompts x {args.n} sample(s) on {len(gpus)} GPU(s): {','.join(gpus)} "
          f"(preset {args.engine_preset}; progress shown for engine 0)", flush=True)

    shard_dir = args.output_dir / "rollout_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("spawn")
    original_devices, original_port = os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("VLLM_PORT")
    port_base = int(original_port) if original_port and original_port.isdigit() else run_inference.DEFAULT_VLLM_PORT_BASE
    processes = []
    for rank, gpu in enumerate(gpus):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        os.environ["VLLM_PORT"] = str(port_base + rank * run_inference.PORTS_PER_ENGINE)
        process = context.Process(
            target=rollout_engine,
            args=(rank, gpu, args, prompts[rank::len(gpus)], shard_dir / f"{rank}.jsonl"),
        )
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
        raise RuntimeError("vLLM engine failed: " + ", ".join(
            f"engine {rank} (GPU {gpus[rank]}) exit code {code}" for rank, code in errors
        ))

    rows = sorted(
        (row for rank in range(len(gpus)) for row in read_jsonl(shard_dir / f"{rank}.jsonl")),
        key=lambda row: row["prompt_id"],
    )
    with (args.output_dir / "rollouts.jsonl").open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(dumps(row) + "\n")
    shutil.rmtree(shard_dir)

    settings = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "n": args.n,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "engine_preset": args.engine_preset,
        "gpus": len(gpus),
    }
    (args.output_dir / "rollout_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} prompts x {args.n} sample(s) -> {args.output_dir / 'rollouts.jsonl'}")
    report(args)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return (text or "").strip().lower()


def score_l2_sample(row: dict, sample: dict, check_language: bool) -> dict:
    """Apply Layer-2 schema + user_profile_rules checks and compute merge/add summary stats."""
    text = sample["text"]
    finish_reason = sample.get("finish_reason")
    messages = [{"role": "user", "content": row["prompt"]}]

    if check_language:
        result = user_profile_rules.score_example(messages, text)
    else:
        output = user_profile_rules.parse_json_object(text)
        json_valid = output is not None and user_profile_rules.layer2_keys_valid(output)
        violations = set()
        if json_valid:
            # Structural checks without fastText language check.
            snap_names = {i["interest_name"] for i in row["prev_snapshot"]}
            delta_names = [i["interest_name"] for i in row["delta"]]
            counts = Counter()
            merges_by_snap: dict[str, list[tuple[str, str]]] = {}
            for d in output.get("decisions", []):
                dn = d.get("delta_interest_name", "")
                counts[dn] += 1
                if d.get("action") == "merge":
                    sn = d.get("snapshot_interest_name", "")
                    if sn not in snap_names:
                        violations.add("unknown_snapshot_name")
                    ns = user_profile_rules.normalize_name(sn)
                    if ns:
                        merges_by_snap.setdefault(ns, []).append(
                            (user_profile_rules.normalize_name(dn),
                             user_profile_rules.normalize_name(d.get("merged_interest_name", "")))
                        )
            if any(counts[name] == 0 for name in delta_names):
                violations.add("delta_not_covered")
            if any(c > 1 for c in counts.values()):
                violations.add("delta_decided_twice")
            for ns, entries in merges_by_snap.items():
                if len(entries) == 1:
                    nd, nm = entries[0]
                    if nd == ns != nm:
                        violations.add("same_name_merge_renamed")
                elif len({nm for _, nm in entries}) > 1:
                    violations.add("conflicting_merged_names")
        result = {
            "json_valid": json_valid,
            "violations": sorted(violations),
            "rule_pass": json_valid and not violations,
        }

    violations = list(result["violations"])
    if finish_reason == "length" and "truncated" not in violations:
        violations.append("truncated")
    json_valid = bool(result["json_valid"])
    rule_pass = bool(result["rule_pass"]) and finish_reason != "length"
    output = user_profile_rules.parse_json_object(text) if json_valid else None

    decisions = (output or {}).get("decisions", []) if json_valid else []
    n_snapshot = len(row["prev_snapshot"])
    n_delta = len(row["delta"])
    n_merge = sum(1 for d in decisions if d.get("action") == "merge")
    n_add = sum(1 for d in decisions if d.get("action") == "add")
    n_decisions = len(decisions)
    merge_ratio = (n_merge / n_decisions) if n_decisions else 0.0

    # Check if any ADD decision shares a topic or name with a snapshot interest (potential missed merge).
    delta_topics_by_name = {_norm(i["interest_name"]): {_norm(t) for t in i.get("topics", [])} for i in row["delta"]}
    snap_topics = [(_norm(i["interest_name"]), {_norm(t) for t in i.get("topics", [])}) for i in row["prev_snapshot"]]
    has_overlap_hint = False
    for d in decisions:
        if d.get("action") != "add":
            continue
        dn = _norm(d.get("delta_interest_name", ""))
        d_tps = delta_topics_by_name.get(dn, set())
        if any(sn == dn or (d_tps & s_tps) for sn, s_tps in snap_topics):
            has_overlap_hint = True
            break

    return {
        "text": text,
        "output": output,
        "violations": violations,
        "has_overlap_hint": has_overlap_hint,
        "metrics": {
            "json_valid": int(json_valid),
            "rule_pass": int(rule_pass),
            "n_snapshot": n_snapshot,
            "n_delta": n_delta,
            "n_decisions": n_decisions,
            "n_merge": n_merge,
            "n_add": n_add,
            "merge_ratio": merge_ratio,
            "n_after": n_snapshot + n_add if json_valid else n_snapshot,
            "output_tokens": sample.get("output_tokens"),
        },
    }


def summarize(scored_rows: list[dict]) -> dict:
    first = [row["samples"][0] for row in scored_rows]
    valid = [s for s in first if s["metrics"]["json_valid"]]
    total_merges = sum(s["metrics"]["n_merge"] for s in valid)
    total_adds = sum(s["metrics"]["n_add"] for s in valid)
    total_dec = total_merges + total_adds
    return {
        "prompts": len(first),
        "json_valid": statistics.mean(s["metrics"]["json_valid"] for s in first) if first else 0.0,
        "rule_pass": statistics.mean(s["metrics"]["rule_pass"] for s in first) if first else 0.0,
        "total_merges": total_merges,
        "total_adds": total_adds,
        "merge_ratio": (total_merges / total_dec) if total_dec else 0.0,
        "avg_snapshot": statistics.mean(s["metrics"]["n_snapshot"] for s in valid) if valid else 0.0,
        "avg_delta": statistics.mean(s["metrics"]["n_delta"] for s in valid) if valid else 0.0,
        "avg_after": statistics.mean(s["metrics"]["n_after"] for s in valid) if valid else 0.0,
        "cases_with_missed_merge_hint": sum(1 for s in valid if s["has_overlap_hint"]),
        "violations": dict(Counter(v for s in first for v in s["violations"]).most_common()),
    }


def write_html(path: Path, payload: dict) -> None:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(template.replace("/*__DATA__*/", encoded, 1), encoding="utf-8")


def report(args: argparse.Namespace) -> None:
    """Build summary.json and self-contained report.html from rollouts.jsonl (no GPU needed)."""
    rows = read_jsonl(args.output_dir / "rollouts.jsonl")
    settings_path = args.output_dir / "rollout_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}

    check_language = not getattr(args, "no_language_check", False)
    if check_language:
        try:
            import fasttext  # noqa: F401
        except ImportError:
            print("Warning: fasttext not installed; running report without language check.", flush=True)
            check_language = False

    scored_rows = []
    for row in rows:
        samples = [score_l2_sample(row, s, check_language=check_language) for s in row["samples"]]
        scored_rows.append({
            "id": row["prompt_id"],
            "user_id": row["user_id"],
            "language": row.get("language", ""),
            "date": row.get("date", ""),
            "prompt": row["prompt"],
            "model_input": row.get("model_input", ""),
            "prompt_tokens": row.get("prompt_tokens", 0),
            "prev_snapshot": normalize_interests(row["prev_snapshot"]),
            "delta": normalize_interests(row["delta"]),
            "future": row.get("future", []),
            "samples": samples,
        })

    summary = summarize(scored_rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_html(args.output_dir / "report.html", {"settings": settings, "summary": summary, "prompts": scored_rows})

    print(
        f"{summary['prompts']} cases: JSON-valid {summary['json_valid']:.3f}, rule pass {summary['rule_pass']:.3f}, "
        f"merge {summary['total_merges']}/{summary['total_merges'] + summary['total_adds']} "
        f"({summary['merge_ratio']:.1%}), overlap-on-add {summary['cases_with_missed_merge_hint']} cases"
    )
    if summary["violations"]:
        print("violations:", summary["violations"])
    print(f"-> {args.output_dir / 'summary.json'}, {args.output_dir / 'report.html'}")


# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output_dir", type=Path, required=True)
    common.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("prepare", parents=[common], help=f"Sample rows from {HF_SUBDIR}")
    p.add_argument("--split", choices=SPLITS, default="test_1w", help="Dataset split (default: test_1w)")
    p.add_argument("--data_dir", type=Path,
                   help="Optional local folder with <split>-*.parquet or <split>.jsonl (skips HF download)")
    p.add_argument("--num_prompts", type=int, default=100, help="Cases to sample (0 = all rows in split)")
    p.add_argument("--language", default="", help="Optional comma-separated language filter, e.g. 'zh,en'")

    r = sub.add_parser("rollout", parents=[common], help="Run vLLM inference on prompts.jsonl, then build report.html")
    r.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    r.add_argument("--split", default="test_1w")
    r.add_argument("--n", type=int, default=1, help="Samples per prompt (default: 1)")
    r.add_argument("--temperature", type=float, default=0.6)
    r.add_argument("--top_p", type=float, default=0.8)
    r.add_argument("--max_tokens", type=int, default=0, help="Cap on generated tokens (0 = inference budget)")
    r.add_argument("--engine_preset", choices=["original", "best"], default="best")
    r.add_argument("--num_gpus", type=int, default=0, help="0 = every visible GPU")
    r.add_argument("--gpu_memory_utilization", type=float)
    r.add_argument("--max_num_seqs", type=int)
    r.add_argument("--no_language_check", action="store_true", help="Skip fastText language check in report")

    s = sub.add_parser("report", parents=[common], help="Rebuild summary.json and report.html from rollouts.jsonl")
    s.add_argument("--no_language_check", action="store_true", help="Skip fastText language check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"prepare": prepare, "rollout": rollout, "report": report}[args.command](args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
