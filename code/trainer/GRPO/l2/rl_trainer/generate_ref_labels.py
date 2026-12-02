#!/usr/bin/env python3
"""One-time offline HF dataset labeling: annotate RL_User_Profile_Layer2_inferred with SFT per-delta reference decisions.

Reads every Parquet shard of RL_User_Profile_Layer2_inferred (`test_1w-*.parquet`, `train_1w-*.parquet`) from
--input_dir or Hugging Face, runs multi-GPU vLLM inference with the fixed SFT --checkpoint (one engine per visible GPU,
--n samples per prompt, default 5), aggregates per-delta majority-vote (action, snapshot_interest_name) over 3-rule
gate-passing outputs, appends a uniform `ref_decisions` Parquet column to each shard, and optionally uploads the
updated shards + `ref_labels_info.json` back to Hugging Face (`--upload`).

Resumable per shard: each finished shard is written atomically to `<output_dir>/<shard_name>`, so rerunning skips
completed shards. Supports multi-node sharding via --num_shards / --shard_index (and --upload_only after all nodes
finish).

New Parquet column schema:
    ref_decisions: list<struct<
        delta_interest_name: string,
        action: string,                  # "merge" or "add"
        snapshot_interest_name: string,  # target snapshot name for "merge", "" for "add"
    >>
"""

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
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
from l2.rl_trainer.rl_data import DEFAULT_CHECKPOINT, HF_REPO, HF_SUBDIR, SPLITS, hf_token  # noqa: E402
import user_profile_rules  # noqa: E402
from utils import MAX_MODEL_LEN, build_prompt_ids, new_item  # noqa: E402

DEFAULT_SPLITS = ("test_1w", "train_1w")
INFO_FILENAME = "ref_labels_info.json"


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


def append_ref_decisions_column(table, ref_decisions_per_row: list[list[dict]]):
    """Append or replace the uniform `ref_decisions` list-of-struct column on a PyArrow table."""
    import pyarrow as pa

    ref_type = pa.list_(
        pa.struct([
            ("delta_interest_name", pa.string()),
            ("action", pa.string()),
            ("snapshot_interest_name", pa.string()),
        ])
    )
    col = pa.array(ref_decisions_per_row, type=ref_type)
    if "ref_decisions" in table.column_names:
        return table.set_column(table.column_names.index("ref_decisions"), "ref_decisions", col)
    return table.append_column("ref_decisions", col)


def summarize_shard(ref_decisions_per_row: list[list[dict]], row_stats: list[dict]) -> dict:
    """Compute per-shard summary statistics (merged into split summaries in ref_labels_info.json)."""
    total_samples = sum(s["n_samples"] for s in row_stats)
    total_gate_samples = sum(s["n_gate_pass"] for s in row_stats)
    total_ref_merge = sum(s["n_ref_merge"] for s in row_stats)
    total_ref_add = sum(s["n_ref_add"] for s in row_stats)
    sources = Counter(s["source"] for s in row_stats)
    agreement_sum = sum(s["avg_vote_agreement"] for s in row_stats if s["source"] != "none")
    agreement_count = sum(1 for s in row_stats if s["source"] != "none")
    return {
        "rows": len(ref_decisions_per_row),
        "labeled_rows": sum(1 for refs in ref_decisions_per_row if refs),
        "gate_pass_rows": sources.get("gate_pass", 0),
        "fallback_rows": sources.get("json_valid_fallback", 0),
        "unlabeled_rows": sources.get("none", 0),
        "total_samples": total_samples,
        "total_gate_samples": total_gate_samples,
        "total_ref_merges": total_ref_merge,
        "total_ref_adds": total_ref_add,
        "agreement_sum": agreement_sum,
        "agreement_count": agreement_count,
    }


def merge_shard_summaries(shard_stats: list[dict]) -> dict:
    """Combine per-shard summary counters into one split-level summary."""
    rows = sum(s["rows"] for s in shard_stats)
    labeled_rows = sum(s["labeled_rows"] for s in shard_stats)
    gate_pass_rows = sum(s["gate_pass_rows"] for s in shard_stats)
    fallback_rows = sum(s["fallback_rows"] for s in shard_stats)
    unlabeled_rows = sum(s["unlabeled_rows"] for s in shard_stats)
    total_samples = sum(s["total_samples"] for s in shard_stats)
    total_gate_samples = sum(s["total_gate_samples"] for s in shard_stats)
    total_ref_merges = sum(s["total_ref_merges"] for s in shard_stats)
    total_ref_adds = sum(s["total_ref_adds"] for s in shard_stats)
    total_ref_decisions = total_ref_merges + total_ref_adds
    agreement_sum = sum(s["agreement_sum"] for s in shard_stats)
    agreement_count = sum(s["agreement_count"] for s in shard_stats)
    return {
        "shards": len(shard_stats),
        "rows": rows,
        "labeled_rows": labeled_rows,
        "gate_pass_rows": gate_pass_rows,
        "fallback_rows": fallback_rows,
        "unlabeled_rows": unlabeled_rows,
        "sample_gate_pass_rate": round(total_gate_samples / total_samples, 4) if total_samples else 0.0,
        "ref_merge_ratio": round(total_ref_merges / total_ref_decisions, 4) if total_ref_decisions else 0.0,
        "total_ref_merges": total_ref_merges,
        "total_ref_adds": total_ref_adds,
        "avg_vote_agreement": round(agreement_sum / agreement_count, 4) if agreement_count else 0.0,
    }


def resolve_source_shards(input_dir: Path | None, cache_dir: Path, splits: list[str]) -> dict[str, list[Path]]:
    """Return local Parquet shard paths per split, downloading from HF into cache_dir when input_dir is omitted."""
    if input_dir is not None:
        shards = {split: sorted(input_dir.glob(f"{split}-*.parquet")) for split in splits}
        missing = [split for split, paths in shards.items() if not paths]
        if missing:
            raise SystemExit(f"Missing {missing} parquet shards under {input_dir}")
        return shards

    local_subdir = cache_dir / HF_SUBDIR
    shards = {split: sorted(local_subdir.glob(f"{split}-*.parquet")) for split in splits}
    missing = [split for split, paths in shards.items() if not paths]
    if missing:
        from huggingface_hub import snapshot_download

        patterns = [f"{HF_SUBDIR}/{split}-*.parquet" for split in missing]
        print(f"Downloading {HF_REPO} {patterns} -> {cache_dir}", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            HF_REPO,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(cache_dir),
            token=hf_token(),
        )
        shards = {split: sorted(local_subdir.glob(f"{split}-*.parquet")) for split in splits}
        still_missing = [split for split, paths in shards.items() if not paths]
        if still_missing:
            raise SystemExit(f"Failed to download {still_missing} shards from {HF_REPO}/{HF_SUBDIR}")
    return shards


def _label_engine(
    rank: int,
    gpu: str,
    args: argparse.Namespace,
    shard_jobs: list[tuple[str, Path, Path, Path]],
) -> None:
    """One vLLM engine on one GPU: loads checkpoint once and labels its assigned Parquet shards atomically."""
    try:
        import pyarrow.parquet as pq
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
        for job_idx, (split, src_path, dst_path, stats_path) in enumerate(shard_jobs, 1):
            started = time.time()
            table = pq.read_table(src_path)
            prompts = table["prompt"].to_pylist()
            user_ids = table["user_id"].to_pylist()

            items = []
            for row_idx, (user_id, content) in enumerate(zip(user_ids, prompts)):
                prompt_ids = build_prompt_ids(tokenizer, [{"role": "user", "content": content}])
                item = new_item(f"{src_path.name}|{user_id}|{row_idx}", prompt_ids)
                budget = min(item["budget"], args.max_model_len - len(prompt_ids))
                if args.max_tokens:
                    budget = min(budget, args.max_tokens)
                if budget <= 0:
                    raise ValueError(
                        f"{src_path.name} row {row_idx} ({user_id}): prompt length {len(prompt_ids)} >= "
                        f"max_model_len {args.max_model_len}"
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

            all_refs: list[list[dict]] = []
            row_stats: list[dict] = []
            for item, output in zip(items, outputs):
                payload = l2_reward.input_payload(item["content"])
                samples = [{"text": s.text, "finish_reason": s.finish_reason} for s in output.outputs]
                ref_decisions, stats = aggregate_ref_decisions(payload, samples)
                all_refs.append(ref_decisions)
                row_stats.append(stats)

            labeled_table = append_ref_decisions_column(table, all_refs)
            shard_summary = summarize_shard(all_refs, row_stats)
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            stats_path.write_text(json.dumps(shard_summary, indent=2) + "\n", encoding="utf-8")

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dst_path.with_name(dst_path.name + ".tmp")
            pq.write_table(labeled_table, tmp_path)
            os.replace(tmp_path, dst_path)  # shard counts as done once dst_path exists

            merge_tot = shard_summary["total_ref_merges"] + shard_summary["total_ref_adds"]
            m_ratio = shard_summary["total_ref_merges"] / merge_tot if merge_tot else 0.0
            print(
                f"[engine {rank} GPU {gpu}] ({job_idx}/{len(shard_jobs)}) {src_path.name}: "
                f"{shard_summary['gate_pass_rows']}/{shard_summary['rows']} gate_pass, "
                f"ref_merge_ratio={m_ratio:.3f}, {time.time() - started:.1f}s",
                flush=True,
            )
    except BaseException:
        print(
            f"\n===== vLLM label engine {rank} (GPU {gpu}) failed =====\n{traceback.format_exc()}"
            f"===== end of engine {rank} error =====\n",
            flush=True,
        )
        raise


def write_info_and_maybe_upload(
    args: argparse.Namespace,
    source_shards: dict[str, list[Path]],
    stats_dir: Path,
) -> bool:
    """Write ref_labels_info.json once all shards exist, and upload to HF when --upload / --upload_only is set."""
    all_expected = [(split, p.name) for split, paths in source_shards.items() for p in paths]
    missing = [name for _, name in all_expected if not (args.output_dir / name).is_file()]
    if missing:
        print(
            f"Waiting for {len(missing)}/{len(all_expected)} remaining shard(s) before finalizing "
            f"(e.g. {missing[:3]})",
            flush=True,
        )
        return False

    import pyarrow.parquet as pq

    split_summaries: dict[str, dict] = {}
    for split, paths in source_shards.items():
        shard_stats = []
        for src in paths:
            st_path = stats_dir / f"{src.name}.stats.json"
            if st_path.is_file():
                shard_stats.append(json.loads(st_path.read_text(encoding="utf-8")))
            else:
                # Recompute minimal summary from output parquet if shard stats file was removed.
                tbl = pq.read_table(args.output_dir / src.name, columns=["ref_decisions"])
                refs_col = tbl["ref_decisions"].to_pylist()
                n_m = sum(1 for refs in refs_col for d in (refs or []) if d.get("action") == "merge")
                n_a = sum(1 for refs in refs_col for d in (refs or []) if d.get("action") == "add")
                shard_stats.append({
                    "rows": len(refs_col),
                    "labeled_rows": sum(1 for refs in refs_col if refs),
                    "gate_pass_rows": 0,
                    "fallback_rows": 0,
                    "unlabeled_rows": sum(1 for refs in refs_col if not refs),
                    "total_samples": 0,
                    "total_gate_samples": 0,
                    "total_ref_merges": n_m,
                    "total_ref_adds": n_a,
                    "agreement_sum": 0.0,
                    "agreement_count": 0,
                })
        split_summaries[split] = merge_shard_summaries(shard_stats)

    info = {
        "dataset": f"{HF_REPO}/{HF_SUBDIR}",
        "checkpoint": str(args.checkpoint),
        "sampling": {
            "n": args.n,
            "temperature": args.temperature,
            "top_p": 1.0 if args.temperature == 0 else args.top_p,
            "seed": args.seed,
            "engine_preset": args.engine_preset,
        },
        "splits": split_summaries,
    }
    info_path = args.output_dir / INFO_FILENAME
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {info_path}:\n{json.dumps(info, indent=2)}", flush=True)

    if args.upload or args.upload_only:
        from huggingface_hub import HfApi

        allow_patterns = [f"{split}-*.parquet" for split in source_shards] + [INFO_FILENAME]
        api = HfApi(token=hf_token())
        commit = api.upload_folder(
            folder_path=str(args.output_dir),
            path_in_repo=HF_SUBDIR,
            repo_id=HF_REPO,
            repo_type="dataset",
            allow_patterns=allow_patterns,
            commit_message=(
                f"Add SFT ref_decisions to {HF_SUBDIR} "
                f"(ckpt={Path(args.checkpoint).name}, n={args.n}, splits={','.join(source_shards)})"
            ),
        )
        print(f"Uploaded {allow_patterns} to {HF_REPO}/{HF_SUBDIR}: {commit.commit_url}", flush=True)
    return True


def run(args: argparse.Namespace) -> None:
    if args.temperature == 0:
        if args.n != 1:
            raise SystemExit("Greedy decoding (--temperature 0) requires --n 1 in vLLM")
        args.top_p = 1.0
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit(f"--shard_index {args.shard_index} must be in [0, {args.num_shards})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = args.output_dir / ".shard_stats"
    cache_dir = args.cache_dir or (args.output_dir / ".source_cache")
    source_shards = resolve_source_shards(args.input_dir, cache_dir, list(args.splits))
    if args.max_input_shards > 0:
        source_shards = {split: paths[:args.max_input_shards] for split, paths in source_shards.items()}

    if args.upload_only:
        if not write_info_and_maybe_upload(args, source_shards, stats_dir):
            raise SystemExit("Cannot --upload_only until all requested shards exist in --output_dir")
        return

    import run_inference
    from utils import visible_gpus

    for key, value in run_inference.ENGINE_PRESETS[args.engine_preset].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    all_jobs = [
        (split, src, args.output_dir / src.name, stats_dir / f"{src.name}.stats.json")
        for split, paths in source_shards.items()
        for src in paths
    ]
    node_jobs = all_jobs[args.shard_index::args.num_shards]
    pending = [job for job in node_jobs if not job[2].is_file()]
    print(
        f"HF {HF_SUBDIR} ref-labeling: total={len(all_jobs)} shards, node {args.shard_index}/{args.num_shards} "
        f"assigned={len(node_jobs)}, pending={len(pending)}, already_done={len(node_jobs) - len(pending)}",
        flush=True,
    )

    if pending:
        gpus = visible_gpus()[:args.num_gpus or None][:len(pending)]
        if not gpus:
            raise SystemExit("No visible GPUs found for SFT reference labeling")
        print(
            f"Launching {len(gpus)} vLLM engine(s) on GPU(s) {','.join(gpus)} with {args.checkpoint} "
            f"(n={args.n}, temp={args.temperature}, top_p={args.top_p}, preset={args.engine_preset})",
            flush=True,
        )

        context = mp.get_context("spawn")
        original_devices, original_port = os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("VLLM_PORT")
        port_base = (
            int(original_port)
            if original_port and original_port.isdigit()
            else run_inference.DEFAULT_VLLM_PORT_BASE
        )
        processes = []
        for rank, gpu in enumerate(gpus):
            mine = pending[rank::len(gpus)]
            if not mine:
                continue
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            os.environ["VLLM_PORT"] = str(port_base + rank * run_inference.PORTS_PER_ENGINE)
            process = context.Process(target=_label_engine, args=(rank, gpu, args, mine))
            process.start()
            processes.append((rank, gpu, process))
        for name, value in (("CUDA_VISIBLE_DEVICES", original_devices), ("VLLM_PORT", original_port)):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

        while any(proc.is_alive() for _, _, proc in processes):
            if any(proc.exitcode not in (None, 0) for _, _, proc in processes):
                for _, _, proc in processes:
                    if proc.is_alive():
                        proc.terminate()
                break
            time.sleep(2)
        for _, _, proc in processes:
            proc.join()
        errors = [(rank, gpu, proc.exitcode) for rank, gpu, proc in processes if proc.exitcode != 0]
        if errors:
            raise RuntimeError(
                "vLLM label engine failed: "
                + ", ".join(f"engine {r} (GPU {g}) exit code {c}" for r, g, c in errors)
            )

    write_info_and_maybe_upload(args, source_shards, stats_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output folder for labeled RL_User_Profile_Layer2_inferred parquet shards")
    parser.add_argument("--input_dir", type=Path, default=None,
                        help="Optional local folder with source <split>-*.parquet shards (default: download from HF)")
    parser.add_argument("--cache_dir", type=Path, default=None,
                        help="Cache directory when downloading source shards from HF (default: <output_dir>/.source_cache)")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help="Fixed SFT checkpoint used to generate reference merge/add labels")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(DEFAULT_SPLITS))
    parser.add_argument("--n", type=int, default=5,
                        help="Samples per prompt for per-delta majority vote (use --n 1 --temperature 0 for greedy)")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_model_len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=0, help="GPUs to use on this node (0 = all visible)")
    parser.add_argument("--num_shards", type=int, default=1, help="Nodes sharing --output_dir")
    parser.add_argument("--shard_index", type=int, default=0, help="This node's index in [0, --num_shards)")
    parser.add_argument("--max_input_shards", type=int, default=0,
                        help="Limit parquet shards per split for smoke testing (0 = all)")
    parser.add_argument("--upload", action="store_true",
                        help=f"Upload labeled shards + {INFO_FILENAME} back to {HF_REPO}/{HF_SUBDIR} once complete")
    parser.add_argument("--upload_only", action="store_true",
                        help="Skip inference; only finalize ref_labels_info.json and upload completed shards to HF")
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
