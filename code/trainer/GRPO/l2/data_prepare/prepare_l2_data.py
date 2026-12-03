"""Layer-2 GRPO 1-week data from RL_User_Profile_Layer2 (train_1w / test_1w): one Layer-2 merge prompt per user,
saved locally as JSONL.

Every source row in train_1w / test_1w is one user with three consecutive 1-week spans on the 7-day calendar anchored
at 2026-05-03: history_behaviors (the single week W-1 immediately before current_behaviors), current_behaviors (the
current week W0) and future_behaviors (the following week W+1; kept for reward/evaluation, not used here).

Only Layer 1 is inferred with $CHECKPOINT (on history_behaviors and current_behaviors, using code/inference's exact
cleaning, prompt trimming and sampling seeds). Because history is a single week, the history Layer-1 record is turned
into prev_snapshot deterministically via layer2.plan("init") + layer2.postmerge (no historical Layer-2 LLM call). The
current week's Layer-1 record is the delta, and its Layer-2 merge prompt (prev_snapshot + delta, trimmed to fit) is
saved for GRPO without generating the Layer-2 answer here. Users whose history or current week yields no valid merge
prompt are skipped and counted in generation_info.json.

Work is split in chunks of --chunk_size users of one source file, one vLLM engine per visible GPU. A finished chunk is
written atomically under <output_dir>/chunks/<split>/, so rerunning the same command resumes; --num_shards /
--shard_index split the chunks across nodes sharing <output_dir>. Once every chunk exists, the rows are streamed into
<output_dir>/<split>.jsonl (test_1w.jsonl, train_1w.jsonl) with generation_info.json; --merge_only only does that step.

Output JSONL fields (8): user_id, language, date (YYYYMMDD end of W0), prompt (the Layer-2 user message),
prompt_tokens, prev_snapshot (list of {interest_name, actual_activity, topics} matching prompt Input.snapshot), delta
(list of {interest_name, actual_activity, topics} matching prompt Input.delta) and future_behaviors (W+1 behaviors as
in the source, for reward/evaluation).

    python prepare_l2_data.py --checkpoint /path/to/qwen35_ckpt
    python prepare_l2_data.py --checkpoint /path/to/qwen35_ckpt --splits test_1w     # test_1w only
    python prepare_l2_data.py --checkpoint /path/to/qwen35_ckpt --merge_only
"""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

UU_LLM = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(UU_LLM / "code" / "inference"))
sys.path.insert(0, str(UU_LLM / "code" / "trainer" / "GRPO" / "l1"))

import layer1  # noqa: E402
import layer2  # noqa: E402
from rl_data import hf_token  # noqa: E402
from run_inference import DEFAULT_VLLM_PORT_BASE, ENGINE_PRESETS, PORTS_PER_ENGINE, engine_kwargs  # noqa: E402
from utils import (MAX_MODEL_LEN, build_grid, build_prompt_ids, build_windows, dumps, generate, load_users,  # noqa: E402
                   new_item, visible_gpus)

HF_REPO = "yufan/user_profile_dataset"
SOURCE_FOLDER = "User_Profile_Layer2_For_RL_V1"  # the folder of the RL_User_Profile_Layer2 config
DEFAULT_DATA_DIR = UU_LLM / "data" / "RL_User_Profile_Layer2_Source" / SOURCE_FOLDER
DEFAULT_OUTPUT_DIR = UU_LLM / "data" / "RL_User_Profile_Layer2_Prompts"
SPLITS = ("test_1w", "train_1w")
CALENDAR_ANCHOR = date(2026, 5, 3)
WINDOW_DAYS = 7
HISTORY_WEEKS = 1
BEHAVIOR_COLUMNS = ["history_behaviors", "current_behaviors", "future_behaviors"]
SOURCE_COLUMNS = ["user_id", *BEHAVIOR_COLUMNS, "language"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", help="Qwen3.5 checkpoint that runs Layer 1 (not needed with --merge_only)")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR,
                        help=f"<split>-*.parquet of {SOURCE_FOLDER}; downloaded from {HF_REPO} when missing")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--chunk_size", type=int, default=1000, help="Users per chunk (the unit of resuming)")
    parser.add_argument("--num_shards", type=int, default=1, help="Nodes sharing the chunks (and --output_dir)")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--merge_only", action="store_true", help="Only merge finished chunks into local JSONL files")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--max_retries", type=int, default=2, help="Regenerations of an invalid answer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine_preset", choices=list(ENGINE_PRESETS), default="best",
                        help="vLLM setting of code/inference/run_inference.py (best: the production server's)")
    args = parser.parse_args()
    if not args.merge_only and not args.checkpoint:
        parser.error("--checkpoint is required unless --merge_only")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard_index must be in [0, --num_shards)")
    for key, value in ENGINE_PRESETS[args.engine_preset].items():
        setattr(args, key, value)
    return args


# ---------------------------------------------------------------------------
# Source data and chunks
# ---------------------------------------------------------------------------

def source_files(data_dir: Path, split: str) -> list[Path]:
    """The split's parquet files in data_dir, downloading only this split from HF when missing."""
    paths = sorted(data_dir.glob(f"{split}-*.parquet"))
    if not paths:
        from huggingface_hub import snapshot_download

        print(f"Downloading {HF_REPO}/{SOURCE_FOLDER}/{split}-*.parquet to {data_dir}", flush=True)
        snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=[f"{SOURCE_FOLDER}/{split}-*.parquet"],
                          local_dir=data_dir.parent, token=hf_token())
        paths = sorted(data_dir.glob(f"{split}-*.parquet"))
    if not paths:
        raise SystemExit(f"No {split}-*.parquet under {data_dir}")
    return paths


def list_chunks(args: argparse.Namespace) -> list[dict]:
    """Every chunk of the selected splits (test_1w first): {split, source, start, stop, path}."""
    import pyarrow.parquet as pq

    chunks = []
    for split in args.splits:
        for source in source_files(args.data_dir, split):
            rows = pq.ParquetFile(source).metadata.num_rows
            for start in range(0, rows, args.chunk_size):
                chunks.append({"split": split, "source": str(source), "start": start,
                               "stop": min(start + args.chunk_size, rows),
                               "path": str(args.output_dir / "chunks" / split / f"{source.stem}-{start:06d}.jsonl")})
    return chunks


def week_start(day: date) -> date:
    return CALENDAR_ANCHOR + timedelta(days=(day - CALENDAR_ANCHOR).days // WINDOW_DAYS * WINDOW_DAYS)


def user_weeks(row: dict) -> tuple[list[str], list[tuple[str, str, list[dict]]]]:
    """([history_week_end, current_week_end] in YYYYMMDD, the non-empty weekly windows) of one user, each cleaned and
    deduplicated as inference does (load_users + build_windows)."""
    start = week_start(min(date.fromisoformat(str(b["date"])[:10]) for b in row["current_behaviors"]))
    history = build_grid(start - timedelta(days=HISTORY_WEEKS * WINDOW_DAYS), start - timedelta(days=1),
                         WINDOW_DAYS)
    current = build_grid(start, start + timedelta(days=WINDOW_DAYS - 1), WINDOW_DAYS)
    windows = []
    for grid, behaviors in ((history, row["history_behaviors"]), (current, row["current_behaviors"])):
        users = load_users([{"user_id": row["user_id"], "past_behaviors": behaviors}])
        windows += build_windows(users, grid, WINDOW_DAYS)
    return [end.strftime("%Y%m%d") for _, end in history + current], windows


# ---------------------------------------------------------------------------
# One chunk: Layer 1 on history (W-1) + current (W0), deterministic init snapshot, current Layer-2 prompt
# ---------------------------------------------------------------------------

def process_chunk(llm, encode, rows: list[dict], sampling: dict) -> tuple[list[dict], dict]:
    users = {row["user_id"]: row for row in rows}
    week_dates, l1_items = {}, []
    for row in rows:
        dates, windows = user_weeks(row)
        week_dates[row["user_id"]] = dates
        for user_id, date_str, signals in windows:
            kept, prompt_ids = layer1.fit_prompt(signals, encode)
            l1_items.append({**new_item(f"{user_id}|{date_str}", prompt_ids), "user_id": user_id, "date": date_str,
                             "signals": kept})
    generate(llm, l1_items, layer1.is_valid, "l1", **sampling)

    deltas = {(item["user_id"], item["date"]): layer1.to_record(item["user_id"], item["date"],
                                                                item["output"], item["signals"])
              for item in l1_items}

    out, skipped = [], Counter()
    for user_id, (hist_date, cur_date) in week_dates.items():
        if (user_id, hist_date) not in deltas:
            skipped["no_history_signals"] += 1
            continue
        if (user_id, cur_date) not in deltas:
            skipped["no_current_signals"] += 1
            continue
        hist_delta = deltas[(user_id, hist_date)]
        cur_delta = deltas[(user_id, cur_date)]

        # Deterministic init snapshot from the single history week (no historical Layer-2 LLM call).
        hist_mode, _ = layer2.plan(hist_delta, None)
        if hist_mode != "init":
            skipped[f"history_week_{hist_mode}"] += 1
            continue
        init_decisions = layer2.to_decisions(hist_mode, hist_delta["interests"], None)
        prev_snapshot = layer2.postmerge(user_id, hist_date, init_decisions, hist_delta, None)

        mode, snapshot = layer2.plan(cur_delta, prev_snapshot)
        if mode != "merge" or not snapshot:
            skipped[f"current_week_{mode if mode != 'merge' else 'no_shown_snapshot'}"] += 1
            continue
        prompt_ids, dropped = layer2.fit_prompt(snapshot, cur_delta["interests"], encode)
        shown_snapshot = snapshot[:len(snapshot) - dropped]
        if not shown_snapshot:
            skipped["current_week_no_shown_snapshot"] += 1
            continue
        row = users[user_id]
        out.append({
            "user_id": user_id,
            "language": row["language"],
            "date": cur_date,
            "prompt": layer2.build_message(shown_snapshot, cur_delta["interests"]),
            "prompt_tokens": len(prompt_ids),
            "prev_snapshot": [layer2.project(interest) for interest in shown_snapshot],
            "delta": [layer2.project(interest) for interest in cur_delta["interests"]],
            "future_behaviors": row["future_behaviors"],
        })
    stats = {"users": len(rows), "kept": len(out), "skipped": dict(skipped),
             "l1_calls": len(l1_items), "l1_valid": sum(item["output"] is not None for item in l1_items)}
    return out, stats


# ---------------------------------------------------------------------------
# Engines: one vLLM engine per visible GPU, each running its share of the pending chunks
# ---------------------------------------------------------------------------

def run_engine(rank: int, gpu: str, args: argparse.Namespace, chunks: list[dict]) -> None:
    try:
        import pyarrow.parquet as pq
        from transformers import AutoProcessor
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        from vllm import LLM

        if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):  # transformers 5 + vLLM 0.24
            PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
        tokenizer = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True).tokenizer
        llm = LLM(model=args.checkpoint, hf_overrides={"architectures": ["Qwen3_5ForConditionalGeneration"]},
                  dtype="bfloat16", max_model_len=MAX_MODEL_LEN, seed=args.seed + rank, trust_remote_code=True,
                  disable_log_stats=True, **engine_kwargs(args))
        sampling = dict(temperature=args.temperature, top_p=args.top_p, max_retries=args.max_retries, seed=args.seed)

        def encode(content: str) -> list[int]:
            return build_prompt_ids(tokenizer, [{"role": "user", "content": content}])

        for number, chunk in enumerate(chunks, 1):
            started = time.time()
            rows = pq.read_table(chunk["source"], columns=SOURCE_COLUMNS).slice(
                chunk["start"], chunk["stop"] - chunk["start"]).to_pylist()
            out, stats = process_chunk(llm, encode, rows, sampling)
            path = Path(chunk["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            Path(f"{path}.stats.json").write_text(json.dumps(stats) + "\n", encoding="utf-8")
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text("".join(dumps(row) + "\n" for row in out), encoding="utf-8")
            os.replace(temporary, path)  # the chunk counts as done once this file exists
            print(f"[engine {rank} GPU {gpu}] chunk {number}/{len(chunks)} {path.name}: {stats['kept']}/"
                  f"{stats['users']} users kept, skipped {stats['skipped']}, {time.time() - started:.0f} s",
                  flush=True)
    except BaseException:
        print(f"\n===== engine {rank} (GPU {gpu}) failed =====\n{traceback.format_exc()}"
              f"===== end of engine {rank} error =====\n", flush=True)
        raise


def run_engines(args: argparse.Namespace, pending: list[dict]) -> None:
    gpus = visible_gpus()
    context = mp.get_context("spawn")
    original_port = os.environ.get("VLLM_PORT")
    port_base = int(original_port) if original_port and original_port.isdigit() else DEFAULT_VLLM_PORT_BASE
    processes = []
    for rank, gpu in enumerate(gpus):
        mine = pending[rank::len(gpus)]
        if not mine:
            continue
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # a spawned process inherits the environment at start()
        os.environ["VLLM_PORT"] = str(port_base + rank * PORTS_PER_ENGINE)
        process = context.Process(target=run_engine, args=(rank, gpu, args, mine))
        process.start()
        processes.append((rank, gpu, process))
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    if original_port is None:
        os.environ.pop("VLLM_PORT", None)
    else:
        os.environ["VLLM_PORT"] = original_port
    for _, _, process in processes:
        process.join()
    failed = [f"engine {rank} (GPU {gpu}) exit code {process.exitcode}"
              for rank, gpu, process in processes if process.exitcode != 0]
    if failed:
        raise SystemExit(f"{', '.join(failed)}; finished chunks are kept, rerun the same command to resume")


# ---------------------------------------------------------------------------
# Merge: chunks -> local <output_dir>/<split>.jsonl + generation_info.json
# ---------------------------------------------------------------------------

def quantiles(values: list[int]) -> dict | None:
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=10)
    return {"p10": cuts[0], "p50": cuts[4], "p90": cuts[8], "mean": round(statistics.fmean(values), 2),
            "max": max(values)}


def merge(args: argparse.Namespace, chunks: list[dict]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info = {"source": f"{HF_REPO}/{SOURCE_FOLDER} (RL_User_Profile_Layer2)", "checkpoint": args.checkpoint,
            "calendar_anchor": str(CALENDAR_ANCHOR), "window_days": WINDOW_DAYS, "history_weeks": HISTORY_WEEKS,
            "inference_layers": ["layer1 (history_behaviors W-1 + current_behaviors W0)"],
            "prev_snapshot": "simplified snapshot matching prompt Input.snapshot: list of {interest_name, actual_activity, topics} (from deterministic layer2 init + postmerge of history_behaviors W-1)",
            "delta": "simplified delta matching prompt Input.delta: list of {interest_name, actual_activity, topics} (from current_behaviors W0 Layer-1 interests)",
            "sampling": {"temperature": args.temperature, "top_p": args.top_p, "max_retries": args.max_retries,
                         "seed": args.seed},
            "engine_preset": args.engine_preset, "splits": {}}
    for split in args.splits:
        mine = [chunk for chunk in chunks if chunk["split"] == split]
        totals, skipped = Counter(), Counter()
        sizes = {key: [] for key in ("prompt_tokens", "snapshot_interests", "delta_interests")}
        out_path = args.output_dir / f"{split}.jsonl"
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as sink:
            for chunk in mine:
                stats = json.loads(Path(f"{chunk['path']}.stats.json").read_text(encoding="utf-8"))
                skipped.update(stats.pop("skipped"))
                totals.update(stats)
                with open(chunk["path"], encoding="utf-8") as lines:
                    for line in lines:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        sizes["prompt_tokens"].append(row["prompt_tokens"])
                        sizes["snapshot_interests"].append(len(row["prev_snapshot"]))
                        sizes["delta_interests"].append(len(row["delta"]))
                        sink.write(line)
        os.replace(tmp_path, out_path)
        info["splits"][split] = {**totals, "output_file": str(out_path), "skipped": dict(skipped),
                                 **{key: quantiles(values) for key, values in sizes.items()}}
        print(f"{split}: {totals['kept']} rows of {totals['users']} users -> {out_path}; "
              f"skipped {dict(skipped)}", flush=True)
    (args.output_dir / "generation_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir}", flush=True)


def main() -> None:
    args = parse_args()
    chunks = list_chunks(args)
    if not args.merge_only:
        pending = [chunk for index, chunk in enumerate(chunks)
                   if index % args.num_shards == args.shard_index and not Path(chunk["path"]).exists()]
        print(f"{len(chunks)} chunks in {args.splits}; {len(pending)} pending in shard "
              f"{args.shard_index}/{args.num_shards}", flush=True)
        if pending:
            run_engines(args, pending)
    left = sum(not Path(chunk["path"]).exists() for chunk in chunks)
    if left:
        print(f"{left} chunk(s) not finished yet (other shards?); rerun with --merge_only once all are done",
              flush=True)
        return
    merge(args, chunks)


if __name__ == "__main__":
    main()
