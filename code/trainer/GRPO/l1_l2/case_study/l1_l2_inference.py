#!/usr/bin/env python3
"""Joint Layer-1 + Layer-2 multi-month trajectory case study on Eval_Dataset_User_Past_Behavior.

Runs sequential Layer-1 -> Layer-2 -> postmerge across each user's multi-month history windows with a single
checkpoint, scores every step with code/inference/user_profile_rules.py, and builds a self-contained HTML report to
inspect continuous merging quality and the final user profile.

    prepare   filter Eval_Dataset_User_Past_Behavior by language (default zh,en) and select --top_k users -> users.jsonl
    rollout   vLLM multi-GPU sequential L1 -> L2 -> postmerge per user -> trajectories.jsonl, then report
    report    L1/L2 rule checks + merge trajectory & final profile diagnostics -> summary.json, report.html
"""

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
UU_LLM = HERE.parents[4]
sys.path.insert(0, str(UU_LLM / "code" / "inference"))
sys.path.insert(0, str(UU_LLM / "code" / "trainer" / "GRPO" / "l1"))

import layer1  # noqa: E402
import layer2  # noqa: E402
from rl_data import DEFAULT_CHECKPOINT, HF_REPO, hf_token, row_key  # noqa: E402
import user_profile_rules  # noqa: E402
from utils import (  # noqa: E402
    MAX_ACTION_CHARS,
    MAX_MODEL_LEN,
    MIN_VALID_DATE,
    SOURCE_RANK,
    build_grid,
    build_prompt_ids,
    build_windows,
    dumps,
    generate,
    load_users,
    new_item,
    visible_gpus,
)

HF_SUBSET = "Eval_Dataset_User_Past_Behavior"
DEFAULT_DATA_DIR = UU_LLM / "data" / HF_SUBSET
TEMPLATE_PATH = HERE / "report_template.html"

LANG_ALIASES = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hk": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "zh_cn": "zh",
    "zh_tw": "zh",
    "cmn": "zh",
    "jp": "ja",
    "jpn": "ja",
}

_RE_HIRAGANA = re.compile(r"[\u3040-\u309f]")
_RE_KATAKANA = re.compile(r"[\u30a0-\u30ff\uff66-\uff9f]")
_RE_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_RE_HANGUL = re.compile(r"[\uac00-\ud7af]")
_RE_LATIN = re.compile(r"[A-Za-z]")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def normalize_lang(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    key = value.strip().lower()
    if key.startswith("__label__"):
        key = key[len("__label__"):]
    key = key.replace("_", "-")
    return LANG_ALIASES.get(key, key)


def parse_languages(spec: str) -> list[str]:
    text = (spec or "").strip()
    if not text or text.lower() == "all":
        return []
    langs = []
    for part in text.split(","):
        code = normalize_lang(part)
        if code and code not in langs:
            langs.append(code)
    return langs


def _norm(text: str) -> str:
    return (text or "").strip().lower()


# ---------------------------------------------------------------------------
# Language detection (fast CJK prefilter + optional fastText)
# ---------------------------------------------------------------------------

def sample_representative_actions(behaviors: list[dict], max_samples: int = 30) -> list[str]:
    """Deterministically sample up to max_samples distinct cleaned actions spread across the user's timeline."""
    seen, unique = set(), []
    for behavior in behaviors:
        action = " ".join(str(behavior.get("action") or "").split())
        if action and action not in seen:
            seen.add(action)
            unique.append(action)
    if len(unique) <= max_samples:
        return unique
    step = len(unique) / max_samples
    return [unique[int(i * step)] for i in range(max_samples)]


def script_cjk_language(actions: list[str]) -> str | None:
    """Fast Unicode-script classifier for zh / ja; returns None when the user does not have enough CJK text."""
    han = kana = hangul = latin = 0
    kana_actions = cjk_actions = 0
    for text in actions:
        n_han = len(_RE_HAN.findall(text))
        n_kana = len(_RE_HIRAGANA.findall(text)) + len(_RE_KATAKANA.findall(text))
        n_hangul = len(_RE_HANGUL.findall(text))
        n_latin = len(_RE_LATIN.findall(text))
        han += n_han
        kana += n_kana
        hangul += n_hangul
        latin += n_latin
        if n_kana > 0:
            kana_actions += 1
        if n_han + n_kana > 0:
            cjk_actions += 1

    cjk = han + kana
    if cjk < 4 or cjk_actions == 0:
        return None
    if hangul > cjk:
        return "ko"
    # Japanese almost always includes hiragana/katakana across multiple actions or meaningful kana share.
    if (kana >= 2 and kana / cjk >= 0.08) or (kana_actions >= 2 and kana_actions / cjk_actions >= 0.25):
        return "ja"
    # Chinese needs meaningful Han volume (avoiding English users with 1-2 stray CJK tokens).
    if han >= 6 and (cjk / max(cjk + latin * 0.35, 1.0) >= 0.25 or cjk_actions / max(len(actions), 1) >= 0.3):
        return "zh"
    return None


def try_load_fasttext():
    """Load fastText lid.176.bin if installed and present locally; return None otherwise."""
    model_path = Path(os.environ.get("LID_MODEL_PATH", UU_LLM / "models" / "lid.176.bin"))
    if not model_path.is_file():
        return None
    try:
        import fasttext
    except ImportError:
        return None
    return fasttext.load_model(str(model_path))


def script_latin_en_fallback(actions: list[str]) -> str | None:
    """Fallback used only when fastText is unavailable: classify predominantly ASCII Latin actions as 'en'."""
    latin = non_ascii_alpha = 0
    for text in actions:
        for ch in text:
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                latin += 1
            elif ch.isalpha():
                non_ascii_alpha += 1
    if latin >= 12 and non_ascii_alpha / max(latin + non_ascii_alpha, 1) < 0.05:
        return "en"
    return None


def detect_user_language(actions: list[str], fasttext_model=None, cjk_only: bool = False) -> str:
    """Detect the dominant language code for a user's actions.

    When cjk_only is True (e.g. zh,ja filter), non-CJK users are rejected immediately via Unicode script stats
    before running fastText, making full-dataset parquet scans orders of magnitude faster.
    """
    if not actions:
        return "unknown"
    script_lang = script_cjk_language(actions)
    if cjk_only and script_lang not in ("zh", "ja"):
        return "other"

    if fasttext_model is None:
        return script_lang or script_latin_en_fallback(actions) or "unknown"

    labels, probs = fasttext_model.predict(actions, k=1)
    votes: Counter[str] = Counter()
    scores: defaultdict[str, float] = defaultdict(float)
    for action_labels, action_probs in zip(labels, probs):
        if not action_labels:
            continue
        lang = normalize_lang(action_labels[0])
        if not lang:
            continue
        votes[lang] += 1
        if len(action_probs) > 0:
            scores[lang] += float(action_probs[0])

    if not votes:
        return script_lang or "unknown"
    top_lang = max(votes, key=lambda lang: (votes[lang], scores[lang]))

    # fastText often mislabels short kanji-heavy Japanese queries as zh; trust clear kana evidence for ja.
    if script_lang == "ja" and top_lang in ("zh", "ja"):
        return "ja"
    if script_lang == "zh" and top_lang == "zh":
        return "zh"
    return top_lang


# ---------------------------------------------------------------------------
# Dataset loading & prepare
# ---------------------------------------------------------------------------

def resolve_source_files(data_dir: Path | None) -> list[Path]:
    """Find local parquet/jsonl files for Eval_Dataset_User_Past_Behavior, downloading from HF if absent."""
    if data_dir is not None:
        paths = sorted(data_dir.glob("*.parquet")) or sorted(data_dir.glob("*.jsonl"))
        if not paths:
            sub = data_dir / HF_SUBSET
            paths = sorted(sub.glob("*.parquet")) or sorted(sub.glob("*.jsonl"))
        if not paths:
            raise SystemExit(f"No *.parquet or *.jsonl found under {data_dir}")
        return paths

    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(DEFAULT_DATA_DIR.glob("*.parquet"))
    if not paths:
        from huggingface_hub import snapshot_download

        print(f"Downloading {HF_REPO}/{HF_SUBSET}/*.parquet -> {DEFAULT_DATA_DIR.parent} ...", flush=True)
        snapshot_download(
            HF_REPO,
            repo_type="dataset",
            allow_patterns=[f"{HF_SUBSET}/*.parquet"],
            local_dir=str(DEFAULT_DATA_DIR.parent),
            token=hf_token(),
        )
        paths = sorted(DEFAULT_DATA_DIR.glob("*.parquet"))
    if not paths:
        raise SystemExit(f"No {HF_SUBSET}/*.parquet found under {DEFAULT_DATA_DIR}")
    return paths


def iter_raw_users(paths: list[Path]):
    """Yield (user_id, raw_behaviors, explicit_language) deduplicated by user_id."""
    seen: set[str] = set()
    if paths[0].suffix == ".jsonl":
        for path in paths:
            for row in read_jsonl(path):
                uid = row.get("userid") or row.get("user_id")
                if not uid or uid in seen:
                    continue
                seen.add(uid)
                raw = row.get("past_behavior") if "past_behavior" in row else row.get("past_behaviors")
                yield str(uid), raw or [], normalize_lang(row.get("language"))
        return

    import pyarrow.parquet as pq
    from tqdm import tqdm

    total_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
    with tqdm(total=total_rows, desc=f"Scanning {HF_SUBSET}", unit="user", dynamic_ncols=True) as bar:
        for path in paths:
            pf = pq.ParquetFile(path)
            names = set(pf.schema_arrow.names)
            uid_col = "userid" if "userid" in names else "user_id"
            beh_col = "past_behavior" if "past_behavior" in names else "past_behaviors"
            cols = [uid_col, beh_col] + (["language"] if "language" in names else [])
            for batch in pf.iter_batches(batch_size=512, columns=cols):
                uids = batch.column(uid_col).to_pylist()
                behs = batch.column(beh_col).to_pylist()
                langs = batch.column("language").to_pylist() if "language" in names else [None] * len(uids)
                for uid, raw, lang in zip(uids, behs, langs):
                    bar.update(1)
                    if uid is None:
                        continue
                    uid_s = str(uid)
                    if uid_s in seen:
                        continue
                    seen.add(uid_s)
                    yield uid_s, raw or [], normalize_lang(lang)


def clean_user_record(user_id: str, raw_behaviors: list[dict], window_days: int,
                      canonical_sources: dict[str, str]) -> dict | None:
    """Clean one user's behaviors identically to code/inference/utils.py and compute their active weekly windows."""
    normalized = []
    for behavior in raw_behaviors:
        if not isinstance(behavior, dict):
            continue
        src = str(behavior.get("source") or "")
        normalized.append({
            "source": canonical_sources.get(src.lower(), src),
            "action": behavior.get("action") or "",
            "date": str(behavior.get("date") or ""),
            "detailed_source": behavior.get("detailed_source") or "",
        })
    loaded = load_users([{"user_id": user_id, "past_behaviors": normalized}])
    behaviors = loaded.get(user_id)
    if not behaviors:
        return None

    dates = [b["date"] for b in behaviors]
    grid = build_grid(date.fromisoformat(min(dates)), date.fromisoformat(max(dates)), window_days)
    windows = build_windows({user_id: behaviors}, grid, window_days)
    if not windows:
        return None
    span_days = (date.fromisoformat(max(dates)) - date.fromisoformat(min(dates))).days + 1
    return {
        "user_id": user_id,
        "past_behaviors": behaviors,
        "date_min": min(dates),
        "date_max": max(dates),
        "span_days": span_days,
        "n_raw_behaviors": len(raw_behaviors),
        "n_clean_behaviors": len(behaviors),
        "n_active_windows": len(windows),
    }


def select_top_k(candidates: list[dict], top_k: int, target_languages: list[str],
                 order: str = "seeded", seed: int = 0, balance_languages: bool = True) -> list[dict]:
    """Deterministically order candidate users and select up to top_k (balanced across languages by default)."""
    if order == "longest":
        ordered = sorted(candidates, key=lambda u: (-u["n_active_windows"], -u["span_days"], u["user_id"]))
    elif order == "userid":
        ordered = sorted(candidates, key=lambda u: u["user_id"])
    else:
        ordered = sorted(candidates, key=lambda u: row_key(seed, u["user_id"].encode()))

    if not top_k or top_k <= 0 or len(ordered) <= top_k:
        return ordered

    if balance_languages and len(target_languages) > 1:
        buckets: dict[str, list[dict]] = {lang: [] for lang in target_languages}
        for user in ordered:
            lang = user.get("language", "")
            if lang in buckets:
                buckets[lang].append(user)
        selected, cursor = [], {lang: 0 for lang in target_languages}
        while len(selected) < top_k:
            progressed = False
            for lang in target_languages:
                idx = cursor[lang]
                if idx < len(buckets[lang]):
                    selected.append(buckets[lang][idx])
                    cursor[lang] = idx + 1
                    progressed = True
                    if len(selected) == top_k:
                        break
            if not progressed:
                break
        return selected

    return ordered[:top_k]


def prepare(args: argparse.Namespace) -> None:
    """Scan Eval_Dataset_User_Past_Behavior, filter by language & min_windows, and write users.jsonl."""
    target_languages = parse_languages(args.language)
    cjk_only = bool(target_languages) and set(target_languages).issubset({"zh", "ja"})
    fasttext_model = try_load_fasttext()
    if not cjk_only and target_languages and fasttext_model is None:
        print("Warning: fasttext / models/lid.176.bin unavailable; using Unicode script fallback "
              "(install fasttext for accurate non-CJK language detection).", flush=True)

    paths = resolve_source_files(args.data_dir)
    canonical_sources = {source.lower(): source for source in SOURCE_RANK}

    candidates = []
    lang_seen: Counter[str] = Counter()
    skipped_short = 0
    for user_id, raw_behaviors, explicit_lang in iter_raw_users(paths):
        # Fast prefilter on raw actions before cleaning when filtering only zh/ja and no explicit language exists.
        if cjk_only and not explicit_lang:
            raw_actions = sample_representative_actions(raw_behaviors, max_samples=30)
            if script_cjk_language(raw_actions) not in ("zh", "ja"):
                continue

        cleaned = clean_user_record(user_id, raw_behaviors, args.window_days, canonical_sources)
        if cleaned is None:
            continue
        if cleaned["n_active_windows"] < args.min_windows:
            skipped_short += 1
            continue

        lang = explicit_lang or detect_user_language(
            sample_representative_actions(cleaned["past_behaviors"], max_samples=30),
            fasttext_model=fasttext_model,
            cjk_only=cjk_only,
        )
        lang_seen[lang] += 1
        if target_languages and lang not in target_languages:
            continue
        cleaned["language"] = lang
        candidates.append(cleaned)

    selected = select_top_k(
        candidates,
        top_k=args.top_k,
        target_languages=target_languages,
        order=args.order,
        seed=args.seed,
        balance_languages=not args.no_balance_languages,
    )
    if not selected:
        raise SystemExit(
            f"No users matched language={target_languages or 'all'}, min_windows={args.min_windows} "
            f"(languages seen among >=min_windows users: {dict(lang_seen.most_common(10))})"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "users.jsonl"
    with out_path.open("w", encoding="utf-8") as sink:
        for idx, user in enumerate(selected):
            sink.write(dumps({"case_id": idx, **user}) + "\n")

    by_lang = Counter(u["language"] for u in selected)
    avg_win = statistics.mean(u["n_active_windows"] for u in selected)
    avg_span = statistics.mean(u["span_days"] for u in selected)
    print(
        f"Prepared {len(selected)} user(s) (from {len(candidates)} matched, {skipped_short} skipped < {args.min_windows} "
        f"windows) -> {out_path}\n"
        f"  languages: {dict(by_lang)}  avg_active_windows: {avg_win:.1f}  avg_span_days: {avg_span:.1f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Multi-week sequential L1 -> L2 -> postmerge rollout
# ---------------------------------------------------------------------------

def build_user_window_schedule(user: dict, window_days: int, grid_start_date: date | None = None) -> list[dict]:
    """Split one user's cleaned past_behaviors into sequential active weekly windows."""
    behaviors = user["past_behaviors"]
    dates = [b["date"] for b in behaviors]
    start = grid_start_date or date.fromisoformat(min(dates))
    end = date.fromisoformat(max(dates))
    grid = build_grid(start, end, window_days)
    start_by_end = {w_end.strftime("%Y%m%d"): w_start.isoformat() for w_start, w_end in grid}
    end_iso_by_end = {w_end.strftime("%Y%m%d"): w_end.isoformat() for _, w_end in grid}
    windows = build_windows({user["user_id"]: behaviors}, grid, window_days)
    return [
        {
            "step_idx": idx,
            "date_str": date_str,
            "window_start": start_by_end[date_str],
            "window_end": end_iso_by_end[date_str],
            "signals": signals,
        }
        for idx, (_, date_str, signals) in enumerate(windows)
    ]


def compact_snapshot_interest(interest: dict) -> dict:
    """Keep all postmerge fields needed for trajectory inspection and lineage without giant redundant blobs."""
    return {
        "interest_name": interest.get("interest_name", ""),
        "actual_activity": interest.get("actual_activity", ""),
        "confidence_score": float(interest.get("confidence_score") or 0.0),
        "count": int(interest.get("count") or 1),
        "state": interest.get("state", ""),
        "first_detect_date": interest.get("first_detect_date", ""),
        "last_detect_date": interest.get("last_detect_date", ""),
        "source": list(interest.get("source") or []),
        "_run_event": interest.get("_run_event", ""),
        "topics": [
            {
                "topic": t.get("topic", ""),
                "count": int(t.get("count") or 1),
                "confidence_score": float(t.get("confidence_score") or 0.0),
                "source": list(t.get("source") or []),
                "first_detect_date": t.get("first_detect_date", ""),
                "last_detect_date": t.get("last_detect_date", ""),
            }
            for t in (interest.get("topics") or [])
        ],
    }


def rollout_engine(rank: int, gpu: str, args: argparse.Namespace, users: list[dict], shard_path: Path) -> None:
    """One vLLM engine on one GPU: L1 for all active windows, then L2 step-by-step across each user's timeline."""
    try:
        from transformers import AutoProcessor
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        from vllm import LLM

        import run_inference

        if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):  # transformers 5 + vLLM 0.24
            PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
        tokenizer = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True).tokenizer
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
        sampling = dict(
            temperature=args.temperature,
            top_p=args.top_p,
            max_retries=args.max_retries,
            seed=args.seed,
        )

        def encode(content: str) -> list[int]:
            return build_prompt_ids(tokenizer, [{"role": "user", "content": content}])

        schedules = {
            u["user_id"]: build_user_window_schedule(u, args.window_days, args.grid_start_date)
            for u in users
        }

        # Stage 1: Layer 1 across all active windows of all assigned users in one batched call.
        l1_items = []
        for user in users:
            uid = user["user_id"]
            for win in schedules[uid]:
                kept, prompt_ids = layer1.fit_prompt(win["signals"], encode)
                prompt_text = layer1.build_message(kept)
                item = new_item(f"{uid}|{win['date_str']}", prompt_ids)
                if args.max_tokens:
                    item["budget"] = min(item["budget"], args.max_tokens)
                l1_items.append({
                    **item,
                    "user_id": uid,
                    "step_idx": win["step_idx"],
                    "date_str": win["date_str"],
                    "signals": kept,
                    "n_raw_signals": len(win["signals"]),
                    "prompt_text": prompt_text,
                })

        if rank == 0:
            print(f"[Engine 0] Layer 1: {len(l1_items)} active windows across {len(users)} user(s)", flush=True)
        generate(llm, l1_items, layer1.is_valid, "l1", **sampling)

        l1_by_key = {}
        deltas = {}
        for item in l1_items:
            key = (item["user_id"], item["step_idx"])
            record = layer1.to_record(item["user_id"], item["date_str"], item["output"], item["signals"])
            deltas[key] = record
            l1_by_key[key] = item

        # Stage 2: Layer 2 step by step across every user's active windows (sequential per user, batched across users).
        max_steps = max((len(s) for s in schedules.values()), default=0)
        snapshots: dict[str, dict | None] = {u["user_id"]: None for u in users}
        user_steps: dict[str, list[dict]] = {u["user_id"]: [] for u in users}

        for step_idx in range(max_steps):
            plans = {}
            merge_items = []
            for user in users:
                uid = user["user_id"]
                wins = schedules[uid]
                if step_idx >= len(wins):
                    continue
                win = wins[step_idx]
                delta = deltas[(uid, step_idx)]
                prev_snapshot = snapshots[uid]
                mode, shown_snapshot = layer2.plan(delta, prev_snapshot)
                if mode == "merge":
                    prompt_ids, dropped = layer2.fit_prompt(shown_snapshot, delta["interests"], encode)
                    kept_snapshot = shown_snapshot[:len(shown_snapshot) - dropped] if dropped else shown_snapshot
                    prompt_text = layer2.build_message(kept_snapshot, delta["interests"])
                    item = new_item(f"{uid}|{win['date_str']}", prompt_ids)
                    if args.max_tokens:
                        item["budget"] = min(item["budget"], args.max_tokens)
                    item["prompt_text"] = prompt_text
                    merge_items.append(item)
                    plans[uid] = (win, delta, prev_snapshot, mode, kept_snapshot, dropped, item)
                else:
                    plans[uid] = (win, delta, prev_snapshot, mode, shown_snapshot, 0, None)

            if merge_items:
                if rank == 0:
                    print(f"[Engine 0] Layer 2 step {step_idx + 1}/{max_steps}: {len(merge_items)} merge call(s)",
                          flush=True)
                generate(llm, merge_items, layer2.is_valid, "l2", **sampling)

            for uid, (win, delta, prev_snapshot, mode, shown_snapshot, dropped, item) in plans.items():
                decisions = layer2.to_decisions(mode, delta["interests"], item and item["output"])
                after = layer2.postmerge(uid, win["date_str"], decisions, delta, prev_snapshot)
                snapshots[uid] = after

                l1_item = l1_by_key[(uid, step_idx)]
                user_steps[uid].append({
                    "step_idx": step_idx,
                    "date_str": win["date_str"],
                    "window_start": win["window_start"],
                    "window_end": win["window_end"],
                    "n_raw_signals": l1_item["n_raw_signals"],
                    "signals": [[s["date"], s["source"], s["action"]] for s in l1_item["signals"]],
                    "l1": {
                        "prompt": l1_item["prompt_text"],
                        "prompt_tokens": len(l1_item["prompt_ids"]),
                        "attempts": l1_item["attempts"],
                        "json_valid": l1_item["output"] is not None,
                        "text": l1_item["text"],
                        "finish_reason": l1_item.get("finish_reason"),
                        "first_text": l1_item.get("first_text", l1_item["text"]),
                        "first_finish_reason": l1_item.get("first_finish_reason"),
                        "interests": [
                            {
                                "interest_name": i["interest_name"],
                                "actual_activity": i["actual_activity"],
                                "topics": [
                                    {
                                        "topic": t["topic"],
                                        "source": t.get("source", []),
                                        "evidence_actions": [e.get("action", "") for e in t.get("evidence", [])],
                                    }
                                    for t in i.get("topics", [])
                                ],
                            }
                            for i in delta.get("interests", [])
                        ],
                    },
                    "l2": {
                        "mode": mode,
                        "prev_snapshot_count": len((prev_snapshot or {}).get("interests", [])),
                        "prev_snapshot_shown": [layer2.project(i) for i in shown_snapshot],
                        "dropped_snapshot_count": dropped,
                        "prompt": item["prompt_text"] if item else "",
                        "prompt_tokens": len(item["prompt_ids"]) if item else 0,
                        "attempts": item["attempts"] if item else 0,
                        "json_valid": (item["output"] is not None) if item else True,
                        "text": item["text"] if item else "",
                        "finish_reason": item.get("finish_reason") if item else None,
                        "first_text": item.get("first_text", item["text"]) if item else "",
                        "first_finish_reason": item.get("first_finish_reason") if item else None,
                        "raw_decisions": list((item["output"] or {}).get("decisions", [])) if item else [],
                        "applied_decisions": list(decisions or []),
                        "snapshot_after": [compact_snapshot_interest(i) for i in after.get("interests", [])],
                    },
                })

        with shard_path.open("w", encoding="utf-8") as sink:
            for user in users:
                uid = user["user_id"]
                final = snapshots.get(uid) or {"interests": []}
                sink.write(dumps({
                    "case_id": user.get("case_id", 0),
                    "user_id": uid,
                    "language": user.get("language", ""),
                    "date_min": user.get("date_min", ""),
                    "date_max": user.get("date_max", ""),
                    "span_days": user.get("span_days", 0),
                    "n_raw_behaviors": user.get("n_raw_behaviors", 0),
                    "n_clean_behaviors": user.get("n_clean_behaviors", 0),
                    "n_active_windows": len(user_steps[uid]),
                    "steps": user_steps[uid],
                    "final_snapshot": [compact_snapshot_interest(i) for i in final.get("interests", [])],
                }) + "\n")
    except BaseException:
        print(f"\n===== vLLM engine {rank} (GPU {gpu}) failed =====\n{traceback.format_exc()}"
              f"===== end of engine {rank} error =====\n", flush=True)
        raise


def rollout(args: argparse.Namespace) -> None:
    """Spawn one vLLM engine per visible GPU, run multi-week L1->L2 trajectories, then build report."""
    import run_inference

    for key, value in run_inference.ENGINE_PRESETS[args.engine_preset].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    users = read_jsonl(args.output_dir / "users.jsonl")
    if not users:
        raise SystemExit(f"No users found in {args.output_dir / 'users.jsonl'}")

    gpus = visible_gpus()[:args.num_gpus or None][:len(users)]
    print(
        f"Running L1->L2 trajectories for {len(users)} user(s) on {len(gpus)} GPU(s): {','.join(gpus)} "
        f"(preset={args.engine_preset}, window_days={args.window_days})",
        flush=True,
    )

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
            args=(rank, gpu, args, users[rank::len(gpus)], shard_dir / f"{rank}.jsonl"),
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
        key=lambda row: row["case_id"],
    )
    out_path = args.output_dir / "trajectories.jsonl"
    with out_path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(dumps(row) + "\n")
    shutil.rmtree(shard_dir)

    settings = {
        "checkpoint": args.checkpoint,
        "dataset": f"{HF_REPO}/{HF_SUBSET}",
        "window_days": args.window_days,
        "grid_start_date": args.grid_start_date.isoformat() if args.grid_start_date else None,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_retries": args.max_retries,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "engine_preset": args.engine_preset,
        "gpus": len(gpus),
    }
    (args.output_dir / "rollout_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} user trajectories -> {out_path}", flush=True)
    report(args)


# ---------------------------------------------------------------------------
# Scoring, lineage & report generation
# ---------------------------------------------------------------------------

def score_l1_step(l1: dict, n_signals: int, check_language: bool) -> dict:
    """Rule-check one Layer-1 output."""
    text = l1.get("text", "")
    finish_reason = l1.get("finish_reason")
    if check_language and l1.get("prompt"):
        res = user_profile_rules.score_example([{"role": "user", "content": l1["prompt"]}], text)
        json_valid = bool(res["json_valid"])
        violations = list(res["violations"])
        rule_pass = bool(res["rule_pass"])
    else:
        parsed = user_profile_rules.parse_json_object(text)
        json_valid = parsed is not None and user_profile_rules.layer1_keys_valid(parsed)
        violations_set = set()
        if json_valid:
            seen_names = set()
            for interest in parsed.get("interests", []):
                nm = user_profile_rules.normalize_name(interest.get("interest_name"))
                if not nm or not (interest.get("actual_activity") or "").strip():
                    violations_set.add("empty_text")
                if nm and nm in seen_names:
                    violations_set.add("duplicate_interest_name")
                seen_names.add(nm)
                topics = interest.get("topics", [])
                if not topics:
                    violations_set.add("empty_text")
                seen_topics = set()
                for topic in topics:
                    tn = user_profile_rules.normalize_name(topic.get("topic"))
                    if tn and tn in seen_topics:
                        violations_set.add("duplicate_topic_name")
                    seen_topics.add(tn)
                    ev = topic.get("evidence") or []
                    if not ev:
                        violations_set.add("empty_evidence")
                    elif any(not isinstance(idx, int) or idx < 0 or idx >= n_signals for idx in ev):
                        violations_set.add("evidence_out_of_range")
        violations = sorted(violations_set)
        rule_pass = json_valid and not violations

    if finish_reason == "length" and "truncated" not in violations:
        violations.append("truncated")
    rule_pass = rule_pass and finish_reason != "length"
    return {
        "json_valid": int(json_valid),
        "rule_pass": int(rule_pass),
        "violations": violations,
        "n_interests": len(l1.get("interests", [])),
    }


def score_l2_step(l2: dict, delta_interests: list[dict], check_language: bool) -> dict:
    """Rule-check one Layer-2 merge call and detect potential missed merges (overlap on add)."""
    mode = l2.get("mode", "empty")
    if mode != "merge":
        return {
            "mode": mode,
            "json_valid": 1,
            "rule_pass": 1,
            "violations": [],
            "n_merge": 0,
            "n_add": len(delta_interests) if mode == "init" else 0,
            "n_decisions": len(delta_interests) if mode == "init" else 0,
            "merge_ratio": 0.0,
            "has_overlap_hint": False,
            "overlap_details": [],
        }

    text = l2.get("text", "")
    finish_reason = l2.get("finish_reason")
    shown = l2.get("prev_snapshot_shown", [])
    if check_language and l2.get("prompt"):
        res = user_profile_rules.score_example([{"role": "user", "content": l2["prompt"]}], text)
        json_valid = bool(res["json_valid"])
        violations = list(res["violations"])
        rule_pass = bool(res["rule_pass"])
    else:
        parsed = user_profile_rules.parse_json_object(text)
        json_valid = parsed is not None and user_profile_rules.layer2_keys_valid(parsed)
        violations_set = set()
        if json_valid:
            snap_names = {i["interest_name"] for i in shown}
            delta_names = [i["interest_name"] for i in delta_interests]
            counts = Counter()
            merges_by_snap: dict[str, list[tuple[str, str]]] = {}
            for d in parsed.get("decisions", []):
                dn = d.get("delta_interest_name", "")
                counts[dn] += 1
                if d.get("action") == "merge":
                    sn = d.get("snapshot_interest_name", "")
                    if sn not in snap_names:
                        violations_set.add("unknown_snapshot_name")
                    ns = user_profile_rules.normalize_name(sn)
                    if ns:
                        merges_by_snap.setdefault(ns, []).append((
                            user_profile_rules.normalize_name(dn),
                            user_profile_rules.normalize_name(d.get("merged_interest_name", "")),
                        ))
            if any(counts[name] == 0 for name in delta_names):
                violations_set.add("delta_not_covered")
            if any(c > 1 for c in counts.values()):
                violations_set.add("delta_decided_twice")
            for ns, entries in merges_by_snap.items():
                if len(entries) == 1:
                    nd, nm = entries[0]
                    if nd == ns != nm:
                        violations_set.add("same_name_merge_renamed")
                elif len({nm for _, nm in entries}) > 1:
                    violations_set.add("conflicting_merged_names")
        violations = sorted(violations_set)
        rule_pass = json_valid and not violations

    if finish_reason == "length" and "truncated" not in violations:
        violations.append("truncated")
    rule_pass = rule_pass and finish_reason != "length"

    decisions = l2.get("raw_decisions", []) if json_valid else []
    n_merge = sum(1 for d in decisions if d.get("action") == "merge")
    n_add = sum(1 for d in decisions if d.get("action") == "add")
    n_dec = len(decisions)

    delta_topics = {
        _norm(i["interest_name"]): {_norm(t["topic"] if isinstance(t, dict) else t) for t in i.get("topics", [])}
        for i in delta_interests
    }
    snap_topics = [
        (i["interest_name"], _norm(i["interest_name"]), {_norm(t) for t in i.get("topics", [])})
        for i in shown
    ]
    overlap_details = []
    for d in decisions:
        if d.get("action") != "add":
            continue
        dn_raw = d.get("delta_interest_name", "")
        dn = _norm(dn_raw)
        d_tps = delta_topics.get(dn, set())
        for s_raw, sn, s_tps in snap_topics:
            shared = sorted(t for t in (d_tps & s_tps) if t)
            if sn == dn or shared:
                overlap_details.append({
                    "delta": dn_raw,
                    "snapshot": s_raw,
                    "shared_topics": shared[:5],
                    "same_name": sn == dn,
                })
                break

    return {
        "mode": mode,
        "json_valid": int(json_valid),
        "rule_pass": int(rule_pass),
        "violations": violations,
        "n_merge": n_merge,
        "n_add": n_add,
        "n_decisions": n_dec,
        "merge_ratio": (n_merge / n_dec) if n_dec else 0.0,
        "has_overlap_hint": bool(overlap_details),
        "overlap_details": overlap_details,
    }


def build_interest_lineage(steps: list[dict], final_snapshot: list[dict]) -> dict[str, list[dict]]:
    """Trace each final interest's creation, merges, and renames back across all active windows."""
    # Map current lowercase name -> event list; follow aliases on rename/merge.
    events_by_name: dict[str, list[dict]] = {}
    for step in steps:
        idx = step["step_idx"]
        w_end = step["window_end"]
        l2 = step["l2"]
        for d in l2.get("applied_decisions") or []:
            action = (d.get("action") or "add").lower()
            if action == "merge":
                snap_name = d.get("snapshot_interest_name", "")
                delta_name = d.get("delta_interest_name", "")
                merged_name = d.get("merged_interest_name") or snap_name
                history = list(events_by_name.get(_norm(snap_name), []))
                history.append({
                    "step_idx": idx,
                    "window_end": w_end,
                    "event": "merged",
                    "delta_name": delta_name,
                    "from_name": snap_name,
                    "to_name": merged_name,
                    "renamed": _norm(snap_name) != _norm(merged_name),
                })
                events_by_name[_norm(merged_name)] = history
                if _norm(snap_name) != _norm(merged_name):
                    events_by_name[_norm(snap_name)] = history
            else:
                delta_name = d.get("delta_interest_name") or d.get("merged_interest_name") or ""
                key = _norm(delta_name)
                if key in events_by_name:
                    history = list(events_by_name[key])
                    history.append({
                        "step_idx": idx,
                        "window_end": w_end,
                        "event": "merged_same_name",
                        "delta_name": delta_name,
                        "from_name": delta_name,
                        "to_name": delta_name,
                        "renamed": False,
                    })
                    events_by_name[key] = history
                else:
                    events_by_name[key] = [{
                        "step_idx": idx,
                        "window_end": w_end,
                        "event": "added",
                        "delta_name": delta_name,
                        "from_name": "",
                        "to_name": delta_name,
                        "renamed": False,
                    }]

    return {
        interest["interest_name"]: events_by_name.get(_norm(interest["interest_name"]), [])
        for interest in final_snapshot
    }


def find_final_duplicates(final_snapshot: list[dict]) -> list[dict]:
    """Flag pairs of distinct interests in the final profile that share topics or normalized names."""
    pairs = []
    items = [
        (
            i["interest_name"],
            user_profile_rules.normalize_name(i["interest_name"]),
            {_norm(t["topic"]) for t in i.get("topics", []) if _norm(t["topic"])},
        )
        for i in final_snapshot
    ]
    for i in range(len(items)):
        name_a, norm_a, topics_a = items[i]
        for j in range(i + 1, len(items)):
            name_b, norm_b, topics_b = items[j]
            shared = sorted(topics_a & topics_b)
            same_norm = bool(norm_a and norm_a == norm_b)
            if same_norm or shared:
                pairs.append({
                    "a": name_a,
                    "b": name_b,
                    "same_normalized_name": same_norm,
                    "shared_topics": shared[:5],
                })
    return pairs


def score_user_trajectory(row: dict, check_language: bool) -> dict:
    """Compute step-level and user-level continuous-merge diagnostics for one trajectory."""
    scored_steps = []
    cum_l1_interests = 0
    total_merges = total_adds = 0
    l1_valid = l1_pass = 0
    l2_calls = l2_valid = l2_pass = 0
    overlap_steps = 0

    for step in row["steps"]:
        l1_score = score_l1_step(step["l1"], len(step["signals"]), check_language=check_language)
        l2_score = score_l2_step(step["l2"], step["l1"]["interests"], check_language=check_language)

        l1_valid += l1_score["json_valid"]
        l1_pass += l1_score["rule_pass"]
        cum_l1_interests += l1_score["n_interests"]

        if l2_score["mode"] == "merge":
            l2_calls += 1
            l2_valid += l2_score["json_valid"]
            l2_pass += l2_score["rule_pass"]
            total_merges += l2_score["n_merge"]
            total_adds += l2_score["n_add"]
            if l2_score["has_overlap_hint"]:
                overlap_steps += 1

        scored_steps.append({
            **step,
            "cum_l1_interests": cum_l1_interests,
            "n_snapshot_after": len(step["l2"]["snapshot_after"]),
            "l1_metrics": l1_score,
            "l2_metrics": l2_score,
        })

    final_snapshot = row.get("final_snapshot", [])
    lineage = build_interest_lineage(scored_steps, final_snapshot)
    final_duplicates = find_final_duplicates(final_snapshot)

    total_dec = total_merges + total_adds
    n_final = len(final_snapshot)
    state_counts = dict(Counter(i.get("state", "") for i in final_snapshot))
    merged_interest_share = (
        sum(1 for i in final_snapshot if int(i.get("count") or 1) >= 2) / n_final
        if n_final else 0.0
    )
    avg_count = statistics.mean(int(i.get("count") or 1) for i in final_snapshot) if n_final else 0.0
    max_count = max((int(i.get("count") or 1) for i in final_snapshot), default=0)
    compression_ratio = (n_final / cum_l1_interests) if cum_l1_interests else 0.0

    n_steps = len(scored_steps)
    metrics = {
        "n_steps": n_steps,
        "l1_calls": n_steps,
        "l1_json_valid": (l1_valid / n_steps) if n_steps else 0.0,
        "l1_rule_pass": (l1_pass / n_steps) if n_steps else 0.0,
        "l2_merge_calls": l2_calls,
        "l2_json_valid": (l2_valid / l2_calls) if l2_calls else 1.0,
        "l2_rule_pass": (l2_pass / l2_calls) if l2_calls else 1.0,
        "total_merges": total_merges,
        "total_adds": total_adds,
        "merge_ratio": (total_merges / total_dec) if total_dec else 0.0,
        "total_l1_interests": cum_l1_interests,
        "final_interests": n_final,
        "compression_ratio": compression_ratio,
        "avg_interest_count": avg_count,
        "max_interest_count": max_count,
        "merged_interest_share": merged_interest_share,
        "overlap_steps": overlap_steps,
        "final_duplicate_pairs": len(final_duplicates),
        "state_counts": state_counts,
        "has_rule_break": (l1_pass < n_steps) or (l2_pass < l2_calls),
    }

    return {
        "case_id": row["case_id"],
        "user_id": row["user_id"],
        "language": row.get("language", ""),
        "date_min": row.get("date_min", ""),
        "date_max": row.get("date_max", ""),
        "span_days": row.get("span_days", 0),
        "n_raw_behaviors": row.get("n_raw_behaviors", 0),
        "n_clean_behaviors": row.get("n_clean_behaviors", 0),
        "n_active_windows": n_steps,
        "metrics": metrics,
        "steps": scored_steps,
        "final_snapshot": final_snapshot,
        "lineage": lineage,
        "final_duplicates": final_duplicates,
    }


def summarize_trajectories(users: list[dict]) -> dict:
    """Aggregate global and per-language metrics across all scored user trajectories."""
    l1_calls = sum(u["metrics"]["l1_calls"] for u in users)
    l1_valid = sum(s["l1_metrics"]["json_valid"] for u in users for s in u["steps"])
    l1_pass = sum(s["l1_metrics"]["rule_pass"] for u in users for s in u["steps"])

    l2_merge_steps = [s for u in users for s in u["steps"] if s["l2_metrics"]["mode"] == "merge"]
    l2_calls = len(l2_merge_steps)
    l2_valid = sum(s["l2_metrics"]["json_valid"] for s in l2_merge_steps)
    l2_pass = sum(s["l2_metrics"]["rule_pass"] for s in l2_merge_steps)

    total_merges = sum(u["metrics"]["total_merges"] for u in users)
    total_adds = sum(u["metrics"]["total_adds"] for u in users)
    total_dec = total_merges + total_adds

    total_l1_interests = sum(u["metrics"]["total_l1_interests"] for u in users)
    total_final_interests = sum(u["metrics"]["final_interests"] for u in users)

    l1_violations = Counter(v for u in users for s in u["steps"] for v in s["l1_metrics"]["violations"])
    l2_violations = Counter(v for s in l2_merge_steps for v in s["l2_metrics"]["violations"])
    state_counts = Counter(i.get("state", "") for u in users for i in u["final_snapshot"])

    by_language = {}
    for lang in sorted({u["language"] for u in users}):
        sub = [u for u in users if u["language"] == lang]
        sub_m = sum(u["metrics"]["total_merges"] for u in sub)
        sub_a = sum(u["metrics"]["total_adds"] for u in sub)
        sub_l1 = sum(u["metrics"]["total_l1_interests"] for u in sub)
        sub_fin = sum(u["metrics"]["final_interests"] for u in sub)
        by_language[lang] = {
            "users": len(sub),
            "avg_active_windows": statistics.mean(u["n_active_windows"] for u in sub),
            "merge_ratio": (sub_m / (sub_m + sub_a)) if (sub_m + sub_a) else 0.0,
            "avg_final_interests": statistics.mean(u["metrics"]["final_interests"] for u in sub),
            "compression_ratio": (sub_fin / sub_l1) if sub_l1 else 0.0,
        }

    return {
        "users": len(users),
        "languages": dict(Counter(u["language"] for u in users)),
        "by_language": by_language,
        "avg_span_days": statistics.mean(u["span_days"] for u in users) if users else 0.0,
        "avg_active_windows": statistics.mean(u["n_active_windows"] for u in users) if users else 0.0,
        "l1_calls": l1_calls,
        "l1_json_valid": (l1_valid / l1_calls) if l1_calls else 0.0,
        "l1_rule_pass": (l1_pass / l1_calls) if l1_calls else 0.0,
        "l2_merge_calls": l2_calls,
        "l2_json_valid": (l2_valid / l2_calls) if l2_calls else 1.0,
        "l2_rule_pass": (l2_pass / l2_calls) if l2_calls else 1.0,
        "total_merges": total_merges,
        "total_adds": total_adds,
        "merge_ratio": (total_merges / total_dec) if total_dec else 0.0,
        "avg_total_l1_interests": (total_l1_interests / len(users)) if users else 0.0,
        "avg_final_interests": (total_final_interests / len(users)) if users else 0.0,
        "compression_ratio": (total_final_interests / total_l1_interests) if total_l1_interests else 0.0,
        "avg_final_interest_count": (
            statistics.mean(u["metrics"]["avg_interest_count"] for u in users) if users else 0.0
        ),
        "users_with_rule_break": sum(1 for u in users if u["metrics"]["has_rule_break"]),
        "users_with_overlap_hint": sum(1 for u in users if u["metrics"]["overlap_steps"] > 0),
        "users_with_final_duplicates": sum(1 for u in users if u["metrics"]["final_duplicate_pairs"] > 0),
        "final_state_counts": dict(state_counts),
        "l1_violations": dict(l1_violations.most_common()),
        "l2_violations": dict(l2_violations.most_common()),
    }


def write_html(path: Path, payload: dict) -> None:
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(template.replace("/*__DATA__*/", encoded, 1), encoding="utf-8")


def report(args: argparse.Namespace) -> None:
    """Build summary.json and self-contained report.html from trajectories.jsonl (no GPU needed)."""
    rows = read_jsonl(args.output_dir / "trajectories.jsonl")
    settings_path = args.output_dir / "rollout_settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}

    check_language = not getattr(args, "no_language_check", False)
    if check_language:
        try:
            import fasttext  # noqa: F401
        except ImportError:
            print("Warning: fasttext not installed; running report without language check.", flush=True)
            check_language = False

    scored_users = [score_user_trajectory(row, check_language=check_language) for row in rows]
    summary = summarize_trajectories(scored_users)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    write_html(args.output_dir / "report.html", {"settings": settings, "summary": summary, "users": scored_users})

    print(
        f"{summary['users']} user(s) ({summary['languages']}), avg {summary['avg_active_windows']:.1f} windows / "
        f"{summary['avg_span_days']:.0f} days:\n"
        f"  L1: valid {summary['l1_json_valid']:.3f}, rule_pass {summary['l1_rule_pass']:.3f} ({summary['l1_calls']} calls)\n"
        f"  L2: valid {summary['l2_json_valid']:.3f}, rule_pass {summary['l2_rule_pass']:.3f} ({summary['l2_merge_calls']} merge calls), "
        f"merge {summary['total_merges']}/{summary['total_merges'] + summary['total_adds']} ({summary['merge_ratio']:.1%})\n"
        f"  Compression: avg {summary['avg_total_l1_interests']:.1f} cumulative L1 -> {summary['avg_final_interests']:.1f} final "
        f"({summary['compression_ratio']:.1%}), overlap-on-add {summary['users_with_overlap_hint']} users, "
        f"final-dup {summary['users_with_final_duplicates']} users",
        flush=True,
    )
    if summary["l1_violations"]:
        print("  L1 violations:", summary["l1_violations"], flush=True)
    if summary["l2_violations"]:
        print("  L2 violations:", summary["l2_violations"], flush=True)
    print(f"-> {args.output_dir / 'summary.json'}, {args.output_dir / 'report.html'}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output_dir", type=Path, required=True)
    common.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("prepare", parents=[common], help=f"Select top-K users from {HF_SUBSET}")
    p.add_argument("--data_dir", type=Path,
                   help=f"Optional local folder holding {HF_SUBSET}/*.parquet or *.jsonl (default: {DEFAULT_DATA_DIR})")
    p.add_argument("--language", default="zh,en",
                   help="Comma-separated language filter (default: 'zh,en'; pass '' or 'all' for no filter)")
    p.add_argument("--top_k", type=int, default=20,
                   help="Number of users to keep (default: 20; 0 = all matching users)")
    p.add_argument("--min_windows", type=int, default=2,
                   help="Minimum active weekly windows required per user so L2 merge is exercised (default: 2)")
    p.add_argument("--window_days", type=int, default=7, help="Days per window (default: 7)")
    p.add_argument("--order", choices=["seeded", "longest", "userid"], default="seeded",
                   help="User ordering before taking --top_k (default: seeded)")
    p.add_argument("--no_balance_languages", action="store_true",
                   help="Do not round-robin balance across multiple target languages when slicing --top_k")

    r = sub.add_parser("rollout", parents=[common], help="Run sequential L1->L2 inference on users.jsonl, then report")
    r.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    r.add_argument("--window_days", type=int, default=7)
    r.add_argument("--grid_start_date", type=date.fromisoformat,
                   help="Optional fixed global grid start date (default: each user's earliest behavior date)")
    r.add_argument("--temperature", type=float, default=0.6)
    r.add_argument("--top_p", type=float, default=0.8)
    r.add_argument("--max_retries", type=int, default=2)
    r.add_argument("--max_tokens", type=int, default=0, help="Cap on generated tokens (0 = inference budget)")
    r.add_argument("--engine_preset", choices=["original", "best"], default="best")
    r.add_argument("--num_gpus", type=int, default=0, help="0 = every visible GPU")
    r.add_argument("--gpu_memory_utilization", type=float)
    r.add_argument("--max_num_seqs", type=int)
    r.add_argument("--no_language_check", action="store_true", help="Skip fastText language check in report")

    s = sub.add_parser("report", parents=[common], help="Rebuild summary.json and report.html from trajectories.jsonl")
    s.add_argument("--no_language_check", action="store_true", help="Skip fastText language check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"prepare": prepare, "rollout": rollout, "report": report}[args.command](args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
