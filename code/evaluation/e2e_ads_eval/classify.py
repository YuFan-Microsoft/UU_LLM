"""Step 3 of the e2e ads eval: each assessment row (user profile, future behavior) scored by the profile classifier.

Each user's first --top_k (10) commercial interests of commercial.jsonl (step 2, sorted by confidence) become the
mai_profile string of EVAL_Dataset, the classifier's training input, and every row of rows.jsonl (step 1) is scored by
a ../../trainer/JEV/Qwen35_profile_classifier.py checkpoint with its prompt, truncation and class head. Every
--report_rows rows (over all GPUs) the share of each predicted label so far is printed. Writes to --output_dir:
  predictions.jsonl  {"userid", "future_behavior", "pred_label", "probability": {label: p}} per row
  profiles.jsonl     {"userid", "n_commercial_interests", "mai_profile"} per user
  summary.json       micro + macro label counts / shares overall and by activity & en/others language, plus L3
                     commercial truncation ratios and the run settings

  accelerate launch --multi_gpu --num_processes 8 classify.py [--checkpoint <classifier dir>] \
      --commercial_file commercial.jsonl --rows_file rows.jsonl [--users_file users.jsonl] --output_dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trainer" / "JEV"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))

PROFILE_FIELDS = ("Brand", "Product", "Retailer")
ACTIVITY_BUCKETS = (
    ("<1000", 0, 1000),
    ("1000-2999", 1000, 3000),
    (">=3000", 3000, None),
)
LANGUAGE_BUCKETS = ("en", "others")
L3_ACTIVE_KEY = "l3_commercial_active_interests"
L3_DROPPED_KEY = "l3_commercial_dropped_interests"


# =========================================================
# Data
# =========================================================
def mai_profile(interests):
    """EVAL_Dataset's mai_profile string of these commercial interests: every Category; then per interest name its
    Brand, Product and Retailer items and the bare {"Interest": name}; then every Query and every Topic. Each group is
    sorted by the JSON text of its items, as EVAL_Dataset is ("Canva AI" before "Canva": a space sorts before the
    closing quote). Values are kept as written (EVAL_Dataset keeps e.g. " Crop Knit"); empty ones are skipped."""
    def text(value):
        return value if isinstance(value, str) and value.strip() else ""

    def values(key, group):
        return {text(v) for interest in group for v in interest.get(key) or []} - {""}

    def ordered(items):
        return sorted(items, key=lambda item: json.dumps(item, ensure_ascii=False))

    items = ordered({"Category": c} for c in {text(i.get("Category")) for i in interests} - {""})
    for bare in ordered({"Interest": name} for name in {text(i.get("Interest")) for i in interests} - {""}):
        group = [i for i in interests if text(i.get("Interest")) == bare["Interest"]]
        for key in PROFILE_FIELDS:
            items += ordered({**bare, key: value} for value in values(key, group))
        items.append(bare)
    items += ordered({"Query": q} for q in values("Query", interests))
    items += ordered({"Topic": t} for t in values("Topic", interests))
    return json.dumps(items, ensure_ascii=False)


def read_jsonl(path, desc):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in tqdm(f, desc=desc, unit="line", dynamic_ncols=True) if line.strip()]


def load_profiles(commercial_file, rows_file, top_k):
    """(profile strings, user ids, profile index per row, behaviors, rows, n interests per user, users missing from
    commercial_file, optional L3 commercial truncation map). A missing user gets the empty profile "[]"."""
    commercial = {}
    truncation = {}
    has_truncation = False
    for record in read_jsonl(commercial_file, "Reading commercial profiles"):
        interests = record["interests"]
        if interests and "Interest" not in interests[0]:
            raise ValueError(f"{commercial_file} has no interest names: write it with commercial_profiles.py, not "
                             "../../inference/run_commercial_inference.py")
        user_id = record["user_id"]
        commercial[user_id] = interests[:top_k]
        if L3_ACTIVE_KEY in record and L3_DROPPED_KEY in record:
            has_truncation = True
            truncation[user_id] = (int(record[L3_ACTIVE_KEY]), int(record[L3_DROPPED_KEY]))
    rows = read_jsonl(rows_file, "Reading assessment rows")
    user_ids = list(dict.fromkeys(row["userid"] for row in rows))
    profiles = [mai_profile(commercial.get(user_id, []))
                for user_id in tqdm(user_ids, desc="Building mai_profile", unit="user", dynamic_ncols=True)]
    position = {user_id: i for i, user_id in enumerate(user_ids)}
    profile_idx = np.array([position[row["userid"]] for row in rows], dtype=np.int64)
    counts = [len(commercial.get(user_id, [])) for user_id in user_ids]
    missing = sum(user_id not in commercial for user_id in user_ids)
    return (profiles, user_ids, profile_idx, [row["future_behavior"] for row in rows], rows, counts, missing,
            truncation if has_truncation else None)


def activity_bucket(n_past: int) -> str:
    for name, low, high in ACTIVITY_BUCKETS:
        if n_past >= low and (high is None or n_past < high):
            return name
    return ACTIVITY_BUCKETS[0][0]


def detect_en_or_others(actions, detector=None) -> str:
    if detector is None:
        import user_profile_rules
        detector = user_profile_rules.detect_language
    return "en" if detector(actions) == "en" else "others"


def resolve_users_file(users_file: str, rows_file: str) -> Path | None:
    if users_file:
        path = Path(users_file)
        if not path.is_file():
            raise FileNotFoundError(f"users_file not found: {path}")
        return path
    sibling = Path(rows_file).with_name("users.jsonl")
    return sibling if sibling.is_file() else None


def load_user_metadata(users_file: Path, user_ids, detector=None) -> dict[str, dict]:
    """Stream users.jsonl to extract each user's activity bucket and en/others language."""
    if detector is None:
        import user_profile_rules
        user_profile_rules.language_tools()
        detector = user_profile_rules.detect_language
    target = set(user_ids)
    meta = {}
    with open(users_file, encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading user metadata", unit="user", dynamic_ncols=True):
            if not line.strip():
                continue
            record = json.loads(line)
            user_id = record.get("user_id")
            if user_id not in target:
                continue
            past = record.get("past_behaviors") or []
            actions = [b["action"] for b in past if isinstance(b, dict) and b.get("action")]
            meta[user_id] = {
                "n_past": len(past),
                "activity": activity_bucket(len(past)),
                "language": detect_en_or_others(actions, detector=detector),
            }
            if len(meta) == len(target):
                break
    return meta


def summarize_predictions(pred, profile_idx, user_ids, labels, user_meta=None, truncation=None) -> dict:
    """Compute overall micro + macro metrics, plus concise per-bucket metrics by activity and en/others language."""
    pred = np.asarray(pred, dtype=np.int64)
    profile_idx = np.asarray(profile_idx, dtype=np.int64)
    user_label_counts = np.zeros((len(user_ids), len(labels)), dtype=np.int64)
    if len(pred):
        np.add.at(user_label_counts, (profile_idx, pred), 1)
    user_row_counts = user_label_counts.sum(axis=1)
    scored_users = np.flatnonzero(user_row_counts > 0)

    def overall_metrics(idxs) -> dict:
        n_users = int(len(idxs))
        if n_users == 0:
            micro_counts = np.zeros(len(labels), dtype=np.int64)
            micro_ratios = {label: 0.0 for label in labels}
            macro_ratios = {label: 0.0 for label in labels}
            total_rows = 0
        else:
            sub_counts = user_label_counts[idxs]
            sub_rows = user_row_counts[idxs]
            micro_counts = sub_counts.sum(axis=0)
            total_rows = int(micro_counts.sum())
            micro_ratios = {label: float(c / total_rows) if total_rows else 0.0
                            for label, c in zip(labels, micro_counts)}
            macro_means = (sub_counts / sub_rows[:, None]).mean(axis=0)
            macro_ratios = {label: float(v) for label, v in zip(labels, macro_means)}
        metrics = {
            "n_users": n_users,
            "n_rows": total_rows,
            "label_counts": {label: int(c) for label, c in zip(labels, micro_counts)},
            "micro_ratios": micro_ratios,
            "macro_ratios": macro_ratios,
        }
        if truncation is not None:
            active = dropped = trunc_users = 0
            for i in idxs:
                u_active, u_dropped = truncation.get(user_ids[int(i)], (0, 0))
                active += u_active
                dropped += u_dropped
                trunc_users += int(u_dropped > 0)
            metrics["commercial_truncation"] = {
                "truncated_users": trunc_users,
                "truncated_user_ratio": float(trunc_users / n_users) if n_users else 0.0,
                "dropped_interests": dropped,
                "active_interests": active,
                "dropped_interest_ratio": float(dropped / active) if active else 0.0,
            }
        return metrics

    def bucket_metrics(idxs) -> dict:
        idxs = np.asarray(idxs, dtype=np.int64)
        n_users = int(len(idxs))
        if n_users == 0:
            total_rows = 0
            micro_ratios = {label: 0.0 for label in labels}
        else:
            micro_counts = user_label_counts[idxs].sum(axis=0)
            total_rows = int(micro_counts.sum())
            micro_ratios = {label: float(c / total_rows) if total_rows else 0.0
                            for label, c in zip(labels, micro_counts)}
        metrics = {
            "n_users": n_users,
            "n_rows": total_rows,
            "partial_or_perfect_match": float(
                micro_ratios.get("partial match", 0.0) + micro_ratios.get("perfect match", 0.0)
            ),
            "perfect_match": float(micro_ratios.get("perfect match", 0.0)),
        }
        if truncation is not None:
            trunc_users = sum(1 for i in idxs if truncation.get(user_ids[int(i)], (0, 0))[1] > 0)
            metrics["commercial_truncated_user_ratio"] = float(trunc_users / n_users) if n_users else 0.0
        return metrics

    result = {"overall": overall_metrics(scored_users)}
    if user_meta is not None:
        activity_groups = {name: [] for name, _, _ in ACTIVITY_BUCKETS}
        language_groups = {lang: [] for lang in LANGUAGE_BUCKETS}
        for i in scored_users:
            info = user_meta.get(user_ids[int(i)])
            act = info["activity"] if info else ACTIVITY_BUCKETS[0][0]
            lang = info["language"] if info else "others"
            activity_groups[act].append(int(i))
            language_groups[lang].append(int(i))
        result["by_activity"] = {name: bucket_metrics(activity_groups[name]) for name, _, _ in ACTIVITY_BUCKETS}
        result["by_language"] = {lang: bucket_metrics(language_groups[lang]) for lang in LANGUAGE_BUCKETS}
    return result


def format_summary_report(summary: dict, labels) -> str:
    """Concise multi-line report covering overall micro/macro, commercial truncation, activity and en/others language."""
    micro = summary["label_ratios"]
    macro = summary["macro_ratios"]
    micro_pp = micro.get("partial match", 0.0) + micro.get("perfect match", 0.0)
    macro_pp = macro.get("partial match", 0.0) + macro.get("perfect match", 0.0)
    lines = [
        f"[Overall Micro] {summary['n_rows']} rows, {summary['n_users']} users | "
        + "  ".join(f"{label}: {micro[label]:.2%}" for label in labels)
        + f"  (partial+perfect: {micro_pp:.2%})",
        f"[Overall Macro] {summary['n_users']} users | "
        + "  ".join(f"{label}: {macro[label]:.2%}" for label in labels)
        + f"  (partial+perfect: {macro_pp:.2%})",
    ]
    trunc = summary.get("commercial_truncation")
    if trunc is not None:
        lines.append(
            f"[Commercial Truncation] users: {trunc['truncated_user_ratio']:.2%} "
            f"({trunc['truncated_users']}/{summary['n_users']}) | "
            f"interests: {trunc['dropped_interest_ratio']:.2%} "
            f"({trunc['dropped_interests']}/{trunc['active_interests']})"
        )

    def format_buckets(title: str, groups: dict) -> list[str]:
        rows_out = ["", f"[{title}]"]
        for name, g in groups.items():
            line = (
                f"  {name:<10} {g['n_users']:>5} users  {g['n_rows']:>7} rows | "
                f"partial+perfect: {g['partial_or_perfect_match']:>6.2%}  "
                f"perfect: {g['perfect_match']:>6.2%}"
            )
            if "commercial_truncated_user_ratio" in g:
                line += f" | commercial truncated users: {g['commercial_truncated_user_ratio']:>6.2%}"
            rows_out.append(line)
        return rows_out

    if "by_activity" in summary:
        lines.extend(format_buckets("By Activity", summary["by_activity"]))
    if "by_language" in summary:
        lines.extend(format_buckets("By Language", summary["by_language"]))
    return "\n".join(lines)


# =========================================================
# Inference
# =========================================================
def format_ratios(counts, title, labels):
    total = max(sum(counts), 1)
    return f"[{title}] " + "  ".join(f"{label}: {c} ({c / total:.2%})" for label, c in zip(labels, counts))


def predict(model, loader, accelerator, n, report_rows, labels):
    """[n, 3] softmax probabilities in row order on the main process (None on the others). Every report_rows rows
    (over all GPUs; 0 = never) prints the share of each predicted label so far."""
    import torch
    import torch.nn.functional as F
    from Qwen35_profile_classifier import class_logits

    all_probs, all_index = [], []
    counts = torch.zeros(len(labels), dtype=torch.long)
    done = 0
    progress = tqdm(total=n, desc="Classifier", unit="row", disable=not accelerator.is_main_process,
                    dynamic_ncols=True)
    with torch.no_grad():
        for batch in loader:
            # gather_for_metrics drops the duplicate rows that pad the last batch across GPUs
            logits, index = accelerator.gather_for_metrics((class_logits(model, batch), batch["index"]))
            probs = F.softmax(logits.float(), dim=-1).cpu()
            all_probs.append(probs)
            all_index.append(index.cpu())
            counts += torch.bincount(probs.argmax(-1), minlength=len(labels))
            previous, done = done, done + len(index)
            progress.update(len(index))
            progress.set_postfix({label.split()[0]: f"{c / done:.1%}" for label, c in zip(labels, counts.tolist())})
            if report_rows and done // report_rows > previous // report_rows and accelerator.is_main_process:
                progress.write(format_ratios(counts.tolist(), f"{done}/{n} rows", labels))
    progress.close()
    if not accelerator.is_main_process:
        return None
    probs, index = torch.cat(all_probs), torch.cat(all_index)
    order = torch.argsort(index)
    if not torch.equal(index[order], torch.arange(n)):
        raise RuntimeError(f"Gathered {len(index)} rows, expected each of the {n} rows once")
    return probs[order]


# =========================================================
# Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/yufan/MAI_Profile/checkpoints/reward_model",
                        help="A directory saved by ../../trainer/JEV/Qwen35_profile_classifier.py (default: the reward "
                             "model)")
    parser.add_argument("--commercial_file", required=True, help="commercial_profiles.py output")
    parser.add_argument("--rows_file", required=True, help="prepare_data.py rows.jsonl")
    parser.add_argument("--users_file", default="",
                        help="prepare_data.py users.jsonl for activity & en/others buckets (defaults to sibling "
                             "users.jsonl next to --rows_file if present)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--profile_checkpoint", default="", help="Only recorded in summary.json")
    parser.add_argument("--top_k", type=int, default=10, help="Commercial interests per user, first by position")
    parser.add_argument("--max_length", type=int, default=16384,
                        help="Same as training: longer prompts have the end of the profile cut")
    parser.add_argument("--max_samples", type=int, default=0, help="Only the first N rows (0 = all)")
    parser.add_argument("--batch_size", type=int, default=8, help="Per GPU")
    parser.add_argument("--attn_implementation", default="flash_attention_2",
                        help="Attention of the full-attention layers (flash_attention_2 or sdpa)")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers per GPU (tokenization)")
    parser.add_argument("--report_rows", type=int, default=1000,
                        help="Print the predicted label shares every N rows (over all GPUs; 0 = only at the end)")
    args = parser.parse_args()
    args.gradient_checkpointing = 0  # read by load_classifier
    return args


def main():
    args = parse_args()
    from accelerate import Accelerator
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from Qwen35_profile_classifier import (CLASS_HEAD_FILE, LABELS, ProfileBehaviorDataset, answer_token_ids,
                                           load_classifier, require_linear_attention_kernels)
    from Qwen35_profile_classifier_inference import BatchLengthCollator, IndexedDataset

    accelerator = Accelerator(mixed_precision="bf16")
    main_process = accelerator.is_main_process
    if not os.path.exists(os.path.join(args.checkpoint, CLASS_HEAD_FILE)):
        raise FileNotFoundError(f"{args.checkpoint} has no {CLASS_HEAD_FILE}: not a Qwen35_profile_classifier.py "
                                "checkpoint")
    profiles, user_ids, profile_idx, behaviors, rows, counts, missing, truncation = load_profiles(
        args.commercial_file, args.rows_file, args.top_k)
    n = min(args.max_samples, len(rows)) if args.max_samples else len(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    tokenizer.padding_side = "right"
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    # No labels: class_label is a placeholder the collator carries and nothing reads.
    data = (profiles, profile_idx, behaviors, np.zeros(len(rows), dtype=np.int64))
    dataset = IndexedDataset(ProfileBehaviorDataset(data, tokenizer, args.max_length, np.arange(n)))
    if main_process:
        print(f"{n} of {len(rows)} rows, {len(user_ids)} users ({missing} without a profile, scored with \"[]\"); "
              f"commercial interests per user (first {args.top_k}): mean {np.mean(counts):.2f}, "
              f"empty {sum(c == 0 for c in counts)}")
        print("===== First prompt =====\n" + tokenizer.decode(dataset[0]["input_ids"]) + "\n========================")

    require_linear_attention_kernels()
    # Forward only: each GPU holds the whole model, the rows are sharded across GPUs.
    model = load_classifier(args.checkpoint, answer_token_ids(tokenizer), args).to(accelerator.device).eval()
    loader = accelerator.prepare(DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                            collate_fn=BatchLengthCollator(pad_token_id),
                                            num_workers=args.num_workers, pin_memory=True))
    probs = predict(model, loader, accelerator, n, args.report_rows, LABELS)
    if not main_process:
        return

    pred = probs.argmax(-1)
    users_path = resolve_users_file(args.users_file, args.rows_file)
    user_meta = load_user_metadata(users_path, user_ids) if users_path is not None else None
    metrics = summarize_predictions(pred.numpy(), profile_idx[:n], user_ids, LABELS,
                                    user_meta=user_meta, truncation=truncation)
    overall = metrics["overall"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for i in tqdm(range(n), desc="Writing predictions", unit="row", dynamic_ncols=True):
            out.write(json.dumps({**rows[i], "pred_label": LABELS[int(pred[i])],
                                  "probability": {label: round(float(p), 6) for label, p in zip(LABELS, probs[i])}},
                                 ensure_ascii=False) + "\n")
    with (out_dir / "profiles.jsonl").open("w", encoding="utf-8") as out:
        for user_id, profile, count in tqdm(list(zip(user_ids, profiles, counts)), desc="Writing profiles",
                                            unit="user", dynamic_ncols=True):
            out.write(json.dumps({"userid": user_id, "n_commercial_interests": count, "mai_profile": profile},
                                 ensure_ascii=False) + "\n")
    summary = {"n_rows": overall["n_rows"], "n_users": overall["n_users"], "users_without_profile": missing,
               "users_with_empty_profile": sum(c == 0 for c in counts), "top_k": args.top_k,
               "label_counts": overall["label_counts"],
               "label_ratios": overall["micro_ratios"],
               "macro_ratios": overall["macro_ratios"],
               "classifier_checkpoint": args.checkpoint, "profile_checkpoint": args.profile_checkpoint}
    if "commercial_truncation" in overall:
        summary["commercial_truncation"] = overall["commercial_truncation"]
    if "by_activity" in metrics:
        summary["by_activity"] = metrics["by_activity"]
    if "by_language" in metrics:
        summary["by_language"] = metrics["by_language"]
    print(format_summary_report(summary, LABELS))
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_dir}/predictions.jsonl, profiles.jsonl and summary.json")


if __name__ == "__main__":
    main()
