"""Step 1 of the e2e ads eval: Eval_Dataset_User_Past_Behavior + Eval_Dataset_User_Future_Behavior of
yufan/user_profile_dataset -> the profile model's input and assessment rows.

Downloads only:
  - Eval_Dataset_User_Past_Behavior/*.parquet    ({"userid", "past_behavior"}, deduplicated per user)
  - Eval_Dataset_User_Future_Behavior/*.parquet  ({"userid", "future_behavior"}, deduplicated per (userid, behavior))
(gated: HF_TOKEN, UU_LLM/hf_token.txt, or `hf auth login`) and writes to --work_dir:
  users.jsonl  one line per user sorted by userid ascending, {"user_id", "past_behaviors"}, the input of
               ../../inference. Source names take the inference spelling (e.g. "UET" -> "Uet"), which its signal filter
               needs: an unknown source is dropped.
  rows.jsonl   one line per future behavior of the selected users, {"userid", "future_behavior"}, ordered by
               (userid, future_behavior).
Both are skipped when they exist.

  python prepare_data.py --work_dir <dir>
"""
import argparse
from collections import Counter
import glob
import json
import os
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

CODE = Path(__file__).resolve().parents[2]
UU_LLM = CODE.parent
sys.path.insert(0, str(CODE / "inference"))
from utils import SOURCE_RANK  # noqa: E402

DATASET_REPO = "yufan/user_profile_dataset"
PAST_SUBSET = "Eval_Dataset_User_Past_Behavior"
FUTURE_SUBSET = "Eval_Dataset_User_Future_Behavior"
HF_TOKEN_FILES = tuple(d / name for d in (UU_LLM, UU_LLM.parent) for name in ("hf_token.txt", "HF_Key"))


def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for path in HF_TOKEN_FILES:
        if path.exists():
            parts = path.read_text(encoding="utf-8").split()
            if parts:
                return parts[0]
    return None


def subset_files(data_root, subset):
    return sorted(glob.glob(os.path.join(data_root, subset, "*.parquet")))


def download_subset(data_root, subset):
    """Only <subset>/*.parquet; skipped when already under data_root."""
    if not subset_files(data_root, subset):
        from huggingface_hub import snapshot_download
        snapshot_download(DATASET_REPO, repo_type="dataset", allow_patterns=[f"{subset}/*.parquet"],
                          local_dir=data_root, token=hf_token())
    files = subset_files(data_root, subset)
    if not files:
        raise FileNotFoundError(f"No {subset}/*.parquet under {data_root}")
    return files


def prepare(work_dir, data_root, max_users=0):
    work_dir = Path(work_dir)
    users_file, rows_file = work_dir / "users.jsonl", work_dir / "rows.jsonl"
    if users_file.exists() and rows_file.exists():
        print(f"{users_file} and {rows_file} exist: skipping")
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    past_files = download_subset(data_root, PAST_SUBSET)
    future_files = download_subset(data_root, FUTURE_SUBSET)
    canonical = {source.lower(): source for source in SOURCE_RANK}

    # Deterministically sort all unique userids ascending before taking top max_users so every run compares the same set.
    all_user_ids = sorted({
        uid for file in past_files
        for uid in pq.read_table(file, columns=["userid"]).column("userid").to_pylist()
        if uid is not None
    })
    selected_user_ids = all_user_ids[:max_users] if max_users else all_user_ids
    selected_set = set(selected_user_ids)

    user_lines, sources = {}, Counter()
    past_total = sum(pq.ParquetFile(file).metadata.num_rows for file in past_files)
    tmp_users, tmp_rows = users_file.with_suffix(".jsonl.tmp"), rows_file.with_suffix(".jsonl.tmp")

    with tqdm(total=past_total, desc=f"Reading {PAST_SUBSET}", unit="user", dynamic_ncols=True) as bar:
        for file in past_files:
            if len(user_lines) == len(selected_set):
                break
            for batch in pq.ParquetFile(file).iter_batches(batch_size=256, columns=["userid", "past_behavior"]):
                user_ids = batch.column("userid").to_pylist()
                keep = {}
                for j, user_id in enumerate(user_ids):
                    if user_id in selected_set and user_id not in user_lines and user_id not in keep:
                        keep[user_id] = j
                if keep:
                    pasts = batch.column("past_behavior").take(pa.array(list(keep.values()), pa.int64())).to_pylist()
                    for user_id, past in zip(keep, pasts):
                        behaviors = [{"source": canonical.get(str(b["source"]).lower(), b["source"]),
                                      "action": b["action"], "date": str(b["date"])} for b in past or []]
                        sources.update(b["source"] for b in behaviors)
                        user_lines[user_id] = json.dumps({"user_id": user_id, "past_behaviors": behaviors},
                                                         ensure_ascii=False)
                bar.update(len(user_ids))
                bar.set_postfix(users=len(user_lines))
                if len(user_lines) == len(selected_set):
                    break

    with tmp_users.open("w", encoding="utf-8") as users_out:
        for user_id in selected_user_ids:
            users_out.write(user_lines[user_id] + "\n")

    rows_by_user = {user_id: [] for user_id in selected_user_ids}
    future_total = sum(pq.ParquetFile(file).metadata.num_rows for file in future_files)
    n_rows = 0
    with tqdm(total=future_total, desc=f"Reading {FUTURE_SUBSET}", unit="row", dynamic_ncols=True) as bar:
        for file in future_files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=4096, columns=["userid", "future_behavior"]):
                user_ids = batch.column("userid").to_pylist()
                futures = batch.column("future_behavior").to_pylist()
                for user_id, future in zip(user_ids, futures):
                    if user_id in selected_set:
                        rows_by_user[user_id].append(future)
                        n_rows += 1
                bar.update(len(user_ids))
                bar.set_postfix(rows=n_rows)

    future_users = 0
    with tmp_rows.open("w", encoding="utf-8") as rows_out:
        for user_id in selected_user_ids:
            futures = rows_by_user[user_id]
            if futures:
                future_users += 1
                for future in sorted(futures):
                    rows_out.write(json.dumps({"userid": user_id, "future_behavior": future},
                                              ensure_ascii=False) + "\n")

    tmp_users.replace(users_file)
    tmp_rows.replace(rows_file)
    unknown = {source: count for source, count in sources.items() if source not in SOURCE_RANK}
    print(f"Saved {users_file} ({len(selected_user_ids)} users, sorted by userid) and "
          f"{rows_file} ({n_rows} rows across {future_users} users). Past sources: {dict(sources)}"
          + (f"; dropped by the profile model: {unknown}" if unknown else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--data_root", default=str(UU_LLM / "data"),
                        help=f"Local folder holding {PAST_SUBSET} and {FUTURE_SUBSET} parquet files "
                             f"(downloaded from {DATASET_REPO} if missing); default UU_LLM/data (git-ignored)")
    parser.add_argument("--max_users", type=int, default=0,
                        help="Only the first N users (sorted by userid ascending) and their rows (0 = all)")
    args = parser.parse_args()
    prepare(args.work_dir, args.data_root, args.max_users)


if __name__ == "__main__":
    main()
