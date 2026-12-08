"""Step 2 of the e2e ads eval: the Layer-3 commercial interests of every user, with their names.

../../inference/run_commercial_inference.py, imported unchanged (same Layer 1 -> Layer 2 -> Layer 3 run, one vLLM
engine per visible GPU, same command line). Its output lines lack the interest name, which the classifier's
mai_profile needs, so this writes them with "Interest" first, plus each user's L3 commercial prompt-budget truncation
counts:
  {"user_id": "...", "interests": [{"Interest": "...", "Category": "/A/B", "Brand": [...], "Product": [...],
                                    "Retailer": [...], "Query": [...], "Topic": [...]}],
   "l3_commercial_active_interests": N, "l3_commercial_dropped_interests": M}
sorted by confidence, as run_commercial_inference.py. Only the commercial interests whose commercial_score is at least
--min_commercial_score (default medium: medium or high, as evaluate_behavior_retrieval.py and the GRPO L3 reward) are
kept; "any" keeps every commercial interest whatever its score.

  python commercial_profiles.py --checkpoint <profile model ckpt> --input users.jsonl --output_file commercial.jsonl \
      [--min_commercial_score medium]
"""
import argparse
from datetime import date
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
import layer3  # noqa: E402
import run_commercial_inference as rci  # noqa: E402
from task import UserProfile  # noqa: E402
from utils import build_grid, build_prompt_ids, build_windows, dumps, load_users, read_rows  # noqa: E402


COMMERCIAL_SCORE_RANK = {"low": 1, "medium": 2, "high": 3}


def score_kept(interest: dict, min_commercial_score: str) -> bool:
    """True when the commercial_score ("low" / "medium" / "high") is at least min_commercial_score ("any": always)."""
    if min_commercial_score == "any":
        return True
    score = interest.get("commercial_score")
    rank = COMMERCIAL_SCORE_RANK.get(score.strip().casefold(), 0) if isinstance(score, str) else 0
    return rank >= COMMERCIAL_SCORE_RANK[min_commercial_score]


def named_commercial_interests(record: dict, min_commercial_score: str = "medium") -> list[dict]:
    """rci.commercial_interests with each interest's name, keeping those that pass min_commercial_score: both keep the
    commercial interests in record order."""
    raw = [i for i in record.get("interests", []) if i.get("commercial") is True]
    return [{"Interest": i.get("interest_name", ""), **interest}
            for i, interest in zip(raw, rci.commercial_interests(record)) if score_kept(i, min_commercial_score)]


def commercial_truncation(user_id: str, record: dict, encode) -> tuple[int, int]:
    """(active interests sent to L3 commercial, interests dropped for PROMPT_BUDGET) for one user.

    Replays layer3.COMMERCIAL.request on layer3_postprocessing (which keeps all output-gated interests, their topics
    and evidence in confidence order), matching layer3.run's exact prompt-budget truncation.
    """
    interests = layer3.active_interests(record)
    if not interests:
        return 0, 0
    profile = UserProfile(user_id, record, record.get("date", ""))
    dropped = 0
    for start, end in layer3.chunk_bounds(len(interests), layer3.MAX_COMMERCIAL_INTERESTS):
        chunk = interests[start:end]
        item = layer3.COMMERCIAL.request(
            profile, lambda k, c=chunk: layer3.COMMERCIAL.payload(c[:k]), len(chunk), encode)
        dropped += len(chunk) if item is None else item["dropped"]
    return len(interests), dropped


def parse_args() -> argparse.Namespace:
    """rci.parse_args plus --min_commercial_score (taken off the command line before rci parses it)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--min_commercial_score", choices=["any", *COMMERCIAL_SCORE_RANK], default="medium",
                        help="Lowest commercial_score of a kept commercial interest (any = no score filter)")
    own, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    args = rci.parse_args()
    args.min_commercial_score = own.min_commercial_score
    return args


def main() -> None:
    """rci.main, writing named_commercial_interests."""
    args = parse_args()
    users = load_users(read_rows(args.input, args.hf_split))
    all_dates = [b["date"] for behaviors in users.values() for b in behaviors]
    grid = build_grid(args.grid_start_date or date.fromisoformat(min(all_dates)), date.fromisoformat(max(all_dates)),
                      args.window_days)
    dates = [end.strftime("%Y%m%d") for _, end in grid]
    user_ids = list(users)[:args.max_users or None]
    windows = build_windows({user_id: users[user_id] for user_id in user_ids}, grid, args.window_days)
    print(f"{len(user_ids)} users, {len(grid)} windows ({dates[0]}..{dates[-1]}), {len(windows)} active user-windows",
          flush=True)

    if args.tmp_dir:
        args.tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="e2e_ads_commercial_", dir=args.tmp_dir))
    print(f"Intermediate state in {tmp_dir} (deleted at the end)", flush=True)
    try:
        final = rci.run_engines(args, windows, user_ids, dates, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    from tqdm import tqdm
    from transformers import AutoProcessor

    tokenizer = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True).tokenizer

    def encode(content: str) -> list[int]:
        return build_prompt_ids(tokenizer, [{"role": "user", "content": content}])

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    total = dropped_score = total_active = total_dropped = truncated_users = 0
    with args.output_file.open("w", encoding="utf-8") as out:
        for user_id in tqdm(user_ids, desc="Writing commercial profiles", unit="user", dynamic_ncols=True):
            record = final.get(user_id, {})
            interests = named_commercial_interests(record, args.min_commercial_score)
            n_active, n_dropped = commercial_truncation(user_id, record, encode)
            total += len(interests)
            dropped_score += len(rci.commercial_interests(record)) - len(interests)
            total_active += n_active
            total_dropped += n_dropped
            truncated_users += int(n_dropped > 0)
            out.write(dumps({
                "user_id": user_id,
                "interests": interests,
                "l3_commercial_active_interests": n_active,
                "l3_commercial_dropped_interests": n_dropped,
            }) + "\n")
    user_trunc_ratio = truncated_users / max(len(user_ids), 1)
    int_trunc_ratio = total_dropped / max(total_active, 1)
    print(f"Saved {args.output_file}: {len(user_ids)} users, {total} commercial interests "
          f"({total / max(len(user_ids), 1):.2f} per user; {dropped_score} commercial interests below "
          f"commercial_score {args.min_commercial_score} dropped); "
          f"L3 commercial truncation: {truncated_users}/{len(user_ids)} users ({user_trunc_ratio:.2%}), "
          f"{total_dropped}/{total_active} active interests ({int_trunc_ratio:.2%})", flush=True)


if __name__ == "__main__":
    main()
