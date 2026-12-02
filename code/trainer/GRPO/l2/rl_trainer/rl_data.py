"""The Layer-2 RL data shared by prepare_data.py (GRPO training data).

RL_User_Profile_Layer2_inferred of yufan/user_profile_dataset: Parquet shards built by
code/trainer/GRPO/l2/data_prepare/prepare_l2_data.py in two splits with disjoint users: train_1w and test_1w.
Each row holds one user's Layer-2 merge prompt and its projected W-1 prev_snapshot, W0 delta, and W+1 future_behaviors:
    {"user_id", "language", "date", "prompt", "prompt_tokens", "prev_snapshot", "delta", "future_behaviors"}
"""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile

GRPO_DIR = Path(__file__).resolve().parents[2]
UU_LLM = GRPO_DIR.parents[2]
for _path in (str(UU_LLM / "code" / "inference"), str(GRPO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from l1.rl_data import DEFAULT_CHECKPOINT, HF_REPO, hf_token, row_key  # noqa: E402

HF_CONFIG_NAME = "RL_User_Profile_Layer2_inferred"
HF_SUBDIR = "RL_User_Profile_Layer2_inferred"
SPLITS = ("train_1w", "test_1w")
COLUMNS = ["user_id", "language", "date", "prompt", "prompt_tokens", "prev_snapshot", "delta", "future_behaviors"]
OPTIONAL_COLUMNS = ["ref_decisions"]


def normalize_ref_decisions(raw) -> list[dict]:
    """Normalize per-delta reference decisions to [{delta_interest_name, action, snapshot_interest_name}]."""
    out = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        delta_name = item.get("delta_interest_name")
        action = item.get("action")
        if not isinstance(delta_name, str) or action not in ("merge", "add"):
            continue
        snap_name = item.get("snapshot_interest_name") if action == "merge" else ""
        out.append({
            "delta_interest_name": delta_name,
            "action": action,
            "snapshot_interest_name": snap_name if isinstance(snap_name, str) else "",
        })
    return out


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


def download_rl_data(directory: Path, split: str) -> list[Path]:
    """Download the Parquet shards of one RL_User_Profile_Layer2_inferred split (train_1w or test_1w)."""
    from huggingface_hub import snapshot_download

    print(f"Downloading {HF_REPO}/{HF_SUBDIR}/{split}-*.parquet to a temporary directory", flush=True)
    snapshot_download(
        HF_REPO,
        repo_type="dataset",
        allow_patterns=[f"{HF_SUBDIR}/{split}-*.parquet"],
        local_dir=str(directory),
        token=hf_token(),
    )
    paths = sorted((directory / HF_SUBDIR).glob(f"{split}-*.parquet"))
    if not paths:
        raise SystemExit(f"No {HF_SUBDIR}/{split}-*.parquet downloaded from {HF_REPO}")
    return paths


@contextmanager
def rl_data_files(data_dir: Path | None, split: str):
    """Local <split>-*.parquet or <split>.jsonl under data_dir, else downloaded to a temporary directory."""
    if data_dir is not None:
        paths = sorted(data_dir.glob(f"{split}-*.parquet")) or sorted(data_dir.glob(f"{split}.jsonl"))
        if not paths:
            raise SystemExit(f"No {split}-*.parquet or {split}.jsonl under {data_dir}")
        yield paths
    else:
        with tempfile.TemporaryDirectory(prefix=f"l2_rl_{split}_") as directory:
            yield download_rl_data(Path(directory), split)


def load_source_rows(paths: list[Path]) -> list[dict]:
    """Read all rows from Parquet shards or JSONL files."""
    if paths[0].suffix == ".jsonl":
        rows = []
        for path in paths:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows
    import pyarrow.parquet as pq

    rows = []
    for path in paths:
        schema_names = set(pq.read_schema(path).names)
        cols = COLUMNS + [col for col in OPTIONAL_COLUMNS if col in schema_names]
        rows.extend(pq.read_table(path, columns=cols).to_pylist())
    return rows


__all__ = [
    "COLUMNS",
    "DEFAULT_CHECKPOINT",
    "HF_CONFIG_NAME",
    "HF_REPO",
    "HF_SUBDIR",
    "OPTIONAL_COLUMNS",
    "SPLITS",
    "hf_token",
    "load_source_rows",
    "normalize_interests",
    "normalize_ref_decisions",
    "rl_data_files",
    "row_key",
]
