"""verl entry point for joint Layer-1 + Layer-2 GRPO reward: dispatches by data_source.

Routes each rollout to its own task reward without modifying l1/ or l2/:
    user_profile_l1  ->  l1/verl_reward.py           (L1 rules + past_assignment & future_retrieval)
    user_profile_l2  ->  l2/rl_trainer/verl_reward.py (3-rule gate + fixed SFT ref-decision match rate)

GRPO normalizes advantages per prompt (across rollout.n answers of the same prompt), so the two tasks' reward scales
never interfere with each other. Every answer returns the same minimal union of core W&B metric keys (None for the
other task's signals so verl can stack them and average only non-None values).
"""

from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

GRPO_DIR = Path(__file__).resolve().parents[2]
if str(GRPO_DIR) not in sys.path:
    sys.path.insert(0, str(GRPO_DIR))

from l1 import verl_reward as l1_verl_reward  # noqa: E402
from l1.l1_reward import DEFAULT_EMBEDDING_MODEL  # noqa: E402
from l2.rl_trainer import verl_reward as l2_verl_reward  # noqa: E402

L1_SOURCE = "user_profile_l1"
L2_SOURCE = "user_profile_l2"

# Minimal W&B core metrics across both tasks (shared + L1 core + L2 core).
JOINT_METRIC_KEYS = (
    "rule_pass",
    "past_assignment",
    "future_retrieval",
    "n_interests",
    "merge_ratio",
    "merge_match_rate",
    "add_match_rate",
)


def compute_score(
    data_source,
    solution_str: str,
    ground_truth,
    extra_info: dict,
    pool_file: str,
    tokenizer: "PreTrainedTokenizerBase",
    embedding_url: str | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_batch_size: int = 256,
    l2_gate_only: bool = False,
    **kwargs,
) -> dict:
    """Dispatch by data_source and return {"score": float, ...} over the minimal joint metric keys."""
    if data_source == L1_SOURCE:
        result = l1_verl_reward.compute_score(
            data_source,
            solution_str,
            ground_truth,
            extra_info,
            pool_file=pool_file,
            tokenizer=tokenizer,
            embedding_url=embedding_url,
            embedding_model=embedding_model,
            embedding_batch_size=embedding_batch_size,
        )
    elif data_source == L2_SOURCE:
        result = l2_verl_reward.compute_score(
            data_source,
            solution_str,
            ground_truth,
            extra_info=extra_info,
            tokenizer=tokenizer,
            gate_only=l2_gate_only,
        )
    else:
        raise ValueError(f"Unknown data_source {data_source!r}: expected {L1_SOURCE!r} or {L2_SOURCE!r}")
    return {"score": float(result["score"]), **{key: result.get(key) for key in JOINT_METRIC_KEYS}}
