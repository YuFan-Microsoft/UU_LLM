"""verl entry point of the Layer-2 reward: reward.custom_reward_function.path=<this file>, name=compute_score.

verl calls compute_score once per answer in the reward loop workers (Ray actors, CPU only).
The reward itself is l2_reward.L2Reward; this file forwards what verl passes:
    solution_str              the decoded answer
    ground_truth              optional ground truth (reserved for future continuous L2 rewards)
    extra_info["content"]     the Layer-2 user message (needed by the 3-rule gate)
"""

from copy import deepcopy
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

GRPO_DIR = Path(__file__).resolve().parents[2]
if str(GRPO_DIR) not in sys.path:
    sys.path.insert(0, str(GRPO_DIR))

from l2.rl_trainer.l2_reward import L2Reward  # noqa: E402

_lock = threading.Lock()
_state: dict = {"reward_fn": None, "gate_only": None, "tokenizer": None}


def reward_fn(gate_only: bool = False, tokenizer: "PreTrainedTokenizerBase | None" = None) -> L2Reward:
    if (
        _state["reward_fn"] is None
        or _state["gate_only"] != bool(gate_only)
        or _state["tokenizer"] is not tokenizer
    ):
        local_tokenizer = deepcopy(tokenizer) if tokenizer is not None else None
        _state["reward_fn"] = L2Reward(gate_only=gate_only, tokenizer=local_tokenizer)
        _state["gate_only"] = bool(gate_only)
        _state["tokenizer"] = tokenizer
    return _state["reward_fn"]


def compute_score(
    data_source,
    solution_str: str,
    ground_truth=None,
    extra_info: dict | None = None,
    tokenizer: "PreTrainedTokenizerBase | None" = None,
    gate_only: bool = False,
    **kwargs,
) -> dict:
    """Return {"score": reward, ...} with only the core scalar metrics logged to W&B."""
    info = extra_info or {}
    with _lock:
        scorer = reward_fn(gate_only=gate_only, tokenizer=tokenizer)
        result = scorer(info["content"], solution_str, finish_reason=None, extra_info=info)
    return {
        "score": float(result["reward"]),
        "rule_pass": float(result["rule_pass"]),
        "merge_ratio": float(result["merge_ratio"]),
        "merge_match_rate": None if result["merge_match_rate"] is None else float(result["merge_match_rate"]),
        "add_match_rate": None if result["add_match_rate"] is None else float(result["add_match_rate"]),
    }
