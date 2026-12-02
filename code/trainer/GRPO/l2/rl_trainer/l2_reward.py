"""Layer-2 GRPO reward: the single definition, used by verl_reward.py and offline checks.

0/1 Gate (strictly the 3 core rule groups; any violation yields reward = 0.0):
  1. Format       Valid V3 Layer-2 JSON ({"decisions": [...]}), exact keys & non-empty strings per action, not cut at
                  max_tokens (finish_reason != "length").
  2. Coverage     Every input delta interest decided exactly once; delta_interest_name and snapshot_interest_name
                  copied exactly from the input (no unknown, missing, or duplicate delta decisions).
  3. Consistency  Single merge into a same-name snapshot keeps that name (same_name_merge_renamed); multiple merges
                  into one snapshot may use a shared global name, and must all agree on the same merged_interest_name
                  (conflicting_merged_names); final profile has no duplicate names (add_name_matches_snapshot,
                  result_name_collides_snapshot, duplicate_result_name).

Language and naming-style rules (umbrella names, token limits, concept joiners, Title Case) are intentionally omitted
from this gate.

Continuous score hook:
  Once an answer passes the 0/1 gate, L2Reward.score_content(payload, output, extra_info) computes the reward in [0, 1]
  plus any optional diagnostic metrics. By default (gate-only mode), it returns (1.0, {}); override or replace
  score_content when adding GT-alignment or embedding-based rewards.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

INFERENCE_DIR = Path(__file__).resolve().parents[4] / "inference"
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

import user_profile_rules  # noqa: E402
from utils import layer2_keys_valid, parse_json_object  # noqa: E402

INVALID_REWARD = 0.0
DIAGNOSTIC_SIGNALS = (
    "n_snapshot",
    "n_delta",
    "n_merge",
    "n_add",
    "merge_ratio",
    "n_after",
    "n_multi_merge_groups",
    "has_conflicting_names",
    "has_overlap_on_add",
)


def _norm_topic(text: str) -> str:
    return (text or "").strip().lower()


def input_payload(content: str) -> dict:
    """Parse the {"snapshot": [...], "delta": [...]} payload from a Layer-2 user prompt."""
    stage, payload = user_profile_rules.read_input([{"role": "user", "content": content}])
    if stage != "layer2" or not isinstance(payload, dict) or "snapshot" not in payload or "delta" not in payload:
        raise ValueError("Expected a Layer-2 prompt containing snapshot and delta")
    return payload


def check_gate(payload: dict, text: str, finish_reason: str | None = None) -> tuple[dict, dict | None]:
    """Run strictly the 3 Layer-2 gate rule groups (Format, Coverage, Consistency) on one model output."""
    output = parse_json_object(text)
    json_valid = output is not None and layer2_keys_valid(output)
    violations: set[str] = set()
    if finish_reason == "length":
        violations.add("truncated")
    if not json_valid:
        violations.add("invalid_json")
        return {"json_valid": False, "rule_pass": False, "violations": sorted(violations)}, None

    snapshot_items = user_profile_rules.dicts(payload.get("snapshot"))
    delta_items = user_profile_rules.dicts(payload.get("delta"))
    delta_names = [interest.get("interest_name") for interest in delta_items]
    snapshot_names = [interest.get("interest_name") for interest in snapshot_items]
    snapshot_normalized = {user_profile_rules.normalize_name(name) for name in snapshot_names}

    if set(output) != {"decisions"}:
        violations.add("invalid_top_level")
    decisions = output.get("decisions")
    if not isinstance(decisions, list):
        violations.add("unexpected_keys")
        return {"json_valid": False, "rule_pass": False, "violations": sorted(violations)}, None
    if delta_names and not decisions:
        violations.add("empty_decisions")

    decision_count_by_delta: Counter[str] = Counter()
    merged_names_by_snapshot: dict[str, set[str]] = defaultdict(set)
    merged_raw_names_by_snapshot: dict[str, set[str]] = defaultdict(set)
    merges_by_snapshot: dict[str, list[tuple[str, str]]] = defaultdict(list)
    added_names: list[str] = []

    for decision in decisions:
        action = decision.get("action") if isinstance(decision, dict) else None
        if not isinstance(action, str) or action not in user_profile_rules.L2_DECISION_KEYS:
            violations.add("unexpected_keys")
            continue
        expected_keys = user_profile_rules.L2_DECISION_KEYS[action]
        if set(decision) != expected_keys:
            violations.add("unexpected_keys")
        if not all(user_profile_rules.has_text(decision.get(key)) for key in expected_keys):
            violations.add("empty_text")

        delta_name = decision.get("delta_interest_name")
        if isinstance(delta_name, str):
            decision_count_by_delta[delta_name] += 1
        if delta_name not in delta_names:
            violations.add("unknown_delta_name")

        if action == "merge":
            raw_merged_name = decision.get("merged_interest_name")
            result_name = user_profile_rules.normalize_name(raw_merged_name)
            if not result_name:
                violations.add("empty_text")
            snapshot_name = decision.get("snapshot_interest_name")
            if snapshot_name not in snapshot_names:
                violations.add("unknown_snapshot_name")
            norm_snapshot = user_profile_rules.normalize_name(snapshot_name)
            merged_names_by_snapshot[norm_snapshot].add(result_name)
            if isinstance(raw_merged_name, str):
                merged_raw_names_by_snapshot[norm_snapshot].add(raw_merged_name.strip())
            if norm_snapshot:
                merges_by_snapshot[norm_snapshot].append(
                    (user_profile_rules.normalize_name(delta_name), result_name)
                )
        else:
            result_name = user_profile_rules.normalize_name(delta_name)
            if result_name in snapshot_normalized:
                violations.add("add_name_matches_snapshot")
            added_names.append(result_name)

    if any(decision_count_by_delta[name] == 0 for name in delta_names):
        violations.add("delta_not_covered")
    if any(count > 1 for count in decision_count_by_delta.values()):
        violations.add("delta_decided_twice")

    for norm_snapshot, entries in merges_by_snapshot.items():
        if len(entries) == 1:
            norm_delta, result_name = entries[0]
            if norm_delta == norm_snapshot != result_name:
                violations.add("same_name_merge_renamed")
        elif len(merged_raw_names_by_snapshot[norm_snapshot]) > 1:
            violations.add("conflicting_merged_names")

    result_names = [name for names in merged_names_by_snapshot.values() for name in names] + added_names
    untouched_snapshot_names = snapshot_normalized - set(merged_names_by_snapshot)
    if any(name in untouched_snapshot_names for name in result_names):
        violations.add("result_name_collides_snapshot")
    if len(set(result_names)) < len(result_names):
        violations.add("duplicate_result_name")

    return {
        "json_valid": True,
        "rule_pass": not violations,
        "violations": sorted(violations),
    }, output


def decision_diagnostics(payload: dict, output: dict | None, violations: list[str]) -> dict[str, float]:
    """Diagnostic merge/add/consistency metrics computed for every rollout."""
    snapshot_items = user_profile_rules.dicts(payload.get("snapshot"))
    delta_items = user_profile_rules.dicts(payload.get("delta"))
    n_snapshot = len(snapshot_items)
    n_delta = len(delta_items)
    decisions = (output or {}).get("decisions", []) if output is not None else []
    n_merge = sum(1 for d in decisions if isinstance(d, dict) and d.get("action") == "merge")
    n_add = sum(1 for d in decisions if isinstance(d, dict) and d.get("action") == "add")
    n_decisions = n_merge + n_add

    merges_per_snap: Counter[str] = Counter()
    for d in decisions:
        if isinstance(d, dict) and d.get("action") == "merge":
            ns = user_profile_rules.normalize_name(d.get("snapshot_interest_name"))
            if ns:
                merges_per_snap[ns] += 1
    n_multi_merge_groups = sum(1 for count in merges_per_snap.values() if count > 1)

    delta_topics = {
        _norm_topic(i.get("interest_name", "")): {_norm_topic(t) for t in (i.get("topics") or []) if isinstance(t, str)}
        for i in delta_items
    }
    snap_topics = [
        (_norm_topic(i.get("interest_name", "")), {_norm_topic(t) for t in (i.get("topics") or []) if isinstance(t, str)})
        for i in snapshot_items
    ]
    has_overlap_on_add = False
    for d in decisions:
        if not isinstance(d, dict) or d.get("action") != "add":
            continue
        dn = _norm_topic(d.get("delta_interest_name", ""))
        d_tps = delta_topics.get(dn, set())
        if any(sn == dn or (d_tps & s_tps) for sn, s_tps in snap_topics):
            has_overlap_on_add = True
            break

    return {
        "n_snapshot": float(n_snapshot),
        "n_delta": float(n_delta),
        "n_merge": float(n_merge),
        "n_add": float(n_add),
        "merge_ratio": float(n_merge / n_decisions) if n_decisions else 0.0,
        "n_after": float(n_snapshot + n_add if output is not None else n_snapshot),
        "n_multi_merge_groups": float(n_multi_merge_groups),
        "has_conflicting_names": float("conflicting_merged_names" in violations),
        "has_overlap_on_add": float(has_overlap_on_add),
    }


class L2Reward:
    """Layer-2 GRPO reward: 3-rule 0/1 gate + pluggable score_content hook."""

    def score_content(
        self,
        payload: dict,
        output: dict,
        extra_info: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Continuous score in [0, 1] for an answer that passed the 0/1 gate.

        Default (gate-only): returns (1.0, {}). Override this method when plugging in GT-alignment or
        embedding-based merge/naming rewards.
        """
        return 1.0, {}

    def __call__(
        self,
        content: str,
        text: str,
        finish_reason: str | None = None,
        extra_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = input_payload(content)
        rules, output = check_gate(payload, text, finish_reason)
        diagnostics = decision_diagnostics(payload, output, rules["violations"])
        extra_metrics: dict[str, float] = {}
        if rules["rule_pass"] and output is not None:
            reward, extra_metrics = self.score_content(payload, output, extra_info)
        else:
            reward = INVALID_REWARD
        return {
            "reward": float(reward),
            "json_valid": bool(rules["json_valid"]),
            "rule_pass": bool(rules["rule_pass"]),
            "violations": rules["violations"],
            "output": output,
            **diagnostics,
            **extra_metrics,
        }
