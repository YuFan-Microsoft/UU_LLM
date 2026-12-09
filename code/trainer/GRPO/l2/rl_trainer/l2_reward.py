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
  4. Name limit   When a tokenizer is provided, any newly-written merged_interest_name (not reusing the input
                  snapshot_interest_name or delta_interest_name verbatim) must have at most 10 / 12 generation tokens
                  (no special tokens) for English / other languages.

Language and other naming-style rules (umbrella names, concept joiners, Title Case) are intentionally omitted from this
gate.

Continuous score hook:
  Once an answer passes the 0/1 gate, L2Reward.score_content(payload, output, extra_info) computes the reward in [0, 1]
  plus any optional diagnostic metrics.
  - When extra_info["ref_decisions"] is present and non-empty (fixed SFT reference labels in HF), score_content returns
    merge_match_rate * add_match_rate (or whichever is present when only one action type appears in ref_decisions): an
    "add" matches "add", and a "merge" matches "merge" into the same normalized snapshot_interest_name
    (merged_interest_name / actual_activity wording stay free under the 3-rule gate).
  - When ref_decisions is absent or empty (gate-only mode), it falls back to returning (1.0, {}).
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

INFERENCE_DIR = Path(__file__).resolve().parents[4] / "inference"
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

import user_profile_rules  # noqa: E402
from utils import layer2_keys_valid, parse_json_object  # noqa: E402

INVALID_REWARD = 0.0
# Merged interest_name token limits: 10 for English, 12 for any other language (slightly looser than L1's 6 / 10
# single-week interest_name limits so cross-week merges can summarize related interests without allowing bloated lists).
MAX_MERGED_NAME_TOKENS_EN = 10
MAX_MERGED_NAME_TOKENS_OTHER = 12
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
# Reference-decision match diagnostics; None when gate fails or no ref_decisions are provided.
REF_MATCH_SIGNALS = (
    "decision_match_rate",
    "action_match_rate",
    "merge_match_rate",
    "add_match_rate",
)


def _norm_topic(text: str) -> str:
    return (text or "").strip().lower()


def input_payload(content: str) -> dict:
    """Parse the {"snapshot": [...], "delta": [...]} payload from a Layer-2 user prompt."""
    stage, payload = user_profile_rules.read_input([{"role": "user", "content": content}])
    if stage != "layer2" or not isinstance(payload, dict) or "snapshot" not in payload or "delta" not in payload:
        raise ValueError("Expected a Layer-2 prompt containing snapshot and delta")
    return payload


def check_gate(
    payload: dict,
    text: str,
    finish_reason: str | None = None,
    tokenizer: "PreTrainedTokenizerBase | None" = None,
    language: str | None = None,
) -> tuple[dict, dict | None]:
    """Run the Layer-2 gate rules (Format, Coverage, Consistency, and optional merged_interest_name token limit)."""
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
    name_limit = (
        MAX_MERGED_NAME_TOKENS_EN
        if isinstance(language, str) and language.strip().lower() == "en"
        else MAX_MERGED_NAME_TOKENS_OTHER
    )
    input_names = {
        name.strip().casefold() for name in (*snapshot_names, *delta_names) if isinstance(name, str)
    }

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
            if tokenizer is not None and isinstance(raw_merged_name, str) and result_name:
                if (
                    raw_merged_name.strip().casefold() not in input_names
                    and len(tokenizer.encode(raw_merged_name.strip(), add_special_tokens=False)) > name_limit
                ):
                    violations.add("merged_interest_name_too_long")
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


def score_ref_match(output: dict, ref_decisions: list[dict]) -> tuple[float, dict[str, float | None]]:
    """Product merge_match_rate * add_match_rate against reference (action, snapshot_interest_name) labels.

    Each ref item has {"delta_interest_name", "action", "snapshot_interest_name"} where snapshot_interest_name is ""
    for "add". Matches "add" <-> "add", and "merge" <-> "merge" into the same normalized snapshot_interest_name.
    """
    pred_exact: dict[str, tuple[str, str]] = {}
    pred_norm: dict[str, tuple[str, str]] = {}
    for decision in output.get("decisions", []):
        if not isinstance(decision, dict):
            continue
        delta_name = decision.get("delta_interest_name")
        action = decision.get("action")
        if not isinstance(delta_name, str) or not isinstance(action, str):
            continue
        norm_snap = (
            user_profile_rules.normalize_name(decision.get("snapshot_interest_name"))
            if action == "merge"
            else ""
        )
        entry = (action, norm_snap)
        pred_exact[delta_name] = entry
        pred_norm[user_profile_rules.normalize_name(delta_name)] = entry

    n_total = n_exact = n_action = 0
    n_ref_merge = n_merge_ok = 0
    n_ref_add = n_add_ok = 0
    for ref in ref_decisions:
        if not isinstance(ref, dict):
            continue
        ref_delta = ref.get("delta_interest_name")
        ref_action = ref.get("action")
        if not isinstance(ref_delta, str) or ref_action not in ("merge", "add"):
            continue
        ref_snap = (
            user_profile_rules.normalize_name(ref.get("snapshot_interest_name"))
            if ref_action == "merge"
            else ""
        )
        pred = pred_exact.get(ref_delta)
        if pred is None:
            norm_ref_delta = user_profile_rules.normalize_name(ref_delta)
            pred = pred_norm.get(norm_ref_delta) if norm_ref_delta else None
        n_total += 1
        action_ok = pred is not None and pred[0] == ref_action
        exact_ok = action_ok and (ref_action == "add" or pred[1] == ref_snap)
        if action_ok:
            n_action += 1
        if exact_ok:
            n_exact += 1
        if ref_action == "merge":
            n_ref_merge += 1
            if exact_ok:
                n_merge_ok += 1
        else:
            n_ref_add += 1
            if exact_ok:
                n_add_ok += 1

    if n_total == 0:
        return 1.0, {name: None for name in REF_MATCH_SIGNALS}

    decision_match_rate = float(n_exact / n_total)
    merge_match_rate = float(n_merge_ok / n_ref_merge) if n_ref_merge else None
    add_match_rate = float(n_add_ok / n_ref_add) if n_ref_add else None
    if merge_match_rate is not None and add_match_rate is not None:
        score = float(merge_match_rate * add_match_rate)
    else:
        score = float(merge_match_rate if merge_match_rate is not None else add_match_rate)
    return score, {
        "decision_match_rate": decision_match_rate,
        "action_match_rate": float(n_action / n_total),
        "merge_match_rate": merge_match_rate,
        "add_match_rate": add_match_rate,
    }


class L2Reward:
    """Layer-2 GRPO reward: 0/1 gate + pluggable score_content hook."""

    def __init__(self, gate_only: bool = False, tokenizer: "PreTrainedTokenizerBase | None" = None):
        self.gate_only = bool(gate_only)
        self.tokenizer = tokenizer

    def score_content(
        self,
        payload: dict,
        output: dict,
        extra_info: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, float | None]]:
        """Continuous score in [0, 1] for an answer that passed the 0/1 gate.

        Uses per-delta match rate against extra_info["ref_decisions"] unless gate_only=True or ref_decisions is empty.
        """
        if self.gate_only:
            return 1.0, {}
        raw_ref = (extra_info or {}).get("ref_decisions")
        ref_decisions = list(raw_ref) if raw_ref is not None else []
        if not ref_decisions:
            return 1.0, {}
        return score_ref_match(output, ref_decisions)

    def __call__(
        self,
        content: str,
        text: str,
        finish_reason: str | None = None,
        extra_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = input_payload(content)
        language = (extra_info or {}).get("language")
        rules, output = check_gate(payload, text, finish_reason, tokenizer=self.tokenizer, language=language)
        diagnostics = decision_diagnostics(payload, output, rules["violations"])
        extra_metrics: dict[str, float | None] = {name: None for name in REF_MATCH_SIGNALS}
        if rules["rule_pass"] and output is not None:
            reward, scored_metrics = self.score_content(payload, output, extra_info)
            extra_metrics.update(scored_metrics)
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
