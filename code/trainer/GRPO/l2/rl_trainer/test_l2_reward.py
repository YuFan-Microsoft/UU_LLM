"""CPU logic tests for Layer-2 GRPO reward, verl wrapper, and data preparation (no PyTorch or GPUs required)."""

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
GRPO_DIR = HERE.parents[1]
UU_LLM = GRPO_DIR.parents[2]
for _path in (str(UU_LLM / "code" / "inference"), str(GRPO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from l2.rl_trainer import generate_ref_labels, l2_reward, prepare_data, verl_reward  # noqa: E402
import layer2  # noqa: E402


def make_prompt(snapshot: list[dict], delta: list[dict]) -> str:
    def wrap(items):
        return [
            {
                "interest_name": item["interest_name"],
                "actual_activity": item.get("actual_activity", "Activity"),
                "topics": [{"topic": t} for t in item.get("topics", ["t1"])],
            }
            for item in items
        ]

    return layer2.build_message(wrap(snapshot), wrap(delta))


def merge_dec(delta_name: str, snap_name: str, merged_name: str, act: str = "Merged activity") -> dict:
    return {
        "action": "merge",
        "delta_interest_name": delta_name,
        "snapshot_interest_name": snap_name,
        "merged_interest_name": merged_name,
        "merged_actual_activity": act,
    }


def add_dec(delta_name: str, act: str = "Added activity") -> dict:
    return {
        "action": "add",
        "delta_interest_name": delta_name,
        "actual_activity": act,
    }


class TestL2GateRules(unittest.TestCase):
    def setUp(self):
        self.scorer = l2_reward.L2Reward()

    def test_rule1_format_and_truncation(self):
        prompt = make_prompt([{"interest_name": "Music"}], [{"interest_name": "Sports"}])
        # Invalid JSON
        res = self.scorer(prompt, "not json")
        self.assertEqual(res["reward"], 0.0)
        self.assertFalse(res["json_valid"])
        self.assertIn("invalid_json", res["violations"])

        # Missing required key
        res = self.scorer(prompt, json.dumps({"decisions": [{"action": "add", "delta_interest_name": "Sports"}]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertFalse(res["json_valid"])

        # Empty string field
        res = self.scorer(prompt, json.dumps({"decisions": [add_dec("Sports", act="   ")]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("empty_text", res["violations"])

        # Punctuation-only merged_interest_name
        res = self.scorer(prompt, json.dumps({"decisions": [merge_dec("Sports", "Music", "...")]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("empty_text", res["violations"])

        # V1 optional temporal key is rejected under strict V3 JSON schema
        res = self.scorer(prompt, json.dumps({"decisions": [{**add_dec("Sports"), "temporal": "ShortTerm"}]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertFalse(res["json_valid"])
        self.assertIn("invalid_json", res["violations"])

        # Truncated even if JSON happens to parse
        res = self.scorer(prompt, json.dumps({"decisions": [add_dec("Sports")]}), finish_reason="length")
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("truncated", res["violations"])

    def test_rule2_coverage(self):
        prompt = make_prompt(
            [{"interest_name": "Music"}],
            [{"interest_name": "Sports"}, {"interest_name": "Travel"}],
        )
        # Missing delta
        res = self.scorer(prompt, json.dumps({"decisions": [add_dec("Sports")]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("delta_not_covered", res["violations"])

        # Duplicate delta
        res = self.scorer(prompt, json.dumps({"decisions": [add_dec("Sports"), add_dec("Sports"), add_dec("Travel")]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("delta_decided_twice", res["violations"])

        # Unknown delta / unknown snapshot
        res = self.scorer(prompt, json.dumps({"decisions": [
            merge_dec("Sports", "NoSuchSnap", "Sports"),
            add_dec("WrongDelta"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("unknown_snapshot_name", res["violations"])
        self.assertIn("unknown_delta_name", res["violations"])
        self.assertIn("delta_not_covered", res["violations"])

    def test_rule3_consistency_single_and_multi_merge(self):
        # 1-to-1 same-name merge renamed -> fail
        prompt1 = make_prompt([{"interest_name": "Women's Fashion"}], [{"interest_name": "Women's Fashion"}])
        res = self.scorer(prompt1, json.dumps({"decisions": [
            merge_dec("Women's Fashion", "Women's Fashion", "Fashion Shopping"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("same_name_merge_renamed", res["violations"])

        # 1-to-1 same-name merge kept -> pass
        res = self.scorer(prompt1, json.dumps({"decisions": [
            merge_dec("Women's Fashion", "Women's Fashion", "Women's Fashion"),
        ]}))
        self.assertEqual(res["reward"], 1.0)
        self.assertTrue(res["rule_pass"])

        # Many-to-one with one same-name delta + shared global name -> pass (Case #78 style)
        prompt2 = make_prompt(
            [{"interest_name": "Women's Fashion"}],
            [{"interest_name": "Women's Fashion"}, {"interest_name": "Online Fashion Shopping"}],
        )
        res = self.scorer(prompt2, json.dumps({"decisions": [
            merge_dec("Women's Fashion", "Women's Fashion", "Fashion Shopping"),
            merge_dec("Online Fashion Shopping", "Women's Fashion", "Fashion Shopping"),
        ]}))
        self.assertEqual(res["reward"], 1.0)
        self.assertTrue(res["rule_pass"])
        self.assertEqual(res["n_multi_merge_groups"], 1.0)
        self.assertEqual(res["has_conflicting_names"], 0.0)

        # Many-to-one with conflicting merged names -> fail (Case #98 style)
        res = self.scorer(prompt2, json.dumps({"decisions": [
            merge_dec("Women's Fashion", "Women's Fashion", "Women's Fashion"),
            merge_dec("Online Fashion Shopping", "Women's Fashion", "Fashion Shopping"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("conflicting_merged_names", res["violations"])
        self.assertNotIn("same_name_merge_renamed", res["violations"])
        self.assertEqual(res["has_conflicting_names"], 1.0)

        # Many-to-one differing only in case/punctuation -> fail (must match exact trimmed string)
        res = self.scorer(prompt2, json.dumps({"decisions": [
            merge_dec("Women's Fashion", "Women's Fashion", "Fashion Shopping"),
            merge_dec("Online Fashion Shopping", "Women's Fashion", "fashion-shopping"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("conflicting_merged_names", res["violations"])
        self.assertEqual(res["has_conflicting_names"], 1.0)

    def test_rule3_name_collisions(self):
        prompt = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Music"}, {"interest_name": "Film News"}],
        )
        # add_name_matches_snapshot
        res = self.scorer(prompt, json.dumps({"decisions": [
            add_dec("Music"),
            merge_dec("Film News", "Movies", "Movies"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("add_name_matches_snapshot", res["violations"])

        # result_name_collides_snapshot
        prompt2 = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Rock"}],
        )
        res = self.scorer(prompt2, json.dumps({"decisions": [
            merge_dec("Rock", "Music", "Movies"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("result_name_collides_snapshot", res["violations"])

        # duplicate_result_name across two distinct snapshots
        prompt3 = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Rock"}, {"interest_name": "Film News"}],
        )
        res = self.scorer(prompt3, json.dumps({"decisions": [
            merge_dec("Rock", "Music", "Media"),
            merge_dec("Film News", "Movies", "Media"),
        ]}))
        self.assertEqual(res["reward"], 0.0)
        self.assertIn("duplicate_result_name", res["violations"])

    def test_rule4_intentionally_not_enforced(self):
        """Umbrella names, long names, concept joiners, non-Title-Case, and mixed languages must pass the 3-rule gate."""
        prompt = make_prompt(
            [{"interest_name": "电影", "actual_activity": "观看电影解说"}],
            [{"interest_name": "影视短剧", "actual_activity": "浏览短剧"}],
        )
        # Umbrella name + Chinese joiner + long name + English activity on Chinese input all pass gate
        for merged_name, act in (
            ("Miscellaneous", "Watches movies and short dramas"),
            ("电影与影视短剧以及更多其他超长内容合集分类", "观看电影与短剧"),
            ("movies and tv / short dramas", "watches movies"),
        ):
            res = self.scorer(prompt, json.dumps({"decisions": [
                merge_dec("影视短剧", "电影", merged_name, act=act),
            ]}))
            self.assertEqual(res["reward"], 1.0, f"Unexpected gate failure for {merged_name!r}: {res['violations']}")
            self.assertTrue(res["rule_pass"])

    def test_merged_interest_name_token_limits_and_reuse_exemption(self):
        import inspect

        class FakeTokenizer:
            def __init__(self, counts):
                self.counts = counts

            def encode(self, text, add_special_tokens=False):
                assert add_special_tokens is False
                return [0] * self.counts.get(text, 1)

        param = inspect.signature(verl_reward.compute_score).parameters.get("tokenizer")
        self.assertIsNotNone(param)
        self.assertIn(param.kind, (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))

        prompt_en = make_prompt([{"interest_name": "Music"}], [{"interest_name": "Rock"}])
        prompt_zh = make_prompt([{"interest_name": "电影"}], [{"interest_name": "影视短剧"}])

        # English: cap = 10 (passes at 10, fails at 11)
        tok = FakeTokenizer({"New Ten": 10, "New Eleven": 11, "十二个字的新名字": 12, "十三个字的新名字": 13})
        scorer = l2_reward.L2Reward(tokenizer=tok)
        ok_en = scorer(prompt_en, json.dumps({"decisions": [merge_dec("Rock", "Music", "New Ten")]}),
                       extra_info={"language": "en"})
        self.assertTrue(ok_en["rule_pass"])
        self.assertEqual(ok_en["reward"], 1.0)
        bad_en = scorer(prompt_en, json.dumps({"decisions": [merge_dec("Rock", "Music", "New Eleven")]}),
                        extra_info={"language": "en"})
        self.assertFalse(bad_en["rule_pass"])
        self.assertEqual(bad_en["reward"], 0.0)
        self.assertEqual(bad_en["violations"], ["merged_interest_name_too_long"])

        # Non-English (and missing language): cap = 12 (passes at 12, fails at 13)
        for lang in ("zh", None):
            ok_other = scorer(prompt_zh, json.dumps({"decisions": [merge_dec("影视短剧", "电影", "十二个字的新名字")]}),
                              extra_info={"language": lang})
            self.assertTrue(ok_other["rule_pass"])
            bad_other = scorer(prompt_zh, json.dumps({"decisions": [merge_dec("影视短剧", "电影", "十三个字的新名字")]}),
                               extra_info={"language": lang})
            self.assertFalse(bad_other["rule_pass"])
            self.assertEqual(bad_other["violations"], ["merged_interest_name_too_long"])

        # Reusing an already-long input snapshot or delta name verbatim is exempt
        long_snap = "Already Overlong Input Snapshot Name"
        long_delta = "Already Overlong Input Delta Name"
        prompt_long = make_prompt([{"interest_name": long_snap}], [{"interest_name": long_delta}])
        tok_long = FakeTokenizer({long_snap: 15, long_delta: 15, "Brand New Long Name": 11})
        scorer_long = l2_reward.L2Reward(tokenizer=tok_long)
        for reused in (long_snap, long_delta):
            res = scorer_long(prompt_long, json.dumps({"decisions": [merge_dec(long_delta, long_snap, reused)]}),
                              extra_info={"language": "en"})
            self.assertTrue(res["rule_pass"], f"Expected verbatim reuse of {reused!r} to pass: {res['violations']}")
        # Multi-merge reusing one delta's already-long input name across both decisions stays exempt
        prompt_multi = make_prompt(
            [{"interest_name": "ShortSnap"}],
            [{"interest_name": long_delta}, {"interest_name": "OtherDelta"}],
        )
        res_multi = scorer_long(
            prompt_multi,
            json.dumps({"decisions": [
                merge_dec(long_delta, "ShortSnap", long_delta),
                merge_dec("OtherDelta", "ShortSnap", long_delta),
            ]}),
            extra_info={"language": "en"},
        )
        self.assertTrue(res_multi["rule_pass"], f"Expected multi-merge reuse to pass: {res_multi['violations']}")

        rejected = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [merge_dec(long_delta, long_snap, "Brand New Long Name")]}),
            extra_info={"content": prompt_long, "language": "en"},
            tokenizer=tok_long,
        )
        self.assertEqual(rejected["score"], 0.0)
        self.assertEqual(rejected["rule_pass"], 0.0)

    def test_pluggable_content_score_hook(self):
        class CustomL2Reward(l2_reward.L2Reward):
            def score_content(self, payload, output, extra_info=None):
                return 0.42, {"custom_signal": 0.42}

        prompt = make_prompt([{"interest_name": "Music"}], [{"interest_name": "Sports"}])
        custom = CustomL2Reward()
        ok = custom(prompt, json.dumps({"decisions": [add_dec("Sports")]}))
        self.assertEqual(ok["reward"], 0.42)
        self.assertEqual(ok["custom_signal"], 0.42)
        bad = custom(prompt, "broken")
        self.assertEqual(bad["reward"], 0.0)

    def test_verl_reward_and_overlap_diagnostic(self):
        prompt = make_prompt(
            [{"interest_name": "Music", "topics": ["Rock", "Jazz"]}],
            [{"interest_name": "Concerts", "topics": ["Rock"]}],
        )
        ans = json.dumps({"decisions": [add_dec("Concerts")]})
        full = self.scorer(prompt, ans)
        self.assertEqual(full["has_overlap_on_add"], 1.0)
        self.assertEqual(full["n_add"], 1.0)
        self.assertEqual(full["n_merge"], 0.0)
        self.assertIsNone(full["decision_match_rate"])

        res = verl_reward.compute_score(
            "user_profile_l2",
            ans,
            ground_truth=[],
            extra_info={"content": prompt},
        )
        self.assertEqual(set(res), {"score", "rule_pass", "merge_ratio", "merge_match_rate", "add_match_rate"})
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["rule_pass"], 1.0)
        self.assertEqual(res["merge_ratio"], 0.0)
        self.assertIsNone(res["merge_match_rate"])
        self.assertIsNone(res["add_match_rate"])

    def test_ref_decision_match_reward(self):
        prompt = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Rock"}, {"interest_name": "Film News"}, {"interest_name": "Travel"}],
        )
        ref_decisions = [
            {"delta_interest_name": "Rock", "action": "merge", "snapshot_interest_name": "Music"},
            {"delta_interest_name": "Film News", "action": "merge", "snapshot_interest_name": "Movies"},
            {"delta_interest_name": "Travel", "action": "add", "snapshot_interest_name": ""},
        ]
        extra = {"content": prompt, "ref_decisions": ref_decisions}

        # Exact match on (action, snapshot) even with custom merged_interest_name wording -> 1.0
        full = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [
                merge_dec("Rock", "Music", "Rock Music"),
                merge_dec("Film News", "Movies", "Cinema & Film"),
                add_dec("Travel"),
            ]}),
            extra_info=extra,
        )
        self.assertEqual(full["score"], 1.0)
        self.assertEqual(full["merge_match_rate"], 1.0)
        self.assertEqual(full["add_match_rate"], 1.0)

        # All-add collapse: merge_match=0.0, add_match=1.0 -> product = 0.0 (no free floor for all-add)
        collapsed = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [add_dec("Rock"), add_dec("Film News"), add_dec("Travel")]}),
            extra_info=extra,
        )
        self.assertEqual(collapsed["score"], 0.0)
        self.assertEqual(collapsed["merge_ratio"], 0.0)
        self.assertEqual(collapsed["merge_match_rate"], 0.0)
        self.assertEqual(collapsed["add_match_rate"], 1.0)

        # Merging into the wrong snapshot gets action_match (in L2Reward) but NOT exact match in score:
        # merge_match=0.5, add_match=1.0 -> product = 0.5
        wrong_text = json.dumps({"decisions": [
            merge_dec("Rock", "Movies", "Movies & Rock"),
            merge_dec("Film News", "Movies", "Movies & Rock"),
            add_dec("Travel"),
        ]})
        wrong_target = verl_reward.compute_score("user_profile_l2", wrong_text, extra_info=extra)
        self.assertAlmostEqual(wrong_target["score"], 0.5)
        self.assertEqual(wrong_target["merge_match_rate"], 0.5)
        self.assertEqual(wrong_target["add_match_rate"], 1.0)
        self.assertEqual(self.scorer(prompt, wrong_text, extra_info=extra)["action_match_rate"], 1.0)

        # Imbalanced add-heavy case (1 merge + 4 adds): all-add gets 0.0, partial add error scales product smoothly
        imbalanced_prompt = make_prompt(
            [{"interest_name": "Music"}],
            [{"interest_name": "Rock"}, {"interest_name": "A1"}, {"interest_name": "A2"},
             {"interest_name": "A3"}, {"interest_name": "A4"}],
        )
        imbalanced_refs = [
            {"delta_interest_name": "Rock", "action": "merge", "snapshot_interest_name": "Music"},
            *({"delta_interest_name": f"A{i}", "action": "add", "snapshot_interest_name": ""} for i in range(1, 5)),
        ]
        imbalanced_all_add = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [add_dec("Rock"), *(add_dec(f"A{i}") for i in range(1, 5))]}),
            extra_info={"content": imbalanced_prompt, "ref_decisions": imbalanced_refs},
        )
        self.assertEqual(imbalanced_all_add["score"], 0.0)
        imbalanced_partial = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [
                merge_dec("Rock", "Music", "Music"),
                merge_dec("A1", "Music", "Music"),
                *(add_dec(f"A{i}") for i in range(2, 5)),
            ]}),
            extra_info={"content": imbalanced_prompt, "ref_decisions": imbalanced_refs},
        )
        self.assertAlmostEqual(imbalanced_partial["score"], 0.75)  # merge_match=1.0 * add_match=0.75

        # Single action type present in ref_decisions (merge-only): falls back to that class's match rate
        merge_only_prompt = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Rock"}, {"interest_name": "Film News"}],
        )
        merge_only_refs = [
            {"delta_interest_name": "Rock", "action": "merge", "snapshot_interest_name": "Music"},
            {"delta_interest_name": "Film News", "action": "merge", "snapshot_interest_name": "Movies"},
        ]
        merge_only = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [merge_dec("Rock", "Music", "Music"), add_dec("Film News")]}),
            extra_info={"content": merge_only_prompt, "ref_decisions": merge_only_refs},
        )
        self.assertAlmostEqual(merge_only["score"], 0.5)
        self.assertEqual(merge_only["merge_match_rate"], 0.5)
        self.assertIsNone(merge_only["add_match_rate"])

        # Gate failure -> 0.0 and None ref match metrics
        broken = verl_reward.compute_score(
            "user_profile_l2",
            "not json",
            extra_info=extra,
        )
        self.assertEqual(broken["score"], 0.0)
        self.assertIsNone(broken["merge_match_rate"])
        self.assertIsNone(broken["add_match_rate"])

        # gate_only=True ignores ref_decisions (ablation mode)
        gate_only = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [add_dec("Rock"), add_dec("Film News"), add_dec("Travel")]}),
            extra_info=extra,
            gate_only=True,
        )
        self.assertEqual(gate_only["score"], 1.0)
        self.assertIsNone(gate_only["merge_match_rate"])
        self.assertIsNone(gate_only["add_match_rate"])


class TestGenerateRefLabels(unittest.TestCase):
    def test_majority_vote_filters_gate_failures_and_breaks_ties_for_merge(self):
        prompt = make_prompt(
            [{"interest_name": "Music"}, {"interest_name": "Movies"}],
            [{"interest_name": "Rock"}, {"interest_name": "Travel"}],
        )
        payload = l2_reward.input_payload(prompt)
        samples = [
            # Gate-passing sample 1: merge Rock -> Music, add Travel
            {"text": json.dumps({"decisions": [merge_dec("Rock", "Music", "Music"), add_dec("Travel")]}),
             "finish_reason": "stop"},
            # Gate-passing sample 2: add Rock, add Travel (tie on Rock -> should break in favor of merge)
            {"text": json.dumps({"decisions": [add_dec("Rock"), add_dec("Travel")]}),
             "finish_reason": "stop"},
            # Gate-failing sample (truncated) voting add on Rock: must be ignored when gate-passing samples exist
            {"text": json.dumps({"decisions": [add_dec("Rock"), add_dec("Travel")]}),
             "finish_reason": "length"},
        ]
        refs, stats = generate_ref_labels.aggregate_ref_decisions(payload, samples)
        self.assertEqual(stats["source"], "gate_pass")
        self.assertEqual(stats["n_gate_pass"], 2)
        self.assertEqual(refs, [
            {"delta_interest_name": "Rock", "action": "merge", "snapshot_interest_name": "Music"},
            {"delta_interest_name": "Travel", "action": "add", "snapshot_interest_name": ""},
        ])

    def test_fallback_when_no_gate_pass_and_all_invalid(self):
        prompt = make_prompt(
            [{"interest_name": "Music"}],
            [{"interest_name": "Music"}, {"interest_name": "Travel"}],
        )
        payload = l2_reward.input_payload(prompt)
        # Sample fails gate (same_name_merge_renamed), still JSON-valid -> fallback extracts valid votes
        samples = [
            {"text": json.dumps({"decisions": [
                merge_dec("Music", "Music", "All Music"),
                add_dec("Travel"),
            ]}), "finish_reason": "stop"},
        ]
        refs, stats = generate_ref_labels.aggregate_ref_decisions(payload, samples)
        self.assertEqual(stats["source"], "json_valid_fallback")
        self.assertEqual(refs, [
            {"delta_interest_name": "Music", "action": "merge", "snapshot_interest_name": "Music"},
            {"delta_interest_name": "Travel", "action": "add", "snapshot_interest_name": ""},
        ])

        # Completely invalid samples -> empty ref_decisions
        empty_refs, empty_stats = generate_ref_labels.aggregate_ref_decisions(
            payload, [{"text": "broken", "finish_reason": "stop"}]
        )
        self.assertEqual(empty_refs, [])
        self.assertEqual(empty_stats["source"], "none")

    def test_merge_shard_summaries(self):
        s1 = generate_ref_labels.summarize_shard(
            [[{"delta_interest_name": "A", "action": "merge", "snapshot_interest_name": "B"}]],
            [{"source": "gate_pass", "n_samples": 5, "n_gate_pass": 4, "n_ref_merge": 1, "n_ref_add": 0,
              "avg_vote_agreement": 0.8}],
        )
        s2 = generate_ref_labels.summarize_shard(
            [[{"delta_interest_name": "C", "action": "add", "snapshot_interest_name": ""}], []],
            [
                {"source": "gate_pass", "n_samples": 5, "n_gate_pass": 5, "n_ref_merge": 0, "n_ref_add": 1,
                 "avg_vote_agreement": 1.0},
                {"source": "none", "n_samples": 5, "n_gate_pass": 0, "n_ref_merge": 0, "n_ref_add": 0,
                 "avg_vote_agreement": 0.0},
            ],
        )
        merged = generate_ref_labels.merge_shard_summaries([s1, s2])
        self.assertEqual(merged["shards"], 2)
        self.assertEqual(merged["rows"], 3)
        self.assertEqual(merged["labeled_rows"], 2)
        self.assertEqual(merged["unlabeled_rows"], 1)
        self.assertAlmostEqual(merged["sample_gate_pass_rate"], 9 / 15, places=4)
        self.assertEqual(merged["ref_merge_ratio"], 0.5)
        self.assertEqual(merged["avg_vote_agreement"], 0.9)


class TestPrepareData(unittest.TestCase):
    def test_build_example_and_language_batches(self):
        prompt = make_prompt([{"interest_name": "Music"}], [{"interest_name": "Sports"}])
        rows = []
        for i in range(6):
            row = {
                "user_id": f"u{i}",
                "language": "en" if i < 4 else "zh",
                "date": "20260719",
                "prompt": prompt,
                "prompt_tokens": 100,
                "prev_snapshot": [{"interest_name": "Music", "actual_activity": "A", "topics": ["t1"]}],
                "delta": [{"interest_name": "Sports", "actual_activity": "B", "topics": ["t2"]}],
                "future_behaviors": [{"date": "2026-07-22", "source": "Bing", "action": "next action"}],
                "ref_decisions": [{"delta_interest_name": "Sports", "action": "add", "snapshot_interest_name": ""}],
            }
            ex = prepare_data.build_example(row, encode=lambda s: [1] * 100, max_prompt_length=512)
            self.assertIsNotNone(ex)
            self.assertEqual(ex["extra_info"]["ref_decisions"], row["ref_decisions"])
            rows.append(ex)

        # Overlong prompt is dropped
        too_long = prepare_data.build_example(
            {**row, "user_id": "u_long"}, encode=lambda s: [1] * 600, max_prompt_length=512
        )
        self.assertIsNone(too_long)

        batches = prepare_data.language_batches(rows, batch_size=2, seed=0)
        self.assertEqual(len(batches), 3)
        for batch in batches:
            self.assertEqual(len({r["extra_info"]["language"] for r in batch}), 1)


if __name__ == "__main__":
    unittest.main()
