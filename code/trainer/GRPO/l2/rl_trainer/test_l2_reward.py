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

from l2.rl_trainer import l2_reward, prepare_data, verl_reward  # noqa: E402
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
        res = verl_reward.compute_score(
            "user_profile_l2",
            json.dumps({"decisions": [add_dec("Concerts")]}),
            ground_truth=[],
            extra_info={"content": prompt},
        )
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["rule_pass"], 1.0)
        self.assertEqual(res["has_overlap_on_add"], 1.0)
        self.assertEqual(res["n_add"], 1.0)
        self.assertEqual(res["n_merge"], 0.0)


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
            }
            ex = prepare_data.build_example(row, encode=lambda s: [1] * 100, max_prompt_length=512)
            self.assertIsNotNone(ex)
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
