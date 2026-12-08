"""Pure-Python unit tests for e2e_ads_eval metrics, bucketing and L3 commercial truncation (no PyTorch / GPU)."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LABELS = ["no match", "partial match", "perfect match"]


def _make_interest(name: str, topic_count: int = 1, action_len: int = 10, confidence: float = 0.8) -> dict:
    return {
        "interest_name": name,
        "actual_activity": "browsing",
        "confidence_score": confidence,
        "topics": [
            {"topic": f"{name}_t{i}", "source": ["Bing"], "evidence": [{"action": "x" * action_len}]}
            for i in range(topic_count)
        ],
    }


class TestCommercialTruncation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import commercial_profiles
        cls.cp = commercial_profiles

    def test_empty_and_no_truncation(self):
        encode = lambda text: [1] * len(text)
        self.assertEqual(self.cp.commercial_truncation("u0", {}, encode), (0, 0))
        record = {"date": "20260101", "interests": [_make_interest("A"), _make_interest("B")]}
        self.assertEqual(self.cp.commercial_truncation("u1", record, encode), (2, 0))

    def test_partial_and_full_truncation_with_tight_budget(self):
        # 1 token per char; force PROMPT_BUDGET small so some or all interests are dropped.
        encode = lambda text: [1] * len(text)
        record = {
            "date": "20260101",
            "interests": [
                _make_interest("Big1", topic_count=2, action_len=200, confidence=0.9),
                _make_interest("Big2", topic_count=2, action_len=200, confidence=0.8),
                _make_interest("Big3", topic_count=2, action_len=200, confidence=0.7),
            ],
        }
        one_len = len(self.cp.layer3.COMMERCIAL.message(
            self.cp.layer3.COMMERCIAL.payload(record["interests"][:1])))
        two_len = len(self.cp.layer3.COMMERCIAL.message(
            self.cp.layer3.COMMERCIAL.payload(record["interests"][:2])))

        # Budget fits 1 interest, drops 2
        with patch("task.PROMPT_BUDGET", one_len + (two_len - one_len) // 2):
            self.assertEqual(self.cp.commercial_truncation("u_part", record, encode), (3, 2))

        # Budget smaller than even 1 interest -> request() returns None -> all 3 dropped
        with patch("task.PROMPT_BUDGET", one_len - 10):
            self.assertEqual(self.cp.commercial_truncation("u_full", record, encode), (3, 3))

    def test_coarse_and_low_confidence_interests_excluded(self):
        encode = lambda text: [1] * len(text)
        record = {
            "date": "20260101",
            "interests": [
                _make_interest("Active", confidence=0.8),
                {**_make_interest("Coarse", confidence=0.9), "interest_type": "coarse", "children": ["Active"]},
                _make_interest("LowConf", confidence=0.1),
            ],
        }
        self.assertEqual(self.cp.commercial_truncation("u_filt", record, encode), (1, 0))


class TestClassifyReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import classify
        cls.classify = classify

    def test_activity_buckets_boundaries(self):
        cases = [
            (0, "<1000"), (999, "<1000"),
            (1000, "1000-2999"), (2999, "1000-2999"),
            (3000, ">=3000"), (9999, ">=3000"),
        ]
        for count, expected in cases:
            self.assertEqual(self.classify.activity_bucket(count), expected)

    def test_en_or_others(self):
        self.assertEqual(self.classify.detect_en_or_others(["hello"], detector=lambda _: "en"), "en")
        for lang in ("zh", "zh-Hans", "ja", "mix", None):
            self.assertEqual(self.classify.detect_en_or_others(["x"], detector=lambda _, l=lang: l), "others")

    def test_micro_macro_buckets_and_truncation(self):
        # u1: 1 row (perfect) -> per-user partial+perfect = 1.0, en, <1000, no truncation
        # u2: 3 rows (no, no, partial) -> per-user partial+perfect = 1/3, others, >=3000, truncated (10 active, 6 dropped)
        # u3: 0 scored rows (simulating --max_samples) -> must be excluded from macro denominator
        user_ids = ["u1", "u2", "u3"]
        profile_idx = [0, 1, 1, 1]
        pred = [2, 0, 0, 1]
        user_meta = {
            "u1": {"n_past": 10, "activity": "<1000", "language": "en"},
            "u2": {"n_past": 4000, "activity": ">=3000", "language": "others"},
            "u3": {"n_past": 1500, "activity": "1000-2999", "language": "en"},
        }
        truncation = {"u1": (4, 0), "u2": (10, 6), "u3": (5, 2)}

        metrics = self.classify.summarize_predictions(pred, profile_idx, user_ids, LABELS,
                                                    user_meta=user_meta, truncation=truncation)
        overall = metrics["overall"]
        self.assertEqual(overall["n_users"], 2)
        self.assertEqual(overall["n_rows"], 4)
        # Micro: 2 no, 1 partial, 1 perfect
        self.assertAlmostEqual(overall["micro_ratios"]["no match"], 0.5)
        self.assertAlmostEqual(overall["micro_ratios"]["partial match"], 0.25)
        self.assertAlmostEqual(overall["micro_ratios"]["perfect match"], 0.25)
        # Macro: u1 (0, 0, 1) and u2 (2/3, 1/3, 0) -> mean (1/3, 1/6, 1/2)
        self.assertAlmostEqual(overall["macro_ratios"]["no match"], 1 / 3)
        self.assertAlmostEqual(overall["macro_ratios"]["partial match"], 1 / 6)
        self.assertAlmostEqual(overall["macro_ratios"]["perfect match"], 0.5)
        # Truncation over scored users u1 + u2: 1/2 users, 6/14 interests
        ct = overall["commercial_truncation"]
        self.assertEqual(ct["truncated_users"], 1)
        self.assertAlmostEqual(ct["truncated_user_ratio"], 0.5)
        self.assertEqual(ct["active_interests"], 14)
        self.assertEqual(ct["dropped_interests"], 6)
        self.assertAlmostEqual(ct["dropped_interest_ratio"], 6 / 14)

        # Activity buckets: concise fields with full names
        self.assertEqual(metrics["by_activity"]["<1000"]["n_users"], 1)
        self.assertAlmostEqual(metrics["by_activity"]["<1000"]["partial_or_perfect_match"], 1.0)
        self.assertAlmostEqual(metrics["by_activity"]["<1000"]["perfect_match"], 1.0)
        self.assertAlmostEqual(metrics["by_activity"]["<1000"]["commercial_truncated_user_ratio"], 0.0)
        self.assertEqual(metrics["by_activity"]["1000-2999"]["n_users"], 0)
        self.assertEqual(metrics["by_activity"][">=3000"]["n_users"], 1)
        self.assertAlmostEqual(metrics["by_activity"][">=3000"]["partial_or_perfect_match"], 1 / 3)
        self.assertAlmostEqual(metrics["by_activity"][">=3000"]["commercial_truncated_user_ratio"], 1.0)

        # Language buckets
        self.assertEqual(metrics["by_language"]["en"]["n_users"], 1)
        self.assertEqual(metrics["by_language"]["others"]["n_users"], 1)
        self.assertAlmostEqual(metrics["by_language"]["others"]["commercial_truncated_user_ratio"], 1.0)

        # Report formatter smoke test
        summary = {
            "n_rows": overall["n_rows"], "n_users": overall["n_users"],
            "label_counts": overall["label_counts"], "label_ratios": overall["micro_ratios"],
            "macro_ratios": overall["macro_ratios"], "commercial_truncation": overall["commercial_truncation"],
            "by_activity": metrics["by_activity"], "by_language": metrics["by_language"],
        }
        report = self.classify.format_summary_report(summary, LABELS)
        self.assertIn("[Overall Micro]", report)
        self.assertIn("[Overall Macro]", report)
        self.assertIn("partial+perfect:", report)
        self.assertIn("[Commercial Truncation]", report)
        self.assertIn("[By Activity]", report)
        self.assertIn("[By Language]", report)

    def test_load_profiles_and_user_metadata_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rows_file = tmp_dir / "rows.jsonl"
            users_file = tmp_dir / "users.jsonl"
            comm_new = tmp_dir / "comm_new.jsonl"
            comm_old = tmp_dir / "comm_old.jsonl"

            rows_file.write_text(json.dumps({"userid": "u1", "future_behavior": "buy shoes"}) + "\n", encoding="utf-8")
            users_file.write_text(json.dumps({
                "user_id": "u1",
                "past_behaviors": [{"source": "Bing", "action": "running shoes", "date": "2026-01-01"}] * 60,
            }) + "\n", encoding="utf-8")
            comm_new.write_text(json.dumps({
                "user_id": "u1",
                "interests": [{"Interest": "Running Shoes", "Category": "/Apparel", "Brand": [], "Product": [],
                               "Retailer": [], "Query": [], "Topic": []}],
                "l3_commercial_active_interests": 8,
                "l3_commercial_dropped_interests": 3,
            }) + "\n", encoding="utf-8")
            comm_old.write_text(json.dumps({
                "user_id": "u1",
                "interests": [{"Interest": "Running Shoes", "Category": "/Apparel", "Brand": [], "Product": [],
                               "Retailer": [], "Query": [], "Topic": []}],
            }) + "\n", encoding="utf-8")

            *_, trunc_new = self.classify.load_profiles(comm_new, rows_file, top_k=10)
            self.assertEqual(trunc_new, {"u1": (8, 3)})
            *_, trunc_old = self.classify.load_profiles(comm_old, rows_file, top_k=10)
            self.assertIsNone(trunc_old)

            self.assertEqual(self.classify.resolve_users_file("", str(rows_file)), users_file)
            meta = self.classify.load_user_metadata(users_file, ["u1"], detector=lambda _: "en")
            self.assertEqual(meta["u1"], {"n_past": 60, "activity": "<1000", "language": "en"})


if __name__ == "__main__":
    unittest.main()
