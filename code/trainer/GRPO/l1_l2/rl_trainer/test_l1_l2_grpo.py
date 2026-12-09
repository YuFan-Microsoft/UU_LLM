"""CPU logic tests for joint Layer-1 + Layer-2 GRPO reward dispatch and batch interleaving (no PyTorch or GPUs)."""

import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

GRPO_DIR = Path(__file__).resolve().parents[2]
UU_LLM = GRPO_DIR.parents[2]
for _path in (str(UU_LLM / "code" / "inference"), str(GRPO_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from l1_l2.rl_trainer import prepare_data, verl_reward  # noqa: E402
import layer2  # noqa: E402


def make_l2_prompt(snapshot: list[dict], delta: list[dict]) -> str:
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


class TestJointRewardDispatch(unittest.TestCase):
    def test_compute_score_exposes_tokenizer_param_for_verl_injection(self):
        param = inspect.signature(verl_reward.compute_score).parameters.get("tokenizer")
        self.assertIsNotNone(param)
        self.assertIn(param.kind, (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))

    def test_dispatches_l1_and_returns_unified_keys(self):
        fake_l1 = {
            "score": 0.75,
            "rule_pass": 1.0,
            "past_assignment": 0.8,
            "future_retrieval": 0.7,
            "n_interests": 4.0,
            "coverage": 0.9,  # non-core signal: intentionally dropped
        }
        tok = Mock()
        with patch.object(verl_reward.l1_verl_reward, "compute_score", return_value=fake_l1) as mock_l1:
            res = verl_reward.compute_score(
                verl_reward.L1_SOURCE,
                '{"interests": []}',
                ["future_a"],
                {"content": "l1_prompt", "batch_id": "train-000000", "past_freq": [1], "future_freq": [1]},
                pool_file="pools.parquet",
                tokenizer=tok,
                embedding_url="http://127.0.0.1:8100",
            )
        mock_l1.assert_called_once()
        self.assertEqual(set(res), {"score", *verl_reward.JOINT_METRIC_KEYS})
        self.assertEqual(res["score"], 0.75)
        self.assertEqual(res["past_assignment"], 0.8)
        self.assertEqual(res["future_retrieval"], 0.7)
        self.assertEqual(res["n_interests"], 4.0)
        self.assertIsNone(res["merge_ratio"])
        self.assertIsNone(res["merge_match_rate"])
        self.assertIsNone(res["add_match_rate"])

    def test_dispatches_l2_with_ref_decisions_and_gate_only(self):
        prompt = make_l2_prompt(
            [{"interest_name": "Music"}],
            [{"interest_name": "Rock"}, {"interest_name": "Travel"}],
        )
        ref = [
            {"delta_interest_name": "Rock", "action": "merge", "snapshot_interest_name": "Music"},
            {"delta_interest_name": "Travel", "action": "add", "snapshot_interest_name": ""},
        ]
        all_add = json.dumps({"decisions": [
            {"action": "add", "delta_interest_name": "Rock", "actual_activity": "A"},
            {"action": "add", "delta_interest_name": "Travel", "actual_activity": "B"},
        ]})
        extra = {"content": prompt, "ref_decisions": ref}

        res = verl_reward.compute_score(
            verl_reward.L2_SOURCE, all_add, [], extra, pool_file="pools.parquet", tokenizer=Mock()
        )
        self.assertEqual(set(res), {"score", *verl_reward.JOINT_METRIC_KEYS})
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["rule_pass"], 1.0)
        self.assertEqual(res["merge_ratio"], 0.0)
        self.assertEqual(res["merge_match_rate"], 0.0)
        self.assertEqual(res["add_match_rate"], 1.0)
        self.assertIsNone(res["past_assignment"])
        self.assertIsNone(res["future_retrieval"])
        self.assertIsNone(res["n_interests"])

        gate_only = verl_reward.compute_score(
            verl_reward.L2_SOURCE, all_add, [], extra, pool_file="pools.parquet", tokenizer=Mock(), l2_gate_only=True
        )
        self.assertEqual(gate_only["score"], 1.0)
        self.assertIsNone(gate_only["merge_match_rate"])
        self.assertIsNone(gate_only["add_match_rate"])

        # Tokenizer is forwarded to L2 so newly-coined overlong merged_interest_name fails the gate.
        class FakeTok:
            def encode(self, text, add_special_tokens=False):
                return [0] * (11 if text == "Way Too Long Merged Name" else 1)

        overlong_merge = json.dumps({"decisions": [
            {"action": "merge", "delta_interest_name": "Rock", "snapshot_interest_name": "Music",
             "merged_interest_name": "Way Too Long Merged Name", "merged_actual_activity": "A"},
            {"action": "add", "delta_interest_name": "Travel", "actual_activity": "B"},
        ]})
        bad = verl_reward.compute_score(
            verl_reward.L2_SOURCE, overlong_merge, [], {**extra, "language": "en"},
            pool_file="pools.parquet", tokenizer=FakeTok(),
        )
        self.assertEqual(bad["score"], 0.0)
        self.assertEqual(bad["rule_pass"], 0.0)

    def test_rejects_unknown_data_source(self):
        with self.assertRaisesRegex(ValueError, "Unknown data_source"):
            verl_reward.compute_score("other_task", "{}", [], {}, pool_file="pools.parquet", tokenizer=Mock())


class TestJointDataHelpers(unittest.TestCase):
    def test_interleave_preserves_order_and_proportions(self):
        a = ["L1_0", "L1_1", "L1_2"]
        b = ["L2_0", "L2_1", "L2_2"]
        self.assertEqual(prepare_data.interleave(a, b), ["L1_0", "L2_0", "L1_1", "L2_1", "L1_2", "L2_2"])

        uneven = prepare_data.interleave(["L1_0", "L1_1", "L1_2", "L1_3"], ["L2_0", "L2_1"])
        self.assertEqual([x for x in uneven if x.startswith("L1")], ["L1_0", "L1_1", "L1_2", "L1_3"])
        self.assertEqual([x for x in uneven if x.startswith("L2")], ["L2_0", "L2_1"])
        self.assertEqual(len(uneven), 6)

    def test_selected_metric_means_omits_other_tasks_none_signals(self):
        # Verify the 2-line verl metric_utils change without importing torch.
        import ast

        src = (GRPO_DIR / "verl" / "trainer" / "ppo" / "metric_utils.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "selected_metric_means")
        ns = {"np": type("NP", (), {"mean": staticmethod(lambda xs: sum(xs) / len(xs))})(), "Any": object}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "metric_utils.py", "exec"), ns)
        out = ns["selected_metric_means"](
            "val-core",
            ["reward", "rule_pass", "past_assignment", "merge_ratio"],
            ["user_profile_l1", "user_profile_l2"],
            {
                "reward": [0.8, 0.9],
                "rule_pass": [1.0, 1.0],
                "past_assignment": [0.7, None],
                "merge_ratio": [None, 0.6],
            },
        )
        self.assertEqual(out, {
            "val-core/user_profile_l1/reward": 0.8,
            "val-core/user_profile_l1/rule_pass": 1.0,
            "val-core/user_profile_l1/past_assignment": 0.7,
            "val-core/user_profile_l2/reward": 0.9,
            "val-core/user_profile_l2/rule_pass": 1.0,
            "val-core/user_profile_l2/merge_ratio": 0.6,
        })

    def test_selected_metric_means_effective_rollout_per_prompt_group(self):
        import ast

        src = (GRPO_DIR / "verl" / "trainer" / "ppo" / "metric_utils.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "selected_metric_means")
        ns = {"np": type("NP", (), {"mean": staticmethod(lambda xs: sum(xs) / len(xs))})(), "Any": object}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "metric_utils.py", "exec"), ns)
        selected_metric_means = ns["selected_metric_means"]

        # L1: 4 prompts (p1 has spread, p2 all zero, p3 all constant 0.5, p4 has spread) -> 2/4 = 0.5
        # L2: 2 prompts (q1 all 1.0, q2 single rollout) -> 0/2 = 0.0
        data_sources = ["user_profile_l1"] * 8 + ["user_profile_l2"] * 3
        uids = ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "q1", "q1", "q2"]
        rewards = [0.2, 0.8, 0.0, 0.0, 0.5, 0.5, 0.1, 0.1 + 1e-4, 1.0, 1.0, 0.7]
        out = selected_metric_means(
            "train-core",
            ["reward", "effective_rollout"],
            data_sources,
            {"reward": rewards},
            sample_uids=uids,
        )
        self.assertAlmostEqual(out["train-core/user_profile_l1/effective_rollout"], 0.5)
        self.assertAlmostEqual(out["train-core/user_profile_l2/effective_rollout"], 0.0)

        with self.assertRaises(KeyError):
            selected_metric_means("train-core", ["effective_rollout"], data_sources, {"reward": rewards})


if __name__ == "__main__":
    unittest.main()
