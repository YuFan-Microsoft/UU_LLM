"""CPU unit tests for l1_l2/case_study (no GPU, PyTorch, or network required)."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import l1_l2_inference as cs  # noqa: E402
import layer1  # noqa: E402
import layer2  # noqa: E402


class LanguageAndSelectionTests(unittest.TestCase):
    def test_normalize_lang_strips_fasttext_prefix(self):
        self.assertEqual(cs.normalize_lang("__label__zh"), "zh")
        self.assertEqual(cs.normalize_lang("__label__ja"), "ja")
        self.assertEqual(cs.normalize_lang("__label__zh_CN"), "zh")
        self.assertEqual(cs.normalize_lang("zh-Hant"), "zh")

    def test_script_language_distinguishes_zh_ja_en(self):
        zh_actions = ["北京周末亲子游攻略", "小米汽车SU7价格配置", "上海外滩美食推荐", "Python 异步编程教程"]
        ja_actions = ["東京ラーメンおすすめランキング", "京都の紅葉スポット2025", "任天堂スイッチ新作ゲーム", "新幹線チケット予約"]
        en_actions = ["best espresso machine 2025", "python asyncio tutorial", "seattle weather forecast", "nike running shoes"]

        self.assertEqual(cs.detect_user_language(zh_actions, fasttext_model=None, cjk_only=True), "zh")
        self.assertEqual(cs.detect_user_language(ja_actions, fasttext_model=None, cjk_only=True), "ja")
        self.assertEqual(cs.detect_user_language(en_actions, fasttext_model=None, cjk_only=True), "other")
        self.assertEqual(cs.detect_user_language(en_actions, fasttext_model=None, cjk_only=False), "en")

    def test_select_top_k_balances_zh_and_en(self):
        candidates = [
            {"user_id": f"zh_{i}", "language": "zh", "n_active_windows": 4, "span_days": 40} for i in range(10)
        ] + [
            {"user_id": f"en_{i}", "language": "en", "n_active_windows": 6, "span_days": 60} for i in range(10)
        ]
        selected = cs.select_top_k(candidates, top_k=6, target_languages=["zh", "en"], order="seeded", seed=0)
        self.assertEqual(len(selected), 6)
        langs = [u["language"] for u in selected]
        self.assertEqual(langs.count("zh"), 3)
        self.assertEqual(langs.count("en"), 3)

        # If one language has fewer than top_k/2 users, the remaining slots fill from the other language.
        skewed = candidates[:10] + candidates[10:11]
        selected_skewed = cs.select_top_k(skewed, top_k=6, target_languages=["zh", "en"], order="userid")
        self.assertEqual(len(selected_skewed), 6)
        self.assertEqual([u["language"] for u in selected_skewed].count("en"), 1)
        self.assertEqual([u["language"] for u in selected_skewed].count("zh"), 5)

    def test_prepare_filters_language_min_windows_and_top_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "out"
            data_dir.mkdir()

            rows = [
                # zh user with 3 active weeks -> kept
                {
                    "userid": "u_zh_1",
                    "past_behavior": [
                        {"source": "Bing", "action": "上海马拉松报名时间", "date": "2025-02-01"},
                        {"source": "UET", "action": "碳板跑鞋推荐评测", "date": "2025-02-15"},
                        {"source": "MSN", "action": "半程马拉松配速训练计划", "date": "2025-03-01"},
                    ],
                },
                # ja user with 2 active weeks -> filtered by language=zh,en
                {
                    "userid": "u_ja_1",
                    "past_behavior": [
                        {"source": "Bing", "action": "東京の美味しいラーメン店ランキング", "date": "2025-02-02"},
                        {"source": "Edge", "action": "渋谷カフェおすすめまとめ", "date": "2025-02-20"},
                    ],
                },
                # zh user with only 1 active week -> filtered by min_windows=2
                {
                    "userid": "u_zh_short",
                    "past_behavior": [
                        {"source": "Bing", "action": "杭州西湖旅游攻略大全", "date": "2025-02-03"},
                        {"source": "Bing", "action": "西湖附近酒店预订推荐", "date": "2025-02-04"},
                    ],
                },
                # en user with 2 active weeks -> kept
                {
                    "userid": "u_en_1",
                    "past_behavior": [
                        {"source": "Bing", "action": "best hiking trails in washington state", "date": "2025-02-01"},
                        {"source": "Bing", "action": "waterproof trail running shoes review", "date": "2025-02-20"},
                    ],
                },
            ]
            (data_dir / "part-0.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                                   encoding="utf-8")
            args = argparse.Namespace(
                output_dir=out_dir,
                data_dir=data_dir,
                language="zh,en",
                top_k=2,
                min_windows=2,
                window_days=7,
                order="userid",
                seed=0,
                no_balance_languages=False,
            )
            cs.prepare(args)
            users = cs.read_jsonl(out_dir / "users.jsonl")
            self.assertEqual({u["user_id"] for u in users}, {"u_zh_1", "u_en_1"})
            by_id = {u["user_id"]: u for u in users}
            self.assertEqual(by_id["u_zh_1"]["language"], "zh")
            self.assertEqual(by_id["u_zh_1"]["n_active_windows"], 3)
            self.assertEqual(by_id["u_en_1"]["language"], "en")
            # Confirm UET was canonicalized to Uet.
            self.assertIn("Uet", {b["source"] for b in by_id["u_zh_1"]["past_behaviors"]})


class TrajectoryAndReportTests(unittest.TestCase):
    def test_multi_week_lineage_duplicates_and_html_report(self):
        # Simulate a 3-week sequential L1 -> L2 -> postmerge trajectory using the real layer1/layer2 postprocessors.
        uid = "u_zh_multi"
        weeks = [
            (
                "20250207", "2025-02-01", "2025-02-07",
                [{"date": "2025-02-01", "source": "Bing", "action": "上海马拉松报名", "detailed_source": ""}],
                {"interests": [{"interest_name": "马拉松跑步", "actual_activity": "关注上海马拉松报名",
                                "topics": [{"topic": "马拉松", "evidence": [0]}]}]},
                None,
            ),
            (
                "20250221", "2025-02-15", "2025-02-21",
                [{"date": "2025-02-15", "source": "Bing", "action": "碳板跑鞋推荐", "detailed_source": ""},
                 {"date": "2025-02-16", "source": "MSN", "action": "手冲咖啡豆选购", "detailed_source": ""}],
                {"interests": [
                    {"interest_name": "跑鞋装备", "actual_activity": "搜索碳板跑鞋推荐",
                     "topics": [{"topic": "马拉松", "evidence": [0]}, {"topic": "碳板跑鞋", "evidence": [0]}]},
                    {"interest_name": "精品咖啡", "actual_activity": "了解手冲咖啡豆选购",
                     "topics": [{"topic": "手冲咖啡", "evidence": [1]}]},
                ]},
                {"decisions": [
                    {"action": "merge", "delta_interest_name": "跑鞋装备", "snapshot_interest_name": "马拉松跑步",
                     "merged_interest_name": "马拉松与跑步装备", "merged_actual_activity": "关注上海马拉松并挑选碳板跑鞋"},
                    {"action": "add", "delta_interest_name": "精品咖啡", "actual_activity": "了解手冲咖啡豆选购"},
                ]},
            ),
            (
                "20250307", "2025-03-01", "2025-03-07",
                [{"date": "2025-03-01", "source": "Bing", "action": "手冲咖啡滤杯推荐", "detailed_source": ""}],
                {"interests": [
                    {"interest_name": "咖啡器具", "actual_activity": "挑选滤杯",
                     "topics": [{"topic": "手冲咖啡", "evidence": [0]}]},
                ]},
                # Intentionally ADD instead of MERGE to trigger both overlap-on-add and final duplicate detection.
                {"decisions": [
                    {"action": "add", "delta_interest_name": "咖啡器具", "actual_activity": "挑选滤杯"},
                ]},
            ),
        ]

        prev_snapshot = None
        steps = []
        for idx, (date_str, w_start, w_end, sigs, l1_out, l2_out) in enumerate(weeks):
            delta = layer1.to_record(uid, date_str, l1_out, sigs)
            mode, shown = layer2.plan(delta, prev_snapshot)
            decisions = layer2.to_decisions(mode, delta["interests"], l2_out)
            after = layer2.postmerge(uid, date_str, decisions, delta, prev_snapshot)
            steps.append({
                "step_idx": idx,
                "date_str": date_str,
                "window_start": w_start,
                "window_end": w_end,
                "n_raw_signals": len(sigs),
                "signals": [[s["date"], s["source"], s["action"]] for s in sigs],
                "l1": {
                    "prompt": layer1.build_message(sigs),
                    "prompt_tokens": 100,
                    "attempts": 1,
                    "json_valid": True,
                    "text": json.dumps(l1_out, ensure_ascii=False),
                    "finish_reason": "stop",
                    "interests": [
                        {"interest_name": i["interest_name"], "actual_activity": i["actual_activity"],
                         "topics": [{"topic": t["topic"], "source": t["source"],
                                     "evidence_actions": [e["action"] for e in t["evidence"]]} for t in i["topics"]]}
                        for i in delta["interests"]
                    ],
                },
                "l2": {
                    "mode": mode,
                    "prev_snapshot_count": len((prev_snapshot or {}).get("interests", [])),
                    "prev_snapshot_shown": [layer2.project(i) for i in shown],
                    "dropped_snapshot_count": 0,
                    "prompt": layer2.build_message(shown, delta["interests"]) if mode == "merge" else "",
                    "prompt_tokens": 120 if mode == "merge" else 0,
                    "attempts": 1 if mode == "merge" else 0,
                    "json_valid": True,
                    "text": json.dumps(l2_out, ensure_ascii=False) if l2_out else "",
                    "finish_reason": "stop" if l2_out else None,
                    "raw_decisions": list((l2_out or {}).get("decisions", [])),
                    "applied_decisions": list(decisions or []),
                    "snapshot_after": [cs.compact_snapshot_interest(i) for i in after["interests"]],
                },
            })
            prev_snapshot = after

        trajectory = {
            "case_id": 0,
            "user_id": uid,
            "language": "zh",
            "date_min": "2025-02-01",
            "date_max": "2025-03-01",
            "span_days": 29,
            "n_raw_behaviors": 4,
            "n_clean_behaviors": 4,
            "n_active_windows": len(steps),
            "steps": steps,
            "final_snapshot": [cs.compact_snapshot_interest(i) for i in prev_snapshot["interests"]],
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "trajectories.jsonl").write_text(cs.dumps(trajectory) + "\n", encoding="utf-8")
            (out_dir / "rollout_settings.json").write_text(json.dumps({"checkpoint": "mock"}), encoding="utf-8")
            cs.report(argparse.Namespace(output_dir=out_dir, no_language_check=True))

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["users"], 1)
            self.assertEqual(summary["l1_rule_pass"], 1.0)
            self.assertEqual(summary["l2_rule_pass"], 1.0)
            self.assertEqual(summary["total_merges"], 1)
            self.assertEqual(summary["total_adds"], 2)
            self.assertEqual(summary["users_with_overlap_hint"], 1)
            self.assertEqual(summary["users_with_final_duplicates"], 1)
            self.assertEqual(summary["avg_total_l1_interests"], 4.0)
            self.assertEqual(summary["avg_final_interests"], 3.0)

            html = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("马拉松与跑步装备", html)
            self.assertNotIn("/*__DATA__*/", html)

            scored = cs.score_user_trajectory(trajectory, check_language=False)
            lineage = scored["lineage"]["马拉松与跑步装备"]
            self.assertEqual([ev["event"] for ev in lineage], ["added", "merged"])
            self.assertTrue(lineage[1]["renamed"])


if __name__ == "__main__":
    unittest.main()
