import json
import unittest
from pathlib import Path

import golden_eval
import trace_rca


class TestTraceRCA(unittest.TestCase):
    def test_extract_otel_and_openai_messages(self):
        otel_obs = [
            {
                "id": "g1",
                "type": "GENERATION",
                "input": json.dumps({
                    "messages": [
                        {"role": "system", "parts": [{"content": "S" * 2000}]},
                        {"role": "user", "parts": [{"content": "Previous question"}]},
                        {"role": "assistant", "parts": [{"content": "Previous answer"}]},
                        {"role": "user", "parts": [{"content": "Current question"}]},
                    ]
                }),
            }
        ]
        full_ctx, history = trace_rca.extract_llm_context(otel_obs)
        self.assertEqual(len(full_ctx), 3)  # long static system prompt skipped
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "Previous question")
        self.assertEqual(history[1]["content"], "Previous answer")

    def test_layer1_cancel_thresholds(self):
        base = {
            "root_id": "r1",
            "root_name": "chat",
            "outcome": "canceled",
            "status_message": "RSTStream CANCEL",
            "final_output": "",
            "spans": [],
        }
        # < 2s ignored
        self.assertEqual(trace_rca.run_layer1_rules({**base, "latency_s": 1.2}), [])
        # 2s~3s P2
        f_p2 = trace_rca.run_layer1_rules({**base, "latency_s": 2.4})
        self.assertEqual(len(f_p2), 1)
        self.assertEqual(f_p2[0]["severity"], "P2")
        # >= 3s P1
        f_p1 = trace_rca.run_layer1_rules({**base, "latency_s": 4.8})
        self.assertEqual(len(f_p1), 1)
        self.assertEqual(f_p1[0]["severity"], "P1")

    def test_layer1_duplicate_tool_and_output_defect(self):
        digest = {
            "root_id": "r1",
            "root_name": "chat",
            "outcome": "ok",
            "status_message": "",
            "latency_s": 2.0,
            "final_output": "Sorry I cannot process this request because of policy. Sorry I cannot process this request because of policy.",
            "spans": [
                {"id": "t1", "type": "TOOL", "name": "get_metric", "level": "DEFAULT", "latency_s": 0.2, "input": '{"d":"2026-12-24"}'},
                {"id": "t2", "type": "TOOL", "name": "get_metric", "level": "DEFAULT", "latency_s": 0.2, "input": '{"d":"2026-12-24"}'},
            ],
        }
        findings = trace_rca.run_layer1_rules(digest)
        cats = {f["category"] for f in findings}
        self.assertIn("OUTPUT_OR_GUARDRAIL_DEFECT", cats)
        self.assertIn("REDUNDANT_TOOL_OR_SKILL", cats)

    def test_declarative_profile_regex_rule_and_dedup(self):
        profile = trace_rca.load_profile(Path(__file__).parent / "profile.example.json")
        digest = {
            "trace_id": "t1",
            "root_id": "r1",
            "root_name": "chat",
            "user_id": "u1",
            "session_id": "s1",
            "start_time": "2026-12-30T01:00:00Z",
            "latency_s": 9.5,
            "outcome": "ok",
            "status_message": "",
            "question": "What is my credit score?",
            "final_output": "Your Credit Score is **85%** today.",
            "spans": [],
        }
        l1 = trace_rca.run_layer1_rules(digest, latency_threshold=8.5, profile=profile)
        l1_cats = {f["category"] for f in l1}
        self.assertIn("DATA_HALLUCINATION", l1_cats)
        self.assertIn("HIGH_LATENCY_BOTTLENECK", l1_cats)

        # Layer 2 repeating latency as UNKNOWN_NEW_FAILURE must be deduped
        dup_judge = {
            "has_issue": True,
            "severity": "P2",
            "primary_category": "UNKNOWN_NEW_FAILURE",
            "causal_chain": "耗时 9.5 秒超过阈值。",
        }
        merged = trace_rca.merge_attribution(digest, l1, dup_judge)
        self.assertNotIn("UNKNOWN_NEW_FAILURE", [i["category"] for i in merged["issues"]])

        # Relative change ("increased by 15%") must NOT trigger false positive
        neg_digest = {**digest, "latency_s": 2.0, "final_output": "Your Credit Score increased by 15% this year."}
        self.assertEqual(trace_rca.run_layer1_rules(neg_digest, latency_threshold=8.5, profile=profile), [])

    def test_stratified_high_value_sampling(self):
        roots = [
            # Synthetic traffic (should be excluded by default)
            {"traceId": "syn1", "id": "rs1", "name": "chat", "userId": "prodcheck", "startTime": "2026-12-30T08:00:00Z", "latency": 9.5, "output": "ok", "input": '{"question":"ping"}'},
            # T0 explicit hard issue (slow)
            {"traceId": "t0_slow", "id": "r0", "name": "chat", "userId": "u1", "startTime": "2026-12-29T10:00:00Z", "latency": 11.2, "output": "ans", "input": '{"question":"slow q"}'},
            # T1 active user chat
            {"traceId": "t1_chat", "id": "r1", "name": "chat", "userId": "u2", "sessionId": "s2", "startTime": "2026-12-29T15:00:00Z", "latency": 2.3, "output": "ans", "input": '{"question":"real chat"}'},
            # T3 repeated page_analysis from same user (should dedup before picking 2nd)
            {"traceId": "t3_u3_a", "id": "r3a", "name": "chat_page", "userId": "u3", "startTime": "2026-12-30T01:00:00Z", "latency": 3.0, "output": "ok", "input": '{"page_context":{"page":"HOME"}}'},
            {"traceId": "t3_u3_b", "id": "r3b", "name": "chat_page", "userId": "u3", "startTime": "2026-12-30T02:00:00Z", "latency": 3.1, "output": "ok", "input": '{"page_context":{"page":"HOME"}}'},
            {"traceId": "t3_u4_a", "id": "r4a", "name": "chat_page", "userId": "u4", "startTime": "2026-12-29T20:00:00Z", "latency": 3.2, "output": "ok", "input": '{"page_context":{"page":"HOME"}}'},
        ]
        selected, stats, overview = trace_rca.sample_high_value_roots(roots, limit=4, latency_threshold=8.5, include_synthetic=False)
        sel_ids = {r["traceId"] for r in selected}
        self.assertEqual(overview["real_user_total"], 5)
        self.assertEqual(overview["synthetic_total"], 1)
        self.assertNotIn("syn1", sel_ids)
        self.assertIn("t0_slow", sel_ids)
        self.assertIn("t1_chat", sel_ids)
        # Dedup ensures both u3 and u4 are represented instead of taking two from u3
        self.assertIn("t3_u4_a", sel_ids)
        self.assertEqual(stats["T0_EXPLICIT_ISSUE"]["sampled"], 1)
        self.assertEqual(stats["T1_USER_CHAT"]["sampled"], 1)

    def test_golden_eval_layer1_example(self):
        rc = golden_eval.main([
            "--golden", str(Path(__file__).parent / "golden_cases.example.json"),
            "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
            "--profile", str(Path(__file__).parent / "profile.example.json"),
            "--layer1-only",
        ])
        self.assertEqual(rc, 0)

    def test_render_html_report(self):
        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        sample_result = {
            "trace_id": "abc1234567890",
            "root_id": "root001",
            "root_name": "chat",
            "user_id": "u1",
            "session_id": "s1",
            "sampling_bucket": "T1_USER_CHAT",
            "start_time": "2026-12-24T08:00:00Z",
            "latency_s": 3.5,
            "outcome": "ok",
            "question": "How is my schedule?",
            "root_input": "How is my schedule?",
            "history_turns": [],
            "tools": [{"id": "t1", "name": "search", "level": "DEFAULT", "latency_s": 0.4, "input": "{}", "output": "{}"}],
            "final_output": "Looks good.",
            "has_issue": False,
            "severity": "NONE",
            "primary_category": "OK",
            "remediation_target": "none",
            "issues": [],
        }
        html_out = trace_rca.render_html_report(
            [sample_result],
            taxonomy,
            {
                "report_date": "2026-12-24",
                "env": "production",
                "hours": 24,
                "judge_model": "gpt-4o-mini",
                "trace_ui_url_template": "https://cloud.langfuse.com/trace/{trace_id}",
                "session_ui_url_template": "",
            },
        )
        self.assertIn("agent-trace-rca", html_out)
        self.assertIn("100.0%", html_out)

    def test_demo_mode_offline_end_to_end(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            rc = trace_rca.main(["--demo", "--out-dir", tmpdir])
            self.assertEqual(rc, 0)
            html_file = Path(tmpdir) / "demo-trace-rca.html"
            json_file = Path(tmpdir) / "demo-trace-rca.json"
            self.assertTrue(html_file.exists())
            self.assertTrue(json_file.exists())
            data = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(data["window_overview"]["real_user_total"], 36)
            self.assertEqual(data["window_overview"]["synthetic_total"], 6)
            self.assertEqual(data["summary"]["total"], 24)
            # Both Layer 1 deterministic rules and Layer 2 semantic verdicts should appear
            sources = {iss["source"] for r in data["results"] for iss in r["issues"]}
            self.assertIn("代码规则", sources)
            self.assertIn("AI 裁判", sources)
            self.assertGreaterEqual(data["summary"]["issues"], 6)


if __name__ == "__main__":
    unittest.main()
