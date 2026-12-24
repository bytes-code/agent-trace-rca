import json
import unittest
from pathlib import Path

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

    def test_render_html_report(self):
        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        sample_result = {
            "trace_id": "abc1234567890",
            "root_id": "root001",
            "root_name": "chat",
            "user_id": "u1",
            "session_id": "s1",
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


if __name__ == "__main__":
    unittest.main()
