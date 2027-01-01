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

    def test_stratified_sampler_never_exceeds_limit_when_t0_fills_budget(self):
        roots = [
            # 3 T0 explicit issues
            {"traceId": f"t0_{i}", "id": f"r0_{i}", "name": "chat", "userId": f"u{i}", "startTime": f"2026-12-30T0{i}:00:00Z", "latency": 10.0, "output": "ans", "input": '{"question":"slow"}'}
            for i in range(3)
        ] + [
            # 2 T1 user chats
            {"traceId": f"t1_{i}", "id": f"r1_{i}", "name": "chat", "userId": f"c{i}", "startTime": f"2026-12-30T0{i}:30:00Z", "latency": 2.0, "output": "ans", "input": '{"question":"hi"}'}
            for i in range(2)
        ] + [
            # 5 T2 special paths (slow warn 6.5s page_analysis)
            {"traceId": f"t2_{i}", "id": f"r2_{i}", "name": "chat_page", "userId": f"s{i}", "startTime": f"2026-12-30T0{i}:45:00Z", "latency": 6.5, "output": "ans", "input": '{"page_context":{"page":"HOME"}}'}
            for i in range(5)
        ] + [
            # 5 T3 baseline pages
            {"traceId": f"t3_{i}", "id": f"r3_{i}", "name": "chat_page", "userId": f"b{i}", "startTime": f"2026-12-30T0{i}:50:00Z", "latency": 2.5, "output": "ans", "input": '{"page_context":{"page":"HOME"}}'}
            for i in range(5)
        ]
        # Budget = 4 (with reserve=0): T0 takes 3, T1 takes 1 -> rem=0, T2 must NOT overflow budget!
        selected, stats, _ = trace_rca.sample_high_value_roots(
            roots, limit=4, latency_threshold=8.5, baseline_reserve_ratio=0.0
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(stats["T0_EXPLICIT_ISSUE"]["sampled"], 3)
        self.assertEqual(stats["T1_USER_CHAT"]["sampled"], 1)
        self.assertEqual(stats["T2_COMPLEX_OR_SPECIAL"]["sampled"], 0)
        self.assertEqual(stats["T3_PAGE_BASELINE"]["sampled"], 0)

        # Budget = 6 (with reserve=0): T0=3, T1=2 -> rem=1, T2 must be capped at 1 (not 4)!
        selected6, stats6, _ = trace_rca.sample_high_value_roots(
            roots, limit=6, latency_threshold=8.5, baseline_reserve_ratio=0.0
        )
        self.assertEqual(len(selected6), 6)
        self.assertEqual(stats6["T2_COMPLEX_OR_SPECIAL"]["sampled"], 1)

    def test_classify_traffic_type_substrings(self):
        # Default substrings catch common smoke/canary markers without matching generic words
        self.assertEqual(trace_rca.classify_traffic_type("feature-smoke-1230-1"), "synthetic_check")
        self.assertEqual(trace_rca.classify_traffic_type("u_123", session_id="app_canary_run"), "synthetic_check")
        self.assertEqual(trace_rca.classify_traffic_type("contest_user"), "real_user")
        # Profile synthetic_substrings explicitly overrides defaults (empty list opts out cleanly)
        self.assertEqual(
            trace_rca.classify_traffic_type("feature-smoke-1230-1", profile={"synthetic_substrings": []}),
            "real_user",
        )
        custom_prof = {"synthetic_substrings": ["-loadtest"]}
        self.assertEqual(trace_rca.classify_traffic_type("bot-loadtest-09", profile=custom_prof), "synthetic_check")
        self.assertEqual(trace_rca.classify_traffic_type("feature-smoke-1230-1", profile=custom_prof), "real_user")
        # Passing a bare string instead of list[str] must fail loudly instead of iterating characters
        with self.assertRaises(ValueError):
            trace_rca.classify_traffic_type("normal_user", profile={"synthetic_substrings": "-smoke"})

    def test_merge_attribution_drops_self_contradictory_judge_verdict(self):
        digest = {
            "trace_id": "t_self",
            "root_id": "r_self",
            "root_name": "chat",
            "user_id": "u1",
            "session_id": "s1",
            "start_time": "2026-12-30T01:00:00Z",
            "latency_s": 3.0,
            "outcome": "ok",
            "status_message": "",
            "question": "summary",
            "final_output": "All numbers match.",
            "spans": [],
        }
        contradictory = {
            "reasoning": "Checked all numbers against tool output; no verifiable error.",
            "has_issue": True,
            "severity": "P2",
            "primary_category": "DATA_HALLUCINATION",
            "causal_chain": "All numbers match after verification.",
            "remediation_target": "none",
            "actionable_fix": "",
        }
        merged_clean = trace_rca.merge_attribution(digest, [], contradictory)
        self.assertFalse(merged_clean["has_issue"])
        self.assertEqual(merged_clean["issues"], [])
        self.assertEqual(merged_clean["judge_dropped_reason"], "self_contradictory")
        self.assertIn("no verifiable error", merged_clean["judge_reasoning"])

        # Real issue with concrete remediation target must NOT be dropped (even if wording mentions negation)
        valid_issue = {
            "reasoning": "Score metric was rendered with a percent sign.",
            "has_issue": True,
            "severity": "P2",
            "primary_category": "DATA_HALLUCINATION",
            "causal_chain": "并非无明确可验证错误：把分制指标误写为百分比。",
            "remediation_target": "system_prompt",
            "actionable_fix": "明确禁止加百分号。",
        }
        merged_real = trace_rca.merge_attribution(digest, [], valid_issue)
        self.assertTrue(merged_real["has_issue"])
        self.assertEqual(merged_real["primary_category"], "DATA_HALLUCINATION")
        self.assertNotIn("judge_dropped_reason", merged_real)

    def test_judge_reasoning_first_parse_and_report_compatibility(self):
        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        digest = {
            "trace_id": "t_reason_001",
            "root_id": "r_reason_001",
            "root_name": "chat",
            "user_id": "u_demo",
            "session_id": "s_demo",
            "sampling_bucket": "T1_USER_CHAT",
            "start_time": "2026-12-30T08:00:00Z",
            "latency_s": 2.4,
            "outcome": "ok",
            "status_message": "",
            "question": "Check my order",
            "final_output": "Your order was refunded yesterday.",
            "spans": [],
        }
        judge_out = {
            "reasoning": "Tool returned status=pending, not refunded; final answer fabricated a refund.",
            "has_issue": True,
            "severity": "P0",
            "primary_category": "DATA_HALLUCINATION",
            "secondary_categories": [],
            "first_failure_span_id": "r_reason_001",
            "first_failure_span_name": "answer_llm",
            "causal_chain": "工具显示订单为待处理，回答却编造了已退款。",
            "remediation_target": "system_prompt",
            "actionable_fix": "严格按工具返回状态作答。",
            "confidence": 0.96,
        }
        merged = trace_rca.merge_attribution(digest, [], judge_out)
        self.assertTrue(merged["has_issue"])
        self.assertEqual(merged["primary_category"], "DATA_HALLUCINATION")
        self.assertIn("status=pending", merged["judge_reasoning"])
        html_out = trace_rca.render_html_report(
            [merged],
            taxonomy,
            {
                "report_date": "2026-12-31",
                "env": "production",
                "hours": 24,
                "judge_model": "gpt-4o-mini",
                "trace_ui_url_template": "",
                "session_ui_url_template": "",
            },
        )
        self.assertIn("t_reason_001"[:8], html_out)
        self.assertIn("工具显示订单为待处理", html_out)

    def test_baseline_reserve_protects_t3_and_chat_when_t0_spikes(self):
        # 10 explicit errors + 6 normal baseline pages, limit=10, default reserve=0.2 -> T3 must keep 2 slots!
        roots = [
            {"traceId": f"t0_{i}", "id": f"r0_{i}", "name": "chat", "userId": f"u{i}", "startTime": f"2026-12-30T0{i}:00:00Z", "latency": 12.0, "output": "ans", "input": '{"question":"slow"}'}
            for i in range(10)
        ] + [
            {"traceId": f"t3_{i}", "id": f"r3_{i}", "name": "chat_page", "userId": f"b{i}", "startTime": f"2026-12-30T1{i}:00:00Z", "latency": 2.0, "output": "ok", "input": '{"page_context":{"page":"HOME"}}'}
            for i in range(6)
        ]
        selected, stats, _ = trace_rca.sample_high_value_roots(roots, limit=10, latency_threshold=8.5)
        self.assertEqual(len(selected), 10)
        self.assertEqual(stats["T3_PAGE_BASELINE"]["sampled"], 2)
        self.assertEqual(stats["T0_EXPLICIT_ISSUE"]["sampled"], 8)

        # Pure chat app (no T3 pool): reserve protects T1 normal chats when T0 spikes!
        chat_only_roots = [
            {"traceId": f"t0_{i}", "id": f"r0_{i}", "name": "chat", "userId": f"u{i}", "startTime": f"2026-12-30T0{i}:00:00Z", "latency": 12.0, "output": "ans", "input": '{"question":"slow"}'}
            for i in range(10)
        ] + [
            {"traceId": f"t1_{i}", "id": f"r1_{i}", "name": "chat", "userId": f"c{i}", "startTime": f"2026-12-30T1{i}:00:00Z", "latency": 2.0, "output": "ok", "input": '{"question":"hi"}'}
            for i in range(5)
        ]
        sel_chat, stats_chat, _ = trace_rca.sample_high_value_roots(chat_only_roots, limit=10, latency_threshold=8.5)
        self.assertEqual(len(sel_chat), 10)
        self.assertEqual(stats_chat["T1_USER_CHAT"]["sampled"], 2)
        self.assertEqual(stats_chat["T0_EXPLICIT_ISSUE"]["sampled"], 8)

        with self.assertRaises(ValueError):
            trace_rca.sample_high_value_roots(roots, limit=10, baseline_reserve_ratio=-0.1)
        with self.assertRaises(ValueError):
            trace_rca.sample_high_value_roots(roots, limit=10, baseline_reserve_ratio=0.9)

    def test_weighted_global_rate_and_partial_coverage(self):
        buckets = [
            {"bucket": "T0_EXPLICIT_ISSUE", "pool": 10, "sampled": 10, "issues": 10, "issue_rate_pct": 100.0},
            {"bucket": "T1_USER_CHAT", "pool": 0, "sampled": 0, "issues": 0, "issue_rate_pct": 0.0},
            {"bucket": "T2_COMPLEX_OR_SPECIAL", "pool": 0, "sampled": 0, "issues": 0, "issue_rate_pct": 0.0},
            {"bucket": "T3_PAGE_BASELINE", "pool": 90, "sampled": 10, "issues": 0, "issue_rate_pct": 0.0},
            {"bucket": "T4_SYNTHETIC_CHECK", "pool": 50, "sampled": 0, "issues": 0, "issue_rate_pct": 0.0},
        ]
        est = trace_rca.compute_weighted_global_estimate(buckets)
        self.assertEqual(est["real_user_pool"], 100)
        self.assertEqual(est["coverage_pct"], 100.0)
        self.assertAlmostEqual(est["weighted_issue_rate_pct"], 10.0, places=1)
        self.assertEqual(est["unsampled_buckets"], [])

        # Partial coverage: T3 pool=90 not sampled -> must report 10% coverage, never silently assume 0%
        partial_buckets = [
            {"bucket": "T0_EXPLICIT_ISSUE", "pool": 10, "sampled": 10, "issues": 10, "issue_rate_pct": 100.0},
            {"bucket": "T3_PAGE_BASELINE", "pool": 90, "sampled": 0, "issues": 0, "issue_rate_pct": 0.0},
        ]
        est_p = trace_rca.compute_weighted_global_estimate(partial_buckets)
        self.assertEqual(est_p["coverage_pct"], 10.0)
        self.assertEqual(est_p["unsampled_buckets"], ["T3_PAGE_BASELINE"])

    def test_two_stage_cascade_judge_escalation_overturn_gray_zone_and_failsafe(self):
        class FakeJudge:
            def __init__(self, model: str, responses: dict[str, dict | Exception]):
                self.model = model
                self.responses = responses
                self.calls: list[str] = []

            def judge_trace(self, taxonomy, trace_digest, code_findings, profile=None):
                tid = trace_digest["trace_id"]
                self.calls.append(tid)
                resp = self.responses[tid]
                if isinstance(resp, Exception):
                    raise resp
                return resp

        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        base_digest = {
            "root_id": "r1", "root_name": "chat", "user_id": "u1", "session_id": "s1",
            "start_time": "2026-12-31T01:00:00Z", "latency_s": 2.0, "outcome": "ok",
            "status_message": "", "question": "hi", "final_output": "hello", "spans": [],
        }
        s1 = FakeJudge("gpt-4o-mini", {
            "t_pass": {"reasoning": "ok", "has_issue": False, "severity": "NONE", "primary_category": "OK", "confidence": 0.95},
            "t_fp": {"reasoning": "looks wrong", "has_issue": True, "severity": "P1", "primary_category": "DATA_HALLUCINATION", "causal_chain": "bad", "remediation_target": "system_prompt", "actionable_fix": "fix", "confidence": 0.82},
            "t_gray": {"reasoning": "unsure", "has_issue": False, "severity": "NONE", "primary_category": "OK", "confidence": 0.55},
            "t_err": {"reasoning": "flag", "has_issue": True, "severity": "P0", "primary_category": "DATA_HALLUCINATION", "causal_chain": "bad", "remediation_target": "system_prompt", "actionable_fix": "fix", "confidence": 0.90},
        })
        s2 = FakeJudge("claude-sonnet-4-5", {
            "t_fp": {"reasoning": "actually matches tool output", "has_issue": False, "severity": "NONE", "primary_category": "OK", "confidence": 0.96},
            "t_gray": {"reasoning": "missed refund mismatch", "has_issue": True, "severity": "P0", "primary_category": "DATA_HALLUCINATION", "causal_chain": "refund mismatch", "remediation_target": "system_prompt", "actionable_fix": "fix refund", "confidence": 0.93},
            "t_err": RuntimeError("verifier timeout"),
        })
        cascade = trace_rca.CascadeJudge(s1, s2, gray_zone_threshold=0.75)
        self.assertFalse(cascade.same_family_warning)
        self.assertTrue(trace_rca.CascadeJudge(s1, FakeJudge("gpt-5", {})).same_family_warning)

        # 1. High-conf OK -> Stage 2 skipped
        v_pass, audit_pass = cascade.judge_trace_with_audit(taxonomy, {**base_digest, "trace_id": "t_pass"}, [])
        self.assertFalse(v_pass["has_issue"])
        self.assertFalse(audit_pass["escalated"])
        self.assertEqual(audit_pass["outcome"], "stage1_pass")
        self.assertNotIn("t_pass", s2.calls)

        # 2. Stage 1 FP overturned by Stage 2
        v_fp, audit_fp = cascade.judge_trace_with_audit(taxonomy, {**base_digest, "trace_id": "t_fp"}, [])
        self.assertFalse(v_fp["has_issue"])
        self.assertTrue(audit_fp["escalated"])
        self.assertTrue(audit_fp["disagreement"])
        self.assertEqual(audit_fp["outcome"], "stage2_overturned_fp")

        # 3. Gray-zone FN caught by Stage 2
        v_gray, audit_gray = cascade.judge_trace_with_audit(taxonomy, {**base_digest, "trace_id": "t_gray"}, [])
        self.assertTrue(v_gray["has_issue"])
        self.assertEqual(v_gray["severity"], "P0")
        self.assertTrue(audit_gray["disagreement"])
        self.assertEqual(audit_gray["outcome"], "stage2_caught_gray_fn")

        # 4. Stage 2 API error -> fail-safe keeps Stage 1 P0 verdict
        v_err, audit_err = cascade.judge_trace_with_audit(taxonomy, {**base_digest, "trace_id": "t_err"}, [])
        self.assertTrue(v_err["has_issue"])
        self.assertEqual(audit_err["outcome"], "stage2_error_fallback")

    def test_export_golden_drafts_redaction_and_unreviewed_gate(self):
        import tempfile

        results = [
            {
                "trace_id": "real_tid_disagree", "root_id": "r1", "root_name": "chat",
                "user_id": "alice@example.com", "session_id": "sess_secret_99",
                "sampling_bucket": "T1_USER_CHAT", "start_time": "2026-12-31T01:00:00Z",
                "latency_s": 2.3, "outcome": "ok",
                "question": "Email alice@example.com with key sk-proj-1234567890abcdef123456",
                "final_output": "Sent to alice@example.com",
                "has_issue": False, "severity": "NONE", "primary_category": "OK", "issues": [],
                "cascade_audit": {"disagreement": True, "outcome": "stage2_overturned_fp", "stage1_primary": "DATA_HALLUCINATION", "stage2_primary": "OK"},
            },
            {
                "trace_id": "real_tid_p0", "root_id": "r2", "root_name": "chat",
                "user_id": "u_real_2", "session_id": "s_real_2",
                "sampling_bucket": "T1_USER_CHAT", "start_time": "2026-12-31T02:00:00Z",
                "latency_s": 3.0, "outcome": "ok", "question": "Check refund",
                "final_output": "Full refund $129",
                "has_issue": True, "severity": "P0", "primary_category": "DATA_HALLUCINATION",
                "issues": [{"source": "AI 裁判", "category": "DATA_HALLUCINATION", "severity": "P0"}],
            },
            {
                "trace_id": "real_tid_ok", "root_id": "r3", "root_name": "chat_page",
                "user_id": "u_real_3", "session_id": "s_real_3",
                "sampling_bucket": "T3_PAGE_BASELINE", "start_time": "2026-12-31T03:00:00Z",
                "latency_s": 1.8, "outcome": "ok", "question": "Summary",
                "final_output": "All good",
                "has_issue": False, "severity": "NONE", "primary_category": "OK", "issues": [],
            },
        ]
        digests_by_id = {
            r["trace_id"]: {
                "trace_id": r["trace_id"], "root_id": r["root_id"], "root_name": r["root_name"],
                "user_id": r["user_id"], "session_id": r["session_id"], "start_time": r["start_time"],
                "latency_s": r["latency_s"], "outcome": r["outcome"], "status_message": "",
                "question": r["question"], "final_output": r["final_output"], "spans": [],
            }
            for r in results
        }
        pack = trace_rca.build_golden_draft_pack(results, digests_by_id, max_cases=10)
        self.assertEqual(len(pack["cases"]), 3)
        # Disagreement case must be prioritized first!
        self.assertEqual(pack["cases"][0]["draft_reason"], "cascade_disagreement")
        self.assertEqual(pack["cases"][0]["review_status"], "PENDING_HUMAN_REVIEW")
        # PII & API keys must be scrubbed
        d0 = pack["cases"][0]["digest"]
        self.assertNotIn("alice@example.com", d0["user_id"])
        self.assertNotIn("alice@example.com", d0["question"])
        self.assertNotIn("sk-proj-1234567890abcdef123456", d0["question"])

        # golden_eval.py MUST refuse unreviewed drafts!
        with tempfile.TemporaryDirectory() as tmpdir:
            draft_path = Path(tmpdir) / "drafts.json"
            draft_path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
            rc_unreviewed = golden_eval.main([
                "--golden", str(draft_path),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--layer1-only",
            ])
            self.assertNotEqual(rc_unreviewed, 0)

            # Once human approves a case and fills expected, golden_eval accepts it
            pack["cases"] = [pack["cases"][2]]
            pack["cases"][0]["review_status"] = "APPROVED"
            pack["cases"][0]["expected"]["has_issue"] = False
            pack["cases"][0]["expected"]["primary_category"] = "OK"
            draft_path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
            rc_approved = golden_eval.main([
                "--golden", str(draft_path),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--layer1-only",
            ])
            self.assertEqual(rc_approved, 0)

    def test_rogan_gladen_calibration_and_drift_detection(self):
        # Textbook Rogan-Gladen: raw=11.6%, TPR=0.90, TNR=0.90 -> true=2.0%
        cal_data = {
            "tpr": 0.90,
            "tnr": 0.90,
            "pos_count": 100,
            "neg_count": 100,
            "judge_model": "gpt-4o-mini",
            "verifier_model": "",
            "taxonomy_version": "v1.5",
            "calibrated_at": "2026-12-30T00:00:00Z",
        }
        res = trace_rca.calibrate_issue_rate(
            raw_rate_pct=11.6,
            calibration_data=cal_data,
            current_judge_model="gpt-4o-mini",
            current_verifier_model="",
            current_taxonomy_version="v1.5",
            now_utc=trace_rca.datetime(2026, 12, 31, 0, 0, tzinfo=trace_rca.timezone.utc),
        )
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["calibrated_rate_pct"], 2.0, places=1)
        self.assertFalse(res["is_stale"])
        self.assertEqual(res["drift_warnings"], [])

        # Noise-floor clamp: raw 5.0% < 10% FPR -> clamps to 0.0%
        res_low = trace_rca.calibrate_issue_rate(5.0, cal_data, "gpt-4o-mini", "", "v1.5",
            now_utc=trace_rca.datetime(2026, 12, 31, 0, 0, tzinfo=trace_rca.timezone.utc))
        self.assertEqual(res_low["calibrated_rate_pct"], 0.0)
        self.assertTrue(res_low["clamped_low"])

        # Broken coin-flip judge (TPR=0.5, TNR=0.5) -> uncalibratable (no ZeroDivisionError)
        bad_cal = {**cal_data, "tpr": 0.5, "tnr": 0.5}
        res_bad = trace_rca.calibrate_issue_rate(10.0, bad_cal, "gpt-4o-mini", "", "v1.5")
        self.assertEqual(res_bad["status"], "uncalibratable")

        # Drift warnings: model changed + >30 days old
        res_drift = trace_rca.calibrate_issue_rate(
            11.6,
            {**cal_data, "calibrated_at": "2026-10-01T00:00:00Z"},
            current_judge_model="gpt-5-mini",
            current_verifier_model="",
            current_taxonomy_version="v1.6",
            now_utc=trace_rca.datetime(2026, 12, 31, 0, 0, tzinfo=trace_rca.timezone.utc),
        )
        self.assertTrue(res_drift["is_stale"])
        self.assertGreaterEqual(len(res_drift["drift_warnings"]), 3)

    def test_v2_end_to_end_calibration_and_golden_draft_cli(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_file = tmp / "calibration.json"
            draft_file = tmp / "golden_drafts.json"

            # 1. Save calibration JSON from golden_eval.py
            rc_cal = golden_eval.main([
                "--golden", str(Path(__file__).parent / "golden_cases.example.json"),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--profile", str(Path(__file__).parent / "profile.example.json"),
                "--layer1-only",
                "--save-calibration", str(cal_file),
            ])
            self.assertEqual(rc_cal, 0)
            self.assertTrue(cal_file.exists())
            cal_json = json.loads(cal_file.read_text(encoding="utf-8"))
            self.assertEqual(cal_json["tpr"], 1.0)
            self.assertEqual(cal_json["tnr"], 1.0)

            # 2. Run --demo with --calibration-file and --export-golden-drafts
            rc_demo = trace_rca.main([
                "--demo",
                "--out-dir", str(tmp),
                "--calibration-file", str(cal_file),
                "--export-golden-drafts", str(draft_file),
                "--golden-drafts-limit", "8",
            ])
            self.assertEqual(rc_demo, 0)
            self.assertTrue(draft_file.exists())

            report_json = json.loads((tmp / "demo-trace-rca.json").read_text(encoding="utf-8"))
            report_html = (tmp / "demo-trace-rca.html").read_text(encoding="utf-8")
            self.assertEqual(report_json["weighted_estimate"]["coverage_pct"], 100.0)
            self.assertEqual(report_json["calibration_estimate"]["status"], "ok")
            self.assertIn("校准后估计真实异常率", report_html)

            drafts = json.loads(draft_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(drafts["cases"]), 4)
            self.assertTrue(all(c["review_status"] == "PENDING_HUMAN_REVIEW" for c in drafts["cases"]))

            # 3. Exported unreviewed drafts must be rejected by golden_eval.py
            rc_reject = golden_eval.main([
                "--golden", str(draft_file),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--layer1-only",
            ])
            self.assertNotEqual(rc_reject, 0)

    def test_p1_1_draft_span_id_pseudonymization_preserves_layer1_root_match(self):
        orig_digest = {
            "trace_id": "trace_real_abc999",
            "root_id": "obs_real_root_999",
            "root_name": "POST /api/chat",
            "user_id": "usr_8f3a9c21",
            "session_id": "sess_xyz_777",
            "start_time": "2026-12-31T01:00:00Z",
            "latency_s": 2.1,
            "outcome": "ok",
            "status_message": "",
            "question": "Check account usr_8f3a9c21",
            "final_output": "All good.",
            "llm_context": [{"role": "user", "content": "session=sess_xyz_777 user=usr_8f3a9c21"}],
            "spans": [
                {"id": "obs_real_root_999", "type": "SPAN", "name": "POST /api/chat", "level": "ERROR", "latency_s": 2.1, "input": "usr_8f3a9c21", "output": "ok"},
                {"id": "obs_real_tool_888", "type": "TOOL", "name": "get_profile", "level": "DEFAULT", "latency_s": 0.3, "input": '{"uid":"usr_8f3a9c21"}', "output": "ok"},
            ],
        }
        results = [{
            "trace_id": "trace_real_abc999",
            "sampling_bucket": "T3_PAGE_BASELINE",
            "has_issue": False,
            "severity": "NONE",
            "primary_category": "OK",
            "issues": [],
        }]
        pack = trace_rca.build_golden_draft_pack(results, {"trace_real_abc999": orig_digest}, max_cases=5)
        raw_dump = json.dumps(pack, ensure_ascii=False)
        for leak in ("trace_real_abc999", "obs_real_root_999", "obs_real_tool_888", "usr_8f3a9c21", "sess_xyz_777"):
            self.assertNotIn(leak, raw_dump)
        draft_digest = pack["cases"][0]["digest"]
        self.assertEqual(draft_digest["spans"][0]["id"], draft_digest["root_id"])
        # Layer 1 must treat root consistently (must NOT misclassify root POST /api/chat as tool error)
        self.assertEqual(
            trace_rca.run_layer1_rules(orig_digest),
            trace_rca.run_layer1_rules(draft_digest),
        )

    def test_p1_2_secret_redaction_covers_mainstream_key_formats(self):
        secrets = [
            "sk-lf-12345678-1234-1234-1234-1234567890ab",
            "pk-lf-abcdef12-3456-7890-abcd-ef1234567890",
            "sk-ant-api03-abcdef1234567890_XYZ-12345678",
            "sk-proj-abc123456_def789012345_tail999",
            "AKIAIOSFODNN7EXAMPLE",
            "ghp_1234567890abcdefghij1234567890",
            "Bearer eyJhbGciOiJIUzI1NiJ9.payload123.sig456",
        ]
        sample = " | ".join(secrets)
        redacted = trace_rca.redact_sensitive_text(sample)
        for sec in secrets:
            self.assertNotIn(sec, redacted)
        self.assertNotIn("tail999", redacted)
        self.assertNotIn("1234567890ab", redacted)

    def test_p1_3_p1_5_p2_2_report_banners_and_skip_judge_mode_drift(self):
        cal_judge = {
            "mode": "single_judge",
            "tpr": 0.90,
            "tnr": 0.90,
            "pos_count": 50,
            "neg_count": 50,
            "judge_model": "gpt-4o-mini",
            "verifier_model": "",
            "taxonomy_version": "v1.5",
            "calibrated_at": "2026-12-30T00:00:00Z",
        }
        # Applying judge-mode calibration to --skip-judge MUST trigger drift warning
        res_skip = trace_rca.calibrate_issue_rate(
            raw_rate_pct=11.6,
            calibration_data=cal_judge,
            current_judge_model="SKIP",
            current_verifier_model="",
            current_taxonomy_version="v1.5",
            current_mode="layer1_only",
            now_utc=trace_rca.datetime(2026, 12, 31, 0, 0, tzinfo=trace_rca.timezone.utc),
        )
        self.assertTrue(res_skip["is_stale"])
        self.assertTrue(any("运行模式不一致" in w for w in res_skip["drift_warnings"]))
        self.assertTrue(any("裁判模型已变更" in w for w in res_skip["drift_warnings"]))

        # Uncalibratable & Stage-2 error_fallback MUST render visibly in HTML
        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        uncal = trace_rca.calibrate_issue_rate(
            10.0, {**cal_judge, "tpr": 0.5, "tnr": 0.5}, "gpt-4o-mini", "", "v1.5"
        )
        html_out = trace_rca.render_html_report(
            [],
            taxonomy,
            {"report_date": "2026-12-31", "env": "prod", "hours": 24, "judge_model": "gpt-4o-mini -> claude-sonnet-4-5"},
            calibration_estimate=uncal,
            cascade_summary={
                "enabled": True, "stage1_model": "gpt-4o-mini", "stage2_model": "claude-sonnet-4-5",
                "stage1_family": "openai", "stage2_family": "anthropic", "same_family_warning": False,
                "stage1_total": 10, "escalated": 3, "overturned_fp": 0, "caught_gray_fn": 0,
                "disagreements": 0, "error_fallback": 2,
            },
        )
        self.assertIn("二级复核裁判异常降级", html_out)
        self.assertIn("统计校准未生效", html_out)

    def test_p1_4_p2_1_p2_2_golden_eval_binary_tpr_and_subset_guard(self):
        import tempfile

        golden_doc = {
            "version": "v-test",
            "cases": [
                {
                    "case_id": "POS_JUDGE_ONLY",
                    "polarity": "positive",
                    "check_layer": "judge",
                    "expected": {"has_issue": True, "primary_category": "DATA_HALLUCINATION", "must_include_categories": [], "forbidden_categories": []},
                    "digest": {
                        "trace_id": "t1", "root_id": "r1", "root_name": "chat", "user_id": "u1", "session_id": "s1",
                        "start_time": "2026-12-31T01:00:00Z", "latency_s": 1.5, "outcome": "ok", "status_message": "",
                        "question": "q", "final_output": "looks normal to layer1", "spans": [],
                    },
                },
                {
                    "case_id": "NEG_HEALTHY",
                    "polarity": "negative",
                    "check_layer": "both",
                    "expected": {"has_issue": False, "primary_category": "OK", "must_include_categories": [], "forbidden_categories": []},
                    "digest": {
                        "trace_id": "t2", "root_id": "r2", "root_name": "chat", "user_id": "u2", "session_id": "s2",
                        "start_time": "2026-12-31T02:00:00Z", "latency_s": 1.5, "outcome": "ok", "status_message": "",
                        "question": "q", "final_output": "all fine", "spans": [],
                    },
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            g_path = tmp / "g.json"
            cal_path = tmp / "cal.json"
            g_path.write_text(json.dumps(golden_doc, ensure_ascii=False), encoding="utf-8")

            # Layer1-only cannot catch POS_JUDGE_ONLY -> binary TPR MUST be 0.0 (not inflated to 1.0!)
            rc = golden_eval.main([
                "--golden", str(g_path),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--layer1-only",
                "--save-calibration", str(cal_path),
            ])
            self.assertEqual(rc, 0)
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            self.assertEqual(cal["tpr"], 0.0)
            self.assertEqual(cal["tnr"], 1.0)

            # Subset --case + --save-calibration MUST be refused
            cal_sub = tmp / "cal_sub.json"
            rc_sub = golden_eval.main([
                "--golden", str(g_path),
                "--taxonomy", str(Path(__file__).parent / "taxonomy.example.json"),
                "--layer1-only",
                "--case", "POS_JUDGE_ONLY",
                "--save-calibration", str(cal_sub),
            ])
            self.assertNotEqual(rc_sub, 0)
            self.assertFalse(cal_sub.exists())

    def test_high_latency_penetrates_agent_wrapper_to_leaf_span(self):
        # AGENT wrapper (14.0s) wraps TOOL (5.3s) and GENERATION (8.2s) -> must attribute to leaf GENERATION, not wrapper
        digest = {
            "root_id": "r1",
            "root_name": "chat",
            "outcome": "ok",
            "status_message": "",
            "latency_s": 14.2,
            "final_output": "done",
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 14.2},
                {"id": "s_agent", "type": "AGENT", "name": "answer", "level": "DEFAULT", "latency_s": 14.0},
                {"id": "s_tool", "type": "TOOL", "name": "fetch_history", "level": "DEFAULT", "latency_s": 5.3},
                {"id": "s_llm", "type": "GENERATION", "name": "answer_llm", "level": "DEFAULT", "latency_s": 8.2},
            ],
        }
        findings = trace_rca.run_layer1_rules(digest, latency_threshold=8.5)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["category"], "HIGH_LATENCY_BOTTLENECK")
        self.assertEqual(findings[0]["first_failure_span_name"], "answer_llm")
        self.assertEqual(findings[0]["first_failure_span_id"], "s_llm")

        # OpenInference mixed TOOL(1.0s) + LLM(10.0s) -> must pick LLM, NOT TOOL!
        digest_oi = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 14.2},
                {"id": "s_chain", "type": "CHAIN", "name": "agent_chain", "level": "DEFAULT", "latency_s": 13.8},
                {"id": "s_tool", "type": "TOOL", "name": "lookup_user", "level": "DEFAULT", "latency_s": 1.0},
                {"id": "s_llm", "type": "LLM", "name": "gpt_completion", "level": "DEFAULT", "latency_s": 10.0},
            ],
        }
        f_oi = trace_rca.run_layer1_rules(digest_oi, latency_threshold=8.5)
        self.assertEqual(f_oi[0]["first_failure_span_name"], "gpt_completion")
        self.assertEqual(f_oi[0]["first_failure_span_id"], "s_llm")

        # Legacy Langfuse SPAN tool (10.0s) vs GENERATION (2.0s) without parent_id -> must pick SPAN tool!
        digest_legacy_span = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 14.2},
                {"id": "s_agent", "type": "AGENT", "name": "answer", "level": "DEFAULT", "latency_s": 13.5},
                {"id": "s_span_tool", "type": "SPAN", "name": "db_query_tool", "level": "DEFAULT", "latency_s": 10.0},
                {"id": "s_gen", "type": "GENERATION", "name": "answer_llm", "level": "DEFAULT", "latency_s": 2.0},
            ],
        }
        f_leg = trace_rca.run_layer1_rules(digest_legacy_span, latency_threshold=8.5)
        self.assertEqual(f_leg[0]["first_failure_span_name"], "db_query_tool")
        self.assertEqual(f_leg[0]["first_failure_span_id"], "s_span_tool")

        # Structural parent_id tree: wrapper SPAN (13s) has child SPAN tool (10s) and GENERATION (2s) -> must skip parent wrapper SPAN and pick leaf SPAN tool!
        digest_tree = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 14.2},
                {"id": "s_wrap", "parent_id": "r1", "type": "SPAN", "name": "orchestrator_step", "level": "DEFAULT", "latency_s": 13.0},
                {"id": "s_leaf_span", "parent_id": "s_wrap", "type": "SPAN", "name": "slow_http_span", "level": "DEFAULT", "latency_s": 10.0},
                {"id": "s_leaf_gen", "parent_id": "s_wrap", "type": "GENERATION", "name": "answer_llm", "level": "DEFAULT", "latency_s": 2.0},
            ],
        }
        f_tree = trace_rca.run_layer1_rules(digest_tree, latency_threshold=8.5)
        self.assertEqual(f_tree[0]["first_failure_span_name"], "slow_http_span")
        self.assertEqual(f_tree[0]["first_failure_span_id"], "s_leaf_span")

        # Critical-path self-time: slow TOOL (10.0s) with short child EVENT (0s) / http_get (0.1s) vs sibling GENERATION (2.0s)
        # MUST stop at slow_search_tool (self_time=9.9s >> 0.1s), NOT misattribute to answer_llm (2.0s)!
        digest_slow_with_tiny_child = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 12.5},
                {"id": "s_agent", "parent_id": "r1", "type": "AGENT", "name": "answer", "level": "DEFAULT", "latency_s": 12.4},
                {"id": "s_tool", "parent_id": "s_agent", "type": "TOOL", "name": "slow_search_tool", "level": "DEFAULT", "latency_s": 10.0},
                {"id": "s_sub_http", "parent_id": "s_tool", "type": "SPAN", "name": "http_get", "level": "DEFAULT", "latency_s": 0.1},
                {"id": "s_sub_evt", "parent_id": "s_tool", "type": "EVENT", "name": "cache_miss", "level": "DEFAULT", "latency_s": 0.0},
                {"id": "s_gen", "parent_id": "s_agent", "type": "GENERATION", "name": "answer_llm", "level": "DEFAULT", "latency_s": 2.0},
            ],
        }
        f_tiny_child = trace_rca.run_layer1_rules(digest_slow_with_tiny_child, latency_threshold=8.5)
        self.assertEqual(f_tiny_child[0]["first_failure_span_name"], "slow_search_tool")
        self.assertEqual(f_tiny_child[0]["first_failure_span_id"], "s_tool")

        # Multi-level critical-path drill-down: AGENT (12.5s) -> TOOL (10.0s) -> deep_rpc (9.5s) + fast_log (0.1s)
        digest_deep_cp = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 12.5},
                {"id": "s_agent", "parent_id": "r1", "type": "AGENT", "name": "answer", "level": "DEFAULT", "latency_s": 12.4},
                {"id": "s_tool", "parent_id": "s_agent", "type": "TOOL", "name": "wrapper_tool", "level": "DEFAULT", "latency_s": 10.0},
                {"id": "s_rpc", "parent_id": "s_tool", "type": "SPAN", "name": "grpc/deep_rpc", "level": "DEFAULT", "latency_s": 9.5},
                {"id": "s_log", "parent_id": "s_tool", "type": "EVENT", "name": "fast_log", "level": "DEFAULT", "latency_s": 0.1},
                {"id": "s_gen", "parent_id": "s_agent", "type": "GENERATION", "name": "answer_llm", "level": "DEFAULT", "latency_s": 2.0},
            ],
        }
        f_deep = trace_rca.run_layer1_rules(digest_deep_cp, latency_threshold=8.5)
        self.assertEqual(f_deep[0]["first_failure_span_name"], "grpc/deep_rpc")
        self.assertEqual(f_deep[0]["first_failure_span_id"], "s_rpc")

        # When no leaf spans exist (wrappers only), safely falls back to slowest non-root span
        digest_no_leaf = {
            **digest,
            "spans": [
                {"id": "r1", "type": "SPAN", "name": "chat", "level": "DEFAULT", "latency_s": 14.2},
                {"id": "s_agent", "type": "AGENT", "name": "answer", "level": "DEFAULT", "latency_s": 14.0},
            ],
        }
        f2 = trace_rca.run_layer1_rules(digest_no_leaf, latency_threshold=8.5)
        self.assertEqual(f2[0]["first_failure_span_name"], "answer")

    def test_multilabel_clustering_root_cause_priority_unique_users_and_outliers(self):
        cat_map = {
            "HIGH_LATENCY_BOTTLENECK": "高延迟体验瓶颈",
            "DATA_HALLUCINATION": "数据幻觉或事实矛盾",
            "SKILL_OR_TOOL_WASTE": "技能或工具浪费",
            "TOOL_OR_BACKEND_ERROR": "工具报错",
            "SYCOPHANCY_OR_CONTRADICTION": "逢迎矛盾",
        }
        # 5 latency-only traces all from 1 heavy user u_heavy; 2 of them ALSO have SKILL_OR_TOOL_WASTE
        issues = []
        for i in range(5):
            iss_list = [
                {
                    "source": "代码规则", "category": "HIGH_LATENCY_BOTTLENECK", "severity": "P2",
                    "first_failure_span_name": "fetch_history", "causal_chain": "耗时超阈值",
                    "remediation_target": "backend_code",
                }
            ]
            if i < 2:
                iss_list.append({
                    "source": "AI 裁判", "category": "SKILL_OR_TOOL_WASTE", "severity": "P2",
                    "first_failure_span_name": "skill", "causal_chain": "空触发分析技能",
                    "remediation_target": "skill_prompt",
                })
            issues.append({
                "trace_id": f"lat_{i}", "root_id": f"rl_{i}", "user_id": "u_heavy",
                "traffic_type": "real_user", "has_issue": True, "severity": "P2",
                "primary_category": "HIGH_LATENCY_BOTTLENECK", "remediation_target": "backend_code",
                "issues": iss_list, "tools": [],
            })
        # 3 hallucinations across 3 distinct real users (u1, u2, u3)
        for idx, uid in enumerate(("u1", "u2", "u3")):
            issues.append({
                "trace_id": f"hal_{idx}", "root_id": f"rh_{idx}", "user_id": uid,
                "traffic_type": "real_user", "has_issue": True, "severity": "P2",
                "primary_category": "DATA_HALLUCINATION", "remediation_target": "system_prompt",
                "issues": [{
                    "source": "AI 裁判", "category": "DATA_HALLUCINATION", "severity": "P2",
                    "first_failure_span_name": "answer_llm", "causal_chain": "事实矛盾",
                    "remediation_target": "system_prompt",
                }],
                "tools": [],
            })
        # 1 P0 single trace (must stay in systemic clusters, not demoted to outliers!)
        issues.append({
            "trace_id": "p0_once", "root_id": "rp0", "user_id": "u_p0",
            "traffic_type": "real_user", "has_issue": True, "severity": "P0",
            "primary_category": "TOOL_OR_BACKEND_ERROR", "remediation_target": "backend_code",
            "issues": [{
                "source": "代码规则", "category": "TOOL_OR_BACKEND_ERROR", "severity": "P0",
                "first_failure_span_name": "billing_rpc", "causal_chain": "RPC 500",
                "remediation_target": "backend_code",
            }],
            "tools": [],
        })
        # 1 P2 one-off sycophancy (must be isolated into outliers!)
        issues.append({
            "trace_id": "syc_once", "root_id": "rsyc", "user_id": "u_syc",
            "traffic_type": "real_user", "has_issue": True, "severity": "P2",
            "primary_category": "SYCOPHANCY_OR_CONTRADICTION", "remediation_target": "system_prompt",
            "issues": [{
                "source": "AI 裁判", "category": "SYCOPHANCY_OR_CONTRADICTION", "severity": "P2",
                "first_failure_span_name": "answer_llm", "causal_chain": "无故道歉",
                "remediation_target": "system_prompt",
            }],
            "tools": [],
        })

        pack = trace_rca.build_cluster_analysis(issues, cat_map, min_cluster_size=2)
        clusters = pack["clusters"]
        outliers = pack["outliers"]
        keys = [c["key"] for c in clusters]

        # Multi-label: SKILL_OR_TOOL_WASTE must NOT be swallowed by HIGH_LATENCY_BOTTLENECK
        self.assertIn("SKILL_OR_TOOL_WASTE:skill", keys)
        # Single-off P0 stays in systemic clusters; single-off P2 moves to outliers
        self.assertEqual(clusters[0]["severity"], "P0")
        self.assertEqual([o["key"] for o in outliers], ["SYCOPHANCY_OR_CONTRADICTION:answer_llm"])
        # Among P2 clusters: root_cause (DATA_HALLUCINATION 3 users > SKILL_OR_TOOL_WASTE 1 user) ranks before symptom (HIGH_LATENCY 1 user x 5)
        p2_clusters = [c for c in clusters if c["severity"] == "P2"]
        self.assertEqual(p2_clusters[0]["key"], "DATA_HALLUCINATION:answer_llm")
        self.assertEqual(p2_clusters[0]["unique_user_count"], 3)
        self.assertEqual(p2_clusters[1]["key"], "SKILL_OR_TOOL_WASTE:skill")
        self.assertEqual(p2_clusters[1]["issue_role"], "root_cause")
        self.assertEqual(p2_clusters[2]["key"], "HIGH_LATENCY:fetch_history")
        self.assertEqual(p2_clusters[2]["issue_role"], "symptom")
        self.assertEqual(p2_clusters[2]["unique_user_count"], 1)
        self.assertEqual(p2_clusters[2]["count"], 5)

    def test_axial_clustering_reduce_verification_and_graceful_fallback(self):
        cat_map = {
            "DATA_HALLUCINATION": "数据幻觉",
            "UNKNOWN_NEW_FAILURE": "未知新问题",
        }
        issues = [
            {
                "trace_id": f"t_{i}", "root_id": f"r_{i}", "user_id": f"u_{i}",
                "traffic_type": "real_user", "has_issue": True, "severity": "P2",
                "primary_category": "DATA_HALLUCINATION" if i < 2 else "UNKNOWN_NEW_FAILURE",
                "remediation_target": "system_prompt",
                "issues": [{
                    "source": "AI 裁判",
                    "category": "DATA_HALLUCINATION" if i < 2 else "UNKNOWN_NEW_FAILURE",
                    "severity": "P2",
                    "first_failure_span_name": "answer_llm",
                    "causal_chain": f"具体诊断 {i}",
                    "remediation_target": "system_prompt",
                    "actionable_fix": f"修改建议 {i}",
                }],
                "tools": [],
            }
            for i in range(3)
        ]

        class StubReducer:
            def cluster_issue_items(self, items, cm):
                # Merge I0 & I1, inject hallucinated ID I999 + duplicate I0, invalid target, XSS payload, and omit I2
                return [{
                    "title": "退款状态<script>alert(1)</script>误述",
                    "desc": "两条均把处理中订单误述为已退款<img src=x onerror=alert(1)>",
                    "remediation_target": "invalid_enum_target",
                    "item_ids": ["I0", "I1", "I0", "I999"],
                }]

        pack = trace_rca.build_cluster_analysis(issues, cat_map, axial_reducer=StubReducer(), min_cluster_size=2)
        self.assertEqual(pack["axial_reduce"]["status"], "ok")
        self.assertEqual(pack["axial_reduce"]["merged_clusters"], 1)
        self.assertEqual(len(pack["clusters"]), 1)
        self.assertEqual(pack["clusters"][0]["clustering_method"], "axial_llm")
        self.assertEqual(pack["clusters"][0]["count"], 2)
        self.assertEqual(pack["clusters"][0]["unique_user_count"], 2)
        # Invalid remediation_target from LLM must be rejected (keep original valid target)
        self.assertEqual(pack["clusters"][0]["remediation_target"], "system_prompt")
        # Unclaimed I2 must NOT be dropped -> safely routed to deterministic fallback outlier
        self.assertEqual(len(pack["outliers"]), 1)
        self.assertEqual(pack["outliers"][0]["traces"][0]["trace_id"], "t_2")

        # Reducer without cluster_issue_items capability (e.g. non-supporting judge) -> skipped, NOT fallback
        class NoAxialCapJudge:
            pass

        pack_skip = trace_rca.build_cluster_analysis(issues, cat_map, axial_reducer=NoAxialCapJudge(), min_cluster_size=2)
        self.assertFalse(pack_skip["axial_reduce"]["enabled"])
        self.assertEqual(pack_skip["axial_reduce"]["status"], "skipped")

        # Broken reducer raising runtime TypeError -> MUST invoke strictly ONCE (no duplicate paid call!) and fallback cleanly
        class TypeErrorReducer:
            def __init__(self):
                self.calls = 0

            def cluster_issue_items(self, items, cm, allowed_targets=None):
                self.calls += 1
                raise TypeError("'NoneType' object is not subscriptable")

        te_red = TypeErrorReducer()
        pack_te = trace_rca.build_cluster_analysis(issues, cat_map, axial_reducer=te_red, min_cluster_size=2)
        self.assertEqual(te_red.calls, 1)
        self.assertEqual(pack_te["axial_reduce"]["status"], "fallback")
        self.assertIn("not subscriptable", pack_te["axial_reduce"]["error"])

        # CascadeJudge.cluster_issue_items delegates to stage1_judge strictly once
        cascade_wrap = trace_rca.CascadeJudge(StubReducer(), NoAxialCapJudge())
        pack_casc = trace_rca.build_cluster_analysis(issues, cat_map, axial_reducer=cascade_wrap, min_cluster_size=2)
        self.assertEqual(pack_casc["axial_reduce"]["status"], "ok")
        self.assertEqual(pack_casc["axial_reduce"]["merged_clusters"], 1)

        # Broken reducer -> graceful fallback with warning audit and zero dropped items & no mutation
        class BrokenReducer:
            def cluster_issue_items(self, items, cm):
                raise RuntimeError("rate limit 429")

        pack_fb = trace_rca.build_cluster_analysis(issues, cat_map, axial_reducer=BrokenReducer(), min_cluster_size=2)
        self.assertEqual(pack_fb["axial_reduce"]["status"], "fallback")
        self.assertIn("429", pack_fb["axial_reduce"]["error"])
        total_kept = sum(c["count"] for c in pack_fb["clusters"]) + sum(o["count"] for o in pack_fb["outliers"])
        self.assertEqual(total_kept, 3)

        # Render HTML with XSS payload from LLM axial cluster -> must be escaped!
        taxonomy = json.loads((Path(__file__).parent / "taxonomy.example.json").read_text(encoding="utf-8"))
        full_issues = [
            {**it, "root_name": "chat", "session_id": "s", "start_time": "2026-12-31T00:00:00Z",
             "latency_s": 2.0, "outcome": "ok", "question": "q", "root_input": "q",
             "history_turns": [], "final_output": "a", "first_failure_span_id": "r",
             "first_failure_span_name": "answer_llm", "causal_chain": "c", "actionable_fix": "fix"}
            for it in issues
        ]
        html_xss = trace_rca.render_html_report(
            full_issues,
            taxonomy,
            {"report_date": "2026-12-31", "env": "prod", "hours": 24, "judge_model": "gpt-4o-mini",
             "trace_ui_url_template": "", "session_ui_url_template": ""},
            cluster_analysis=pack,
        )
        self.assertNotIn("<script>alert(1)</script>", html_xss)
        self.assertNotIn("<img src=x onerror=alert(1)>", html_xss)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_xss)

        # Render HTML with fallback warning + outliers section
        html_out = trace_rca.render_html_report(
            full_issues,
            taxonomy,
            {"report_date": "2026-12-31", "env": "prod", "hours": 24, "judge_model": "gpt-4o-mini",
             "trace_ui_url_template": "", "session_ui_url_template": ""},
            cluster_analysis=pack_fb,
        )
        self.assertIn("语义轴向归簇异常降级", html_out)
        self.assertIn("待观察偶发孤例", html_out)

        # CLI validation: --min-cluster-size < 1 must exit non-zero cleanly
        self.assertEqual(trace_rca.main(["--demo", "--min-cluster-size", "0"]), 2)

        # CLI warning & audit: --demo --axial-cluster must explicitly record skipped reason (never silent!)
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            rc_ax = trace_rca.main(["--demo", "--axial-cluster", "--out-dir", tmpdir])
            self.assertEqual(rc_ax, 0)
            rep_ax = json.loads((Path(tmpdir) / "demo-trace-rca.json").read_text(encoding="utf-8"))
            ax_info = rep_ax["cluster_analysis"]["axial_reduce"]
            self.assertTrue(ax_info["requested"])
            self.assertEqual(ax_info["status"], "skipped")
            self.assertIn("demo", ax_info["error"])

    def test_merge_attribution_non_string_judge_fields_do_not_crash(self):
        digest = {
            "trace_id": "t_nonstr", "root_id": "r_nonstr", "root_name": "chat",
            "user_id": "u1", "session_id": "s1", "start_time": "2026-12-31T01:00:00Z",
            "latency_s": 2.0, "outcome": "ok", "status_message": "",
            "question": "q", "final_output": "a", "spans": [],
        }
        malformed_judge = {
            "has_issue": True,
            "severity": "P2",
            "primary_category": "DATA_HALLUCINATION",
            "causal_chain": ["step 1", "step 2"],
            "remediation_target": ["system_prompt"],
            "actionable_fix": ["fix 1"],
        }
        merged = trace_rca.merge_attribution(digest, [], malformed_judge)
        self.assertTrue(merged["has_issue"])
        self.assertIn("step 1", merged["causal_chain"])
        # List remediation_target must be normalized to valid enum, not JSON string '["system_prompt"]'
        self.assertEqual(merged["remediation_target"], "system_prompt")
        # Custom remediation_target from business taxonomy must be preserved (never silently overwritten)
        custom_target_judge = {**malformed_judge, "severity": "p1", "remediation_target": "billing_service"}
        merged_custom = trace_rca.merge_attribution(digest, [], custom_target_judge)
        self.assertEqual(merged_custom["remediation_target"], "billing_service")
        self.assertEqual(merged_custom["severity"], "P1")

    def test_axial_cluster_redacts_before_truncating_boundary_secrets(self):
        captured: dict[str, object] = {}

        class InspectJudge(trace_rca.OpenAIJudge):
            def _chat_json(self, system_prompt, user_payload, max_completion_tokens=2000):
                captured["system_prompt"] = system_prompt
                captured["payload"] = user_payload
                return {"clusters": []}

        judge = InspectJudge("fake-key", "https://example.com/v1", "gpt-4o-mini")
        # Place a 16-digit ID right across the 240-char truncation boundary, plus an email
        boundary_chain = ("A" * 233) + " 9876543210987654 user.secret@example.com"
        judge.cluster_issue_items(
            [{
                "item_id": "I0",
                "category": "DATA_HALLUCINATION",
                "severity": "P2",
                "span_name": "tool_user_9876543210987654",
                "remediation_target": "system_prompt",
                "causal_chain": boundary_chain,
            }],
            {"DATA_HALLUCINATION": "数据幻觉"},
            allowed_targets={"system_prompt", "billing_service"},
        )
        self.assertIn('"billing_service"', str(captured["system_prompt"]))
        sent_item = captured["payload"]["items"][0]  # type: ignore[index]
        self.assertNotIn("987654", sent_item["causal_chain"])
        self.assertNotIn("example.com", sent_item["causal_chain"])
        self.assertNotIn("987654", sent_item["span_name"])
        self.assertIn("[REDACTED_NUM]", sent_item["span_name"])

    def test_explicit_breakdown_maps_cancel_label_cleanly(self):
        roots = [
            {
                "id": "r_cancel",
                "traceId": "t_cancel",
                "name": "chat",
                "userId": "u1",
                "sessionId": "s1",
                "startTime": "2026-12-31T08:00:00Z",
                "latency": 2.7,
                "level": "DEFAULT",
                "metadata": {"outcome": "canceled"},
                "input": {"question": "hi"},
                "output": "",
            },
            {
                "id": "r_slow",
                "traceId": "t_slow",
                "name": "chat",
                "userId": "u2",
                "sessionId": "s2",
                "startTime": "2026-12-31T08:05:00Z",
                "latency": 10.2,
                "level": "DEFAULT",
                "input": {"question": "why"},
                "output": {"outcome": "ok", "answer": "all good"},
            },
        ]
        _, _, overview = trace_rca.sample_high_value_roots(roots, limit=10)
        breakdown = overview["real_user_explicit_breakdown"]
        self.assertEqual(breakdown.get("客户端取消"), 1)
        self.assertEqual(breakdown.get("高延迟"), 1)
        self.assertNotIn("等待", breakdown)

    def test_load_profile_validates_schema_eagerly(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_sub = Path(tmpdir) / "bad_sub.json"
            bad_sub.write_text(json.dumps({"synthetic_substrings": "-smoke"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                trace_rca.load_profile(bad_sub)

            bad_regex = Path(tmpdir) / "bad_regex.json"
            bad_regex.write_text(
                json.dumps({"output_regex_rules": [{"id": "r1", "patterns": ["[unclosed"]}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                trace_rca.load_profile(bad_regex)

            bad_ratio = Path(tmpdir) / "bad_ratio.json"
            bad_ratio.write_text(json.dumps({"baseline_reserve_ratio": 0.95}), encoding="utf-8")
            with self.assertRaises(ValueError):
                trace_rca.load_profile(bad_ratio)

            ok_path = Path(tmpdir) / "ok.json"
            ok_path.write_text(
                json.dumps({"synthetic_substrings": [], "baseline_reserve_ratio": 0.2}),
                encoding="utf-8",
            )
            loaded = trace_rca.load_profile(ok_path)
            self.assertEqual(loaded["synthetic_substrings"], [])


if __name__ == "__main__":
    unittest.main()
