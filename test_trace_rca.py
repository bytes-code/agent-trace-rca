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


if __name__ == "__main__":
    unittest.main()
