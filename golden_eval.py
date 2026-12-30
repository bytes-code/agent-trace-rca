#!/usr/bin/env python3
"""
agent-trace-rca: Generic Golden Calibration Runner (TPR / TNR Regression Gate).

Replays offline trace snapshots from a golden_cases.json file through Layer 1 (and optionally Layer 2
LLM Judge) to measure True Positive Rate (leak prevention) and True Negative Rate (false-positive prevention)
after any change to rules, taxonomy, or profile.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
import trace_rca as rca  # noqa: E402

DEFAULT_GOLDEN_PATH = REPO_DIR / "golden_cases.example.json"


def evaluate_case(
    case: dict[str, Any],
    taxonomy: dict[str, Any],
    judge: rca.OpenAIJudge | None,
    layer1_only: bool,
    latency_threshold: float,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    digest = case["digest"]
    exp = case["expected"]

    l1 = rca.run_layer1_rules(digest, latency_threshold=latency_threshold, profile=profile)
    l2 = None
    ran_judge = False
    if not layer1_only and judge is not None and (digest.get("outcome") or "").lower() == "ok" and digest.get("final_output"):
        ran_judge = True
        l2 = judge.judge_trace(taxonomy, digest, l1, profile=profile)

    res = rca.merge_attribution(digest, l1, l2)
    got_has_issue = bool(res["has_issue"])
    got_cats = {iss["category"] for iss in res.get("issues", [])}
    got_primary = res.get("primary_category", "OK")

    reasons: list[str] = []
    if layer1_only:
        if exp["has_issue"] is False and got_has_issue:
            reasons.append(f"负例被 Layer 1 误杀: {sorted(got_cats)}")
        if case.get("check_layer") == "both":
            for req in exp.get("must_include_categories", []):
                if req not in got_cats:
                    reasons.append(f"Layer 1 漏检必需类别 {req}（实际: {sorted(got_cats)}）")
    else:
        if got_has_issue != exp["has_issue"]:
            reasons.append(f"has_issue 不符: 期望 {exp['has_issue']}，实际 {got_has_issue} ({got_primary})")
        if exp.get("primary_category") and got_primary != exp["primary_category"]:
            reasons.append(f"主分类不符: 期望 {exp['primary_category']}，实际 {got_primary}")
        for req in exp.get("must_include_categories", []):
            if req not in got_cats:
                reasons.append(f"漏检必需类别 {req}（实际: {sorted(got_cats)}）")
        for forb in exp.get("forbidden_categories", []):
            if forb in got_cats:
                reasons.append(f"误报禁止类别 {forb}（实际: {sorted(got_cats)}）")

    return {
        "case_id": case["case_id"],
        "polarity": case.get("polarity", "positive"),
        "note": case.get("note", ""),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "ran_judge": ran_judge,
        "elapsed_s": round(time.time() - t0, 2),
        "expected_has_issue": exp["has_issue"],
        "expected_primary": exp.get("primary_category", ""),
        "got_has_issue": got_has_issue,
        "got_primary": got_primary,
        "got_categories": sorted(got_cats),
        "got_causal_chain": res.get("causal_chain", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agent-trace-rca: Golden Calibration Runner (TPR/TNR Gate)")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Golden cases JSON path")
    parser.add_argument("--taxonomy", type=Path, default=rca.DEFAULT_TAXONOMY_PATH, help="Taxonomy JSON path")
    parser.add_argument("--profile", type=Path, default=None, help="Optional domain profile JSON path")
    parser.add_argument("--env-file", type=Path, default=rca.DEFAULT_ENV_PATH, help="Path to .env file")
    parser.add_argument("--judge-model", default="", help="Override judge model")
    parser.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium"])
    parser.add_argument("--latency-threshold", type=float, default=8.5)
    parser.add_argument("--layer1-only", action="store_true", help="Run Layer 1 deterministic checks only (0 Token)")
    parser.add_argument("--case", default="", help="Filter by case_id substring")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads")
    args = parser.parse_args(argv)

    if not args.golden.exists():
        print(f"ERROR: Golden cases file not found: {args.golden}", file=sys.stderr)
        return 2

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    profile = rca.load_profile(args.profile)
    cases = golden.get("cases", [])
    if args.case:
        cases = [c for c in cases if args.case.lower() in c["case_id"].lower()]
    if not cases:
        print("ERROR: No matching golden cases found", file=sys.stderr)
        return 2

    judge = None
    judge_model = "SKIP"
    if not args.layer1_only:
        env_vars = rca.load_env_file(args.env_file)
        openai_key = env_vars.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        openai_base = env_vars.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or rca.DEFAULT_OPENAI_BASE
        judge_model = args.judge_model or env_vars.get("OPENAI_JUDGE_MODEL") or profile.get("default_judge_model") or rca.DEFAULT_JUDGE_MODEL
        if not openai_key:
            print("ERROR: Missing OPENAI_API_KEY for full calibration (use --layer1-only for 0-token check)", file=sys.stderr)
            return 2
        judge = rca.OpenAIJudge(openai_key, openai_base, judge_model, reasoning_effort=args.reasoning_effort)

    mode_lbl = "Layer 1 仅硬规则（0 Token）" if args.layer1_only else f"全链路校准（Layer 1 + {judge_model}/{args.reasoning_effort}）"
    print(f"=== 黄金考卷校准开始 | 考卷 {golden.get('version', 'v1')} ({len(cases)} 题) | 模式: {mode_lbl} ===")
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        outcomes = list(ex.map(
            lambda c: evaluate_case(c, taxonomy, judge, args.layer1_only, args.latency_threshold, profile=profile),
            cases,
        ))

    total = len(outcomes)
    passed = sum(1 for o in outcomes if o["passed"])
    pos_cases = [o for o in outcomes if o["expected_has_issue"] is True]
    neg_cases = [o for o in outcomes if o["expected_has_issue"] is False]
    tp = sum(1 for o in pos_cases if o["passed"])
    tn = sum(1 for o in neg_cases if o["passed"])

    for o in outcomes:
        mark = "PASS" if o["passed"] else "FAIL"
        print(
            f"  [{mark}] {o['case_id']:36s} | 期望={o['expected_primary']:23s} "
            f"| 实际={o['got_primary']:23s} ({o['elapsed_s']}s)"
        )
        if not o["passed"]:
            for r in o["reasons"]:
                print(f"         ↳ 失败原因: {r}")
            if o["got_causal_chain"]:
                print(f"         ↳ 裁判理由: {o['got_causal_chain'][:160]}")

    tpr_str = f"{tp}/{len(pos_cases)} ({tp/len(pos_cases)*100:.1f}%)" if pos_cases else "N/A"
    tnr_str = f"{tn}/{len(neg_cases)} ({tn/len(neg_cases)*100:.1f}%)" if neg_cases else "N/A"
    print("-" * 92)
    print(
        f"总通过: {passed}/{total} ({passed/total*100:.1f}%) | "
        f"正例检出率 TPR(防漏报): {tpr_str} | "
        f"负例通过率 TNR(防误报): {tnr_str} | 总耗时: {time.time()-t0:.1f}s"
    )
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
