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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))
import trace_rca as rca  # noqa: E402

DEFAULT_GOLDEN_PATH = REPO_DIR / "golden_cases.example.json"


def validate_golden_cases(cases: list[dict[str, Any]]) -> list[str]:
    """Refuse unreviewed machine-generated draft cases so unverified LLM labels never poison calibration."""
    errors: list[str] = []
    for c in cases:
        cid = c.get("case_id", "<unknown>")
        status = str(c.get("review_status") or "").strip().upper()
        if status == "PENDING_HUMAN_REVIEW":
            errors.append(f"{cid}: 尚未经人工终裁（review_status=PENDING_HUMAN_REVIEW），严禁直接作为金标考卷")
            continue
        exp = c.get("expected") or {}
        if not isinstance(exp.get("has_issue"), bool):
            errors.append(f"{cid}: expected.has_issue 必须为明确的布尔值 true/false（当前: {exp.get('has_issue')!r}）")
    return errors


def evaluate_case(
    case: dict[str, Any],
    taxonomy: dict[str, Any],
    judge: Any | None,
    layer1_only: bool,
    latency_threshold: float,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    digest = case["digest"]
    exp = case["expected"]

    l1 = rca.run_layer1_rules(digest, latency_threshold=latency_threshold, profile=profile)
    l2 = None
    audit = None
    ran_judge = False
    if not layer1_only and judge is not None and (digest.get("outcome") or "").lower() == "ok" and digest.get("final_output"):
        ran_judge = True
        if isinstance(judge, rca.CascadeJudge):
            l2, audit = judge.judge_trace_with_audit(taxonomy, digest, l1, profile=profile)
            if audit and audit.get("outcome") == "stage2_error_fallback":
                print(
                    f"  WARN [{case['case_id']}] Stage-2 verifier failed (fallback to Stage-1): "
                    f"{audit.get('stage2_error', '')}",
                    file=sys.stderr,
                )
        else:
            l2 = judge.judge_trace(taxonomy, digest, l1, profile=profile)

    res = rca.merge_attribution(digest, l1, l2, cascade_audit=audit)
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
        "stage2_fallback": bool(audit and audit.get("outcome") == "stage2_error_fallback"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agent-trace-rca: Golden Calibration Runner (TPR/TNR Gate)")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH, help="Golden cases JSON path")
    parser.add_argument("--taxonomy", type=Path, default=rca.DEFAULT_TAXONOMY_PATH, help="Taxonomy JSON path")
    parser.add_argument("--profile", type=Path, default=None, help="Optional domain profile JSON path")
    parser.add_argument("--env-file", type=Path, default=rca.DEFAULT_ENV_PATH, help="Path to .env file")
    parser.add_argument("--judge-model", default="", help="Override Stage-1 judge model")
    parser.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium"])
    parser.add_argument("--verifier-model", default="", help="Optional Stage-2 flagship verifier model for cascade calibration")
    parser.add_argument("--verifier-base-url", default="", help="Optional OpenAI-compatible base URL for Stage-2 verifier")
    parser.add_argument("--verifier-reasoning-effort", default="medium", choices=["none", "low", "medium"])
    parser.add_argument("--cascade-gray-zone", type=float, default=rca.DEFAULT_CASCADE_GRAY_ZONE)
    parser.add_argument("--latency-threshold", type=float, default=8.5)
    parser.add_argument("--layer1-only", action="store_true", help="Run Layer 1 deterministic checks only (0 Token)")
    parser.add_argument("--save-calibration", type=Path, default=None, help="Save calibrated TPR/TNR JSON for trace_rca.py --calibration-file")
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

    validation_errors = validate_golden_cases(cases)
    if validation_errors:
        print("ERROR: 黄金考卷校验失败（禁止未人工终裁的草稿进入校准门禁）:", file=sys.stderr)
        for err in validation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    judge: Any = None
    judge_model = "SKIP"
    verifier_model = ""
    if not args.layer1_only:
        env_vars = rca.load_env_file(args.env_file)
        openai_key = env_vars.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        openai_base = env_vars.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or rca.DEFAULT_OPENAI_BASE
        judge_model = args.judge_model or env_vars.get("OPENAI_JUDGE_MODEL") or profile.get("default_judge_model") or rca.DEFAULT_JUDGE_MODEL
        if not openai_key:
            print("ERROR: Missing OPENAI_API_KEY for full calibration (use --layer1-only for 0-token check)", file=sys.stderr)
            return 2
        stage1 = rca.OpenAIJudge(openai_key, openai_base, judge_model, reasoning_effort=args.reasoning_effort)
        verifier_model = (
            args.verifier_model
            or env_vars.get("VERIFIER_JUDGE_MODEL")
            or os.environ.get("VERIFIER_JUDGE_MODEL", "")
            or env_vars.get("OPENAI_VERIFIER_MODEL")
            or os.environ.get("OPENAI_VERIFIER_MODEL", "")
            or profile.get("default_verifier_model", "")
        )
        if verifier_model:
            verifier_key = env_vars.get("VERIFIER_API_KEY") or os.environ.get("VERIFIER_API_KEY") or openai_key
            verifier_base = args.verifier_base_url or env_vars.get("VERIFIER_BASE_URL") or os.environ.get("VERIFIER_BASE_URL") or openai_base
            stage2 = rca.OpenAIJudge(verifier_key, verifier_base, verifier_model, reasoning_effort=args.verifier_reasoning_effort)
            judge = rca.CascadeJudge(stage1, stage2, gray_zone_threshold=args.cascade_gray_zone)
        else:
            judge = stage1

    mode_lbl = (
        "Layer 1 仅硬规则（0 Token）"
        if args.layer1_only
        else (
            f"双级联校准（Layer 1 + {judge_model} -> {verifier_model}）"
            if verifier_model
            else f"全链路校准（Layer 1 + {judge_model}/{args.reasoning_effort}）"
        )
    )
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
    # Binary detection metrics for Rogan-Gladen calibration (strictly based on got_has_issue, not category string match)
    tp_bin = sum(1 for o in pos_cases if o["got_has_issue"] is True)
    tn_bin = sum(1 for o in neg_cases if o["got_has_issue"] is False)
    tpr = (tp_bin / len(pos_cases)) if pos_cases else 0.0
    tnr = (tn_bin / len(neg_cases)) if neg_cases else 0.0
    stage2_fallbacks = sum(1 for o in outcomes if o.get("stage2_fallback"))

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

    tpr_str = f"{tp_bin}/{len(pos_cases)} ({tpr*100:.1f}%)" if pos_cases else "N/A"
    tnr_str = f"{tn_bin}/{len(neg_cases)} ({tnr*100:.1f}%)" if neg_cases else "N/A"
    print("-" * 92)
    print(
        f"总通过: {passed}/{total} ({passed/total*100:.1f}%) | "
        f"二元正例检出率 TPR(防漏报): {tpr_str} | "
        f"二元负例通过率 TNR(防误报): {tnr_str} | 总耗时: {time.time()-t0:.1f}s"
    )
    if stage2_fallbacks > 0:
        print(f"WARN: 二级复核裁判异常回退 {stage2_fallbacks} 次，结果已退化为单级裁判。", file=sys.stderr)

    if args.save_calibration:
        if args.case:
            print("ERROR: 禁止使用 --case 子集过滤结果保存校准参数（请跑全量考卷再 --save-calibration）", file=sys.stderr)
            return 2
        if not pos_cases or not neg_cases:
            print("ERROR: 考卷缺少正例或负例，无法计算有效 TPR/TNR 校准参数", file=sys.stderr)
            return 2
        if stage2_fallbacks > 0:
            print("ERROR: 二级复核裁判存在异常回退，拒绝写入失真的 two_stage_cascade 校准参数", file=sys.stderr)
            return 2
        cal_payload = {
            "schema_version": "v1",
            "calibrated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "golden_version": golden.get("version", "v1"),
            "taxonomy_version": taxonomy.get("version", "v1"),
            "mode": "layer1_only" if args.layer1_only else ("two_stage_cascade" if verifier_model else "single_judge"),
            "judge_model": judge_model,
            "verifier_model": verifier_model,
            "pos_count": len(pos_cases),
            "neg_count": len(neg_cases),
            "tp": tp_bin,
            "tn": tn_bin,
            "tpr": round(tpr, 4),
            "tnr": round(tnr, 4),
        }
        args.save_calibration.parent.mkdir(parents=True, exist_ok=True)
        args.save_calibration.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"校准参数已写入: {args.save_calibration}")

    return 0 if (passed == total and stage2_fallbacks == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
