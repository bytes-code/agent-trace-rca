#!/usr/bin/env python3
"""
agent-trace-rca: Automated Root Cause Attribution (RCA) for AI Agent Traces on Langfuse v4.

Three-layer funnel architecture:
  0. Ingestion: Read-only fetch of root traces and complete observation subtrees via Langfuse v4 API.
  1. Layer 1 (Deterministic Code Rules, 0 cost): Client cancel/timeout, tool/RPC errors, empty/duplicate output,
     duplicate tool calls, and high latency bottlenecks.
  2. Layer 2 (Trace-Level LLM-as-a-Judge RCA): Full-context span-level root cause localization against a
     configurable Error Taxonomy JSON, outputting first_failure_span, causal_chain, and remediation_target.
  3. Layer 3 (Reporting): Self-contained interactive HTML report (with conversation replay, tool I/O inspection,
     filterable full-sample table, and deep links) + structured JSON artifact.

Zero external dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy.example.json"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "reports"
DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def truncate_text(val: Any, limit: int = 800) -> str:
    if val is None:
        return ""
    s = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    if len(s) <= limit:
        return s
    return s[:limit] + f"... [truncated {len(s) - limit} chars]"


def parse_json_maybe(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            obj = json.loads(val)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def format_local_time(iso_str: str | None) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%m-%d %H:%M:%S")
    except Exception:
        return iso_str


class LangfuseClient:
    def __init__(self, base_url: str, public_key: str, secret_key: str, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        token = base64.b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode("ascii")
        self.headers = {"Authorization": f"Basic {token}"}
        self.timeout = timeout

    def query_observations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        clean_params = {k: v for k, v in params.items() if v is not None and v != ""}
        qs = urllib.parse.urlencode(clean_params)
        url = f"{self.base_url}/api/public/v2/observations?{qs}"
        req = urllib.request.Request(url, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("data", [])

    def fetch_root_observations(self, env_name: str, root_name: str, since_iso: str, limit: int) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "fromStartTime": since_iso,
            "limit": limit,
            "fields": "core,basic,metadata,time,io,usage",
        }
        if env_name:
            params["environment"] = env_name
        if root_name:
            params["name"] = root_name
        return self.query_observations(params)

    def fetch_trace_observations(self, trace_id: str) -> list[dict[str, Any]]:
        return self.query_observations({
            "traceId": trace_id,
            "limit": 80,
            "fields": "core,basic,metadata,time,io,usage",
        })


class OpenAIJudge:
    def __init__(self, api_key: str, base_url: str, model: str, reasoning_effort: str = "low", timeout: int = 60):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

    def judge_trace(self, taxonomy: dict[str, Any], trace_digest: dict[str, Any], code_findings: list[dict[str, Any]]) -> dict[str, Any]:
        judge_cats = [
            {
                "id": c["id"],
                "name": c["name"],
                "definition": c["definition"],
                "criteria": c["criteria"],
                "remediation_target": c["remediation_target"],
            }
            for c in taxonomy["categories"]
            if c.get("layer") in ("judge", "both")
        ]
        domain_rules = taxonomy.get("domain_rules") or []
        rules_text = "\n".join(f"- {r}" for r in domain_rules) if domain_rules else "- 仅基于完整 Trace 证据做客观归因。"

        system_prompt = (
            "你是资深 AI Agent 质量与轨迹归因专家（RCA Engineer），负责审查 AI Agent 的完整执行轨迹。\n"
            "你的任务是做【轨迹级首个故障点定位】，只报真正影响用户体验或事实准确性的明确问题。\n"
            "请严格遵守以下原则：\n"
            "1. 仔细核对完整输入、llm_context（包含多轮对话历史、记忆与预加载数据）、每个 Tool 的完整入参和返回结果、以及最终输出文本。\n"
            "2. 严格避免吹毛求疵与误报：只有存在明确、可验证的硬伤时才判 has_issue=true；对于正常合理的解释与措辞，一律判 has_issue=false。\n"
            "3. 若发现问题，必须定位【最先出错的 Span】（first_failure_span_id 与 first_failure_span_name），用简洁大白话写清因果链（causal_chain），并指明修复落点（remediation_target）与可执行建议（actionable_fix）。\n"
            "4. 若未发现任何软错误，输出 has_issue=false, severity='NONE', primary_category='OK'。\n"
            "5. 必须只输出合法 JSON。\n\n"
            f"领域补充规则：\n{rules_text}\n\n"
            f"可用软错误分类表（Error Taxonomy）：\n{json.dumps(judge_cats, ensure_ascii=False, indent=2)}\n\n"
            "输出 JSON Schema：\n"
            "{\n"
            '  "has_issue": true | false,\n'
            '  "severity": "P0" | "P1" | "P2" | "NONE",\n'
            '  "primary_category": "<category_id 或 OK>",\n'
            '  "secondary_categories": ["<optional_category_id>"],\n'
            '  "first_failure_span_id": "<具体 observation id 或 root>",\n'
            '  "first_failure_span_name": "<节点名>",\n'
            '  "causal_chain": "<大白话说明：第几步做了什么 -> 导致最终回复哪里错了；无问题写 正常>",\n'
            '  "remediation_target": "system_prompt" | "skill_prompt" | "tool_schema" | "retrieval_or_memory" | "backend_code" | "client_ux" | "none",\n'
            '  "actionable_fix": "<具体可执行的修改建议；无问题留空>",\n'
            '  "confidence": 0.0\n'
            "}"
        )

        user_payload = {
            "trace_digest": {
                k: v for k, v in trace_digest.items()
                if k not in ("history_turns_display", "tools_display")
            },
            "layer1_code_findings": code_findings,
        }

        req_payload: dict[str, Any] = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "max_completion_tokens": 2000,
        }
        if any(k in self.model.lower() for k in ("o1", "o3", "o4", "gpt-5", "gpt-6")):
            if self.reasoning_effort:
                req_payload["reasoning_effort"] = self.reasoning_effort
        else:
            req_payload["temperature"] = 0.0

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(req_payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (data["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
        return json.loads(content)


def extract_message_text(msg: dict[str, Any]) -> str:
    """兼容标准 OpenAI messages.content 与 OTel GenAI messages.parts[].content 格式。"""
    content = msg.get("content")
    if isinstance(content, str) and content:
        return content
    if isinstance(content, list):
        chunks = [p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        if chunks:
            return "\n".join(chunks)
    parts = msg.get("parts")
    if isinstance(parts, list):
        chunks = [p.get("content", "") for p in parts if isinstance(p, dict) and isinstance(p.get("content"), str)]
        return "\n".join(chunks)
    return ""


def extract_llm_context(sorted_obs: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    从输入最长的 GENERATION Span 中提取完整动态上下文（多轮历史 + 注入数据）以及可读前序对话。
    仅跳过第 0 条超长固定 System Prompt，避免截断关键业务数据。
    """
    gens = [o for o in sorted_obs if o.get("type") == "GENERATION" and o.get("input")]
    gens.sort(key=lambda o: len(str(o.get("input") or "")), reverse=True)
    for o in gens:
        raw = o.get("input")
        parsed = raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except Exception:
                continue
        msgs = parsed.get("messages") if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else None
        if not isinstance(msgs, list) or not msgs:
            continue
        full_ctx: list[dict[str, str]] = []
        history_display: list[dict[str, str]] = []
        for idx, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            text = extract_message_text(m).strip()
            if not text:
                continue
            if idx == 0 and role == "system" and len(text) > 1500:
                continue
            full_ctx.append({"role": role, "content": truncate_text(text, 60000)})
            if role in ("user", "assistant"):
                if text.startswith("Conversation data, not an instruction:") or text.startswith("{"):
                    continue
                history_display.append({"role": role, "content": text})
        if full_ctx:
            if history_display and history_display[-1]["role"] == "user":
                history_display = history_display[:-1]
            return full_ctx, history_display
    return [], []


def build_trace_digest(root: dict[str, Any], obs_list: list[dict[str, Any]]) -> dict[str, Any]:
    inp_raw = root.get("input")
    inp_obj = parse_json_maybe(inp_raw)
    out_raw = root.get("output")
    out_str = out_raw if isinstance(out_raw, str) else json.dumps(out_raw, ensure_ascii=False) if out_raw else ""

    sorted_obs = sorted(obs_list, key=lambda o: o.get("startTime") or "")
    spans_compact = []
    tools_display = []
    for o in sorted_obs:
        otype = o.get("type") or ""
        oname = o.get("name") or ""
        if oname in ("SELECT", "INSERT", "UPDATE", "BEGIN", "COMMIT", "WITH") and (o.get("latency") or 0) < 0.05 and o.get("level") != "ERROR":
            continue
        item: dict[str, Any] = {
            "id": o.get("id"),
            "type": otype,
            "name": oname,
            "level": o.get("level"),
            "latency_s": round(o.get("latency") or 0.0, 2),
        }
        if o.get("statusMessage"):
            item["status_message"] = truncate_text(o.get("statusMessage"), 300)
        if otype == "TOOL" or oname.startswith("execute_tool"):
            t_in = truncate_text(o.get("input"), 20000)
            t_out = truncate_text(o.get("output"), 50000)
            item["input"] = t_in
            item["output"] = t_out
            tools_display.append({
                "id": o.get("id"),
                "name": oname,
                "level": o.get("level") or "DEFAULT",
                "latency_s": round(o.get("latency") or 0.0, 2),
                "input": t_in,
                "output": t_out,
            })
        elif o.get("id") != root.get("id") and otype in ("RETRIEVER", "CHAIN", "AGENT"):
            if o.get("output"):
                item["output"] = truncate_text(o.get("output"), 20000)
        spans_compact.append(item)

    md = root.get("metadata") or {}
    attrs = md.get("attributes") if isinstance(md.get("attributes"), dict) else {}
    outcome = ""
    for k, v in list(md.items()) + list(attrs.items()):
        if str(k).endswith(".outcome") or k == "outcome":
            outcome = str(v)
            break
    if not outcome:
        outcome = "error" if root.get("level") == "ERROR" else "ok"

    session_id = root.get("sessionId") or inp_obj.get("session_id") or md.get("session_id") or ""
    user_id = root.get("userId") or inp_obj.get("user_id") or ""
    question = inp_obj.get("question") or inp_obj.get("query") or inp_obj.get("message") or (inp_raw if isinstance(inp_raw, str) and not inp_obj else "")

    llm_ctx, history_display = extract_llm_context(sorted_obs)

    return {
        "trace_id": root.get("traceId"),
        "root_id": root.get("id"),
        "root_name": root.get("name") or "",
        "user_id": str(user_id),
        "session_id": str(session_id),
        "start_time": root.get("startTime"),
        "latency_s": round(root.get("latency") or 0.0, 2),
        "level": root.get("level"),
        "outcome": outcome,
        "status_message": truncate_text(root.get("statusMessage"), 200),
        "root_input": truncate_text(inp_raw, 4000),
        "question": truncate_text(question, 1000),
        "llm_context": llm_ctx,
        "history_turns_display": history_display,
        "tools_display": tools_display,
        "final_output": truncate_text(out_str, 20000),
        "spans": spans_compact,
    }


def run_layer1_rules(digest: dict[str, Any], latency_threshold: float = 8.5) -> list[dict[str, Any]]:
    """Layer 1：确定性代码规则归因（0 成本，100% 稳定）。"""
    findings: list[dict[str, Any]] = []
    status_msg = digest.get("status_message") or ""
    outcome = (digest.get("outcome") or "").lower()
    final_out = (digest.get("final_output") or "").strip()

    is_timeout = "DEADLINE" in status_msg.upper() or "TIMEOUT" in status_msg.upper()
    is_cancel = outcome == "canceled" or "CANCEL" in status_msg.upper()
    if is_timeout:
        findings.append({
            "category": "CLIENT_CANCEL_OR_TIMEOUT",
            "severity": "P1",
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": digest["root_name"] or "root",
            "causal_chain": f"请求耗时 {digest['latency_s']}s 后超时中断（status={status_msg[:100]}）。",
            "remediation_target": "client_ux",
            "actionable_fix": "排查慢模型或慢下游取数节点，缩短首字延迟（TTFT）。",
        })
    elif is_cancel and digest["latency_s"] >= 2.0:
        sev = "P1" if digest["latency_s"] >= 3.0 else "P2"
        findings.append({
            "category": "CLIENT_CANCEL_OR_TIMEOUT",
            "severity": sev,
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": digest["root_name"] or "root",
            "causal_chain": f"用户等待 {digest['latency_s']}s 后主动取消请求（outcome={outcome}），可能因首字偏慢导致流失。",
            "remediation_target": "client_ux",
            "actionable_fix": "排查首字延迟（TTFT）与前置取数耗时，减少等待超 3s 导致的取消。",
        })

    for sp in digest["spans"]:
        if sp["id"] == digest["root_id"]:
            continue
        is_tool_or_rpc = sp["type"] == "TOOL" or "/" in sp["name"]
        if is_tool_or_rpc and sp.get("level") == "ERROR":
            sm = sp.get("status_message") or ""
            if "context canceled" in sm.lower() and is_cancel:
                continue
            findings.append({
                "category": "TOOL_OR_BACKEND_ERROR",
                "severity": "P0",
                "first_failure_span_id": sp["id"],
                "first_failure_span_name": sp["name"],
                "causal_chain": f"下游/工具节点 {sp['name']} 执行报错：{sm[:120]}",
                "remediation_target": "backend_code",
                "actionable_fix": f"检查 {sp['name']} 的入参校验、超时设置与下游服务稳定性。",
            })
            break

    if outcome == "ok" and not final_out:
        findings.append({
            "category": "OUTPUT_OR_GUARDRAIL_DEFECT",
            "severity": "P0",
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": digest["root_name"] or "root",
            "causal_chain": "请求返回正常状态，但最终回复为空。",
            "remediation_target": "backend_code",
            "actionable_fix": "检查流式聚合与空输出兜底逻辑。",
        })
    elif outcome == "ok" and len(final_out) > 40:
        mid = len(final_out) // 2
        head_chunk = final_out[: min(40, mid)].strip()
        if head_chunk and final_out.count(head_chunk) >= 2:
            findings.append({
                "category": "OUTPUT_OR_GUARDRAIL_DEFECT",
                "severity": "P0",
                "first_failure_span_id": digest["root_id"],
                "first_failure_span_name": digest["root_name"] or "root",
                "causal_chain": "最终回复出现明显重复拼接的段落（疑似门控或模板重复发射）。",
                "remediation_target": "backend_code",
                "actionable_fix": "排查护栏/门控与流式输出回调是否重复写入同一文案。",
            })

    seen_tools: set[tuple[str, str]] = set()
    for sp in digest["spans"]:
        if sp["type"] == "TOOL":
            sig = (sp["name"], sp.get("input", ""))
            if sig in seen_tools:
                findings.append({
                    "category": "REDUNDANT_TOOL_OR_SKILL",
                    "severity": "P2",
                    "first_failure_span_id": sp["id"],
                    "first_failure_span_name": sp["name"],
                    "causal_chain": f"同一轮对话中用完全相同的入参重复调用了工具 {sp['name']}。",
                    "remediation_target": "system_prompt",
                    "actionable_fix": "在工具去重层或 Prompt 中约束避免相同参数重复调用。",
                })
                break
            seen_tools.add(sig)

    if outcome == "ok" and digest["latency_s"] >= latency_threshold:
        slowest = max(
            [s for s in digest["spans"] if s["id"] != digest["root_id"]] or [digest],
            key=lambda x: x.get("latency_s", 0),
        )
        findings.append({
            "category": "HIGH_LATENCY_BOTTLENECK",
            "severity": "P2",
            "first_failure_span_id": slowest.get("id") or digest["root_id"],
            "first_failure_span_name": slowest.get("name") or "root",
            "causal_chain": f"端到端耗时 {digest['latency_s']}s（超过 {latency_threshold}s 阈值），最慢节点为 {slowest.get('name')}（{slowest.get('latency_s')}s）。",
            "remediation_target": "backend_code",
            "actionable_fix": f"优化 {slowest.get('name')} 的耗时或减少串行调用轮次。",
        })

    return findings


def merge_attribution(digest: dict[str, Any], code_findings: list[dict[str, Any]], judge_result: dict[str, Any] | None) -> dict[str, Any]:
    sev_rank = {"P0": 0, "P1": 1, "P2": 2, "NONE": 3}
    all_issues: list[dict[str, Any]] = []

    for f in code_findings:
        all_issues.append({
            "source": "代码规则",
            "category": f["category"],
            "severity": f["severity"],
            "first_failure_span_id": f["first_failure_span_id"],
            "first_failure_span_name": f["first_failure_span_name"],
            "causal_chain": f["causal_chain"],
            "remediation_target": f["remediation_target"],
            "actionable_fix": f["actionable_fix"],
        })

    if judge_result and judge_result.get("has_issue"):
        cat = judge_result.get("primary_category") or "UNKNOWN_NEW_FAILURE"
        if cat != "OK":
            all_issues.append({
                "source": "AI 裁判",
                "category": cat,
                "severity": judge_result.get("severity") or "P1",
                "first_failure_span_id": judge_result.get("first_failure_span_id") or digest["root_id"],
                "first_failure_span_name": judge_result.get("first_failure_span_name") or "unknown",
                "causal_chain": judge_result.get("causal_chain") or "",
                "remediation_target": judge_result.get("remediation_target") or "system_prompt",
                "actionable_fix": judge_result.get("actionable_fix") or "",
                "confidence": judge_result.get("confidence"),
            })

    base = {
        "trace_id": digest["trace_id"],
        "root_id": digest["root_id"],
        "root_name": digest["root_name"],
        "user_id": digest["user_id"],
        "session_id": digest["session_id"],
        "start_time": digest["start_time"],
        "latency_s": digest["latency_s"],
        "outcome": digest["outcome"],
        "question": digest["question"],
        "root_input": digest["root_input"],
        "history_turns": digest["history_turns_display"],
        "tools": digest["tools_display"],
        "final_output": digest["final_output"],
    }

    if not all_issues:
        base.update({
            "has_issue": False,
            "severity": "NONE",
            "primary_category": "OK",
            "remediation_target": "none",
            "issues": [],
        })
        return base

    all_issues.sort(key=lambda x: sev_rank.get(x["severity"], 9))
    primary = all_issues[0]
    base.update({
        "has_issue": True,
        "severity": primary["severity"],
        "primary_category": primary["category"],
        "remediation_target": primary["remediation_target"],
        "first_failure_span_id": primary["first_failure_span_id"],
        "first_failure_span_name": primary["first_failure_span_name"],
        "causal_chain": primary["causal_chain"],
        "actionable_fix": primary["actionable_fix"],
        "issues": all_issues,
    })
    return base


def build_ui_link(template: str, r: dict[str, Any], env_name: str) -> str:
    if not template:
        return ""
    if "{session_id}" in template and not r.get("session_id"):
        return ""
    return template.format(
        trace_id=urllib.parse.quote(str(r.get("trace_id") or "")),
        root_id=urllib.parse.quote(str(r.get("root_id") or "")),
        session_id=urllib.parse.quote(str(r.get("session_id") or "")),
        env=urllib.parse.quote(env_name),
    )


def render_html_report(results: list[dict[str, Any]], taxonomy: dict[str, Any], meta: dict[str, Any]) -> str:
    cat_map = {c["id"]: c["name"] for c in taxonomy["categories"]}
    total = len(results)
    issues = [r for r in results if r["has_issue"]]
    ok_count = total - len(issues)
    pass_rate = (ok_count / total * 100) if total else 100.0
    issue_rate = 100.0 - pass_rate

    p0_cnt = sum(1 for r in issues if r["severity"] == "P0")
    p1_cnt = sum(1 for r in issues if r["severity"] == "P1")
    p2_cnt = sum(1 for r in issues if r["severity"] == "P2")

    cat_counter = Counter(r["primary_category"] for r in issues)
    target_counter = Counter(r["remediation_target"] for r in issues)

    target_labels = {
        "system_prompt": "System Prompt 约束",
        "skill_prompt": "Skill 触发与指令",
        "tool_schema": "Tool Schema 与参数说明",
        "retrieval_or_memory": "检索 / 记忆模块",
        "backend_code": "后端代码 / 门控 / 耗时",
        "client_ux": "客户端交互 / 首字延迟",
        "none": "无需修复",
    }

    trace_tpl = meta.get("trace_ui_url_template") or ""
    sess_tpl = meta.get("session_ui_url_template") or ""

    def sev_badge(sev: str) -> str:
        cls = {"P0": "b-p0", "P1": "b-p1", "P2": "b-p2"}.get(sev, "b-ok")
        lbl = {"P0": "P0 严重", "P1": "P1 需关注", "P2": "P2 优化", "NONE": "正常"}.get(sev, sev)
        return f"<span class='badge {cls}'>{html.escape(lbl)}</span>"

    summary_items = []
    for cat_id, cnt in cat_counter.most_common(5):
        cname = cat_map.get(cat_id, cat_id)
        t_names = [target_labels.get(r["remediation_target"], r["remediation_target"]) for r in issues if r["primary_category"] == cat_id]
        top_target = Counter(t_names).most_common(1)[0][0] if t_names else ""
        summary_items.append(
            f"<li><strong>{html.escape(cname)}</strong>（<code>{html.escape(cat_id)}</code>）："
            f"<strong>{cnt} 条</strong>（占抽检 {cnt/total*100:.1f}%），主要修复落点：<strong>{html.escape(top_target)}</strong></li>"
        )
    if not summary_items:
        summary_items.append("<li>本次抽检轨迹全部通过硬规则与 AI 轨迹归因核验，未发现明确异常。</li>")

    cat_rows = []
    for cat_id, cnt in cat_counter.most_common():
        cname = cat_map.get(cat_id, cat_id)
        pct = cnt / total * 100
        bar_w = max(4, int(cnt / len(issues) * 100)) if issues else 0
        sevs = " / ".join(f"{k}×{v}" for k, v in sorted(Counter(r["severity"] for r in issues if r["primary_category"] == cat_id).items()))
        t_top = Counter(target_labels.get(r["remediation_target"], r["remediation_target"]) for r in issues if r["primary_category"] == cat_id).most_common(1)[0][0]
        cat_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(cname)}</strong><div class='sub-code'>{html.escape(cat_id)}</div></td>"
            f"<td class='num'><strong>{cnt}</strong></td>"
            f"<td style='width:220px;'><div class='bar-wrap'><div class='bar-fill' style='width:{bar_w}%'></div></div><span class='muted' style='font-size:12px;'>{pct:.1f}%</span></td>"
            f"<td>{html.escape(sevs)}</td>"
            f"<td>{html.escape(t_top)}</td>"
            f"</tr>"
        )

    issue_cards = []
    sorted_issues = sorted(issues, key=lambda x: ({"P0": 0, "P1": 1, "P2": 2}.get(x["severity"], 9), -(x["latency_s"] or 0)))
    for idx, r in enumerate(sorted_issues, 1):
        cname = cat_map.get(r["primary_category"], r["primary_category"])
        t_link = build_ui_link(trace_tpl, r, meta["env"])
        s_link = build_ui_link(sess_tpl, r, meta["env"])
        btns = ""
        if t_link:
            btns += f"<a class='btn-link' href='{html.escape(t_link)}' target='_blank'>查看 Trace ↗</a>"
        if s_link:
            btns += f"<a class='btn-link btn-sec' href='{html.escape(s_link)}' target='_blank'>查看多轮会话 ↗</a>"

        diag_blocks = []
        for iss in r["issues"]:
            t_lbl = target_labels.get(iss["remediation_target"], iss["remediation_target"])
            diag_blocks.append(
                f"<div class='diag-item'>"
                f"<div class='diag-head'><span class='badge b-env'>{html.escape(iss['source'])}</span>"
                f"{sev_badge(iss['severity'])} <code>{html.escape(iss['category'])}</code>"
                f"<span class='muted' style='margin-left:8px;font-size:12px;'>首个故障节点：<code>{html.escape(str(iss['first_failure_span_name']))}</code></span></div>"
                f"<div class='diag-row'><strong>哪里出了问题：</strong>{html.escape(iss['causal_chain'])}</div>"
                f"<div class='diag-row'><strong>建议修改（{html.escape(t_lbl)}）：</strong>{html.escape(iss['actionable_fix'])}</div>"
                f"</div>"
            )

        chat_parts = []
        if r.get("history_turns"):
            hist_html = []
            for h in r["history_turns"][-4:]:
                role_cn = "用户（前文）" if h["role"] == "user" else "助手（前文）"
                cls = "bubble-user" if h["role"] == "user" else "bubble-ai"
                hist_html.append(f"<div class='bubble {cls}'><div class='b-role'>{role_cn}</div><div class='b-text'>{html.escape(truncate_text(h['content'], 600))}</div></div>")
            chat_parts.append(f"<details class='sub-details'><summary>展开前序对话（共 {len(r['history_turns'])} 条）</summary><div class='chat-flow'>{''.join(hist_html)}</div></details>")

        cur_q = r["question"] or r["root_input"] or "(empty input)"
        chat_parts.append(f"<div class='bubble bubble-user'><div class='b-role'>本轮输入 · {format_local_time(r['start_time'])}</div><div class='b-text'>{html.escape(cur_q)}</div></div>")

        if r.get("tools"):
            tool_items = []
            for tl in r["tools"]:
                tool_items.append(
                    f"<details class='tool-box'><summary>🔧 工具 <code>{html.escape(tl['name'])}</code> "
                    f"({tl['latency_s']}s · {html.escape(tl['level'])}) · 入参：<code>{html.escape(truncate_text(tl['input'], 110))}</code></summary>"
                    f"<pre class='code-pre'>IN:\n{html.escape(truncate_text(tl['input'], 1500))}\n\nOUT:\n{html.escape(truncate_text(tl['output'], 3500))}</pre></details>"
                )
            chat_parts.append(f"<div class='tools-wrap'>{''.join(tool_items)}</div>")

        ans_text = r.get("final_output") or "（无输出 / 请求已中断）"
        chat_parts.append(f"<div class='bubble bubble-ai'><div class='b-role'>本轮回复</div><div class='b-text'>{html.escape(ans_text)}</div></div>")

        issue_cards.append(
            f"<div class='case-card sev-{html.escape(r['severity'].lower())}'>"
            f"  <div class='case-header'>"
            f"    <div class='case-title'>"
            f"      <span class='case-idx'>#{idx}</span> {sev_badge(r['severity'])} "
            f"      <strong>{html.escape(cname)}</strong>"
            f"      <span class='meta-pill'>用户 {html.escape(r['user_id'] or '-')}</span>"
            f"      <span class='meta-pill'>{r['latency_s']}s</span>"
            f"      <span class='meta-pill'>{format_local_time(r['start_time'])}</span>"
            f"    </div>"
            f"    <div class='case-actions'>{btns}</div>"
            f"  </div>"
            f"  <div class='diag-section'>{''.join(diag_blocks)}</div>"
            f"  <details class='scene-details' open>"
            f"    <summary>对话与工具执行现场（Trace: <code>{html.escape(r['trace_id'][:12])}...</code>）</summary>"
            f"    <div class='chat-flow'>{''.join(chat_parts)}</div>"
            f"  </details>"
            f"</div>"
        )

    all_rows = []
    for r in results:
        q_short = r["question"] or r["root_name"]
        cat_label = "正常通过" if not r["has_issue"] else cat_map.get(r["primary_category"], r["primary_category"])
        t_names = ", ".join(t["name"] for t in r.get("tools", [])) or "无"
        t_link = build_ui_link(trace_tpl, r, meta["env"])
        s_link = build_ui_link(sess_tpl, r, meta["env"])
        links = []
        if t_link:
            links.append(f"<a href='{html.escape(t_link)}' target='_blank'>Trace↗</a>")
        if s_link:
            links.append(f"<a href='{html.escape(s_link)}' target='_blank'>多轮↗</a>")
        link_html = " · ".join(links) if links else f"<code>{html.escape(r['trace_id'][:10])}</code>"
        row_cls = "row-issue" if r["has_issue"] else "row-ok"
        all_rows.append(
            f"<tr class='{row_cls}' data-issue='{'1' if r['has_issue'] else '0'}'>"
            f"<td style='white-space:nowrap;'>{format_local_time(r['start_time'])}</td>"
            f"<td>{html.escape(r['user_id'] or '-')}</td>"
            f"<td>{html.escape(truncate_text(q_short, 40))}</td>"
            f"<td><code>{html.escape(t_names)}</code></td>"
            f"<td class='num'>{r['latency_s']}s</td>"
            f"<td>{sev_badge(r['severity'])} {html.escape(cat_label)}</td>"
            f"<td style='white-space:nowrap;'>{link_html}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Agent Trace Automated RCA Report · {html.escape(meta['report_date'])}</title>
<style>
  :root {{
    --bg: #f4f6f9; --card: #ffffff; --border: #e5e7eb; --text: #111827; --muted: #6b7280;
    --primary: #2563eb; --p0: #dc2626; --p0-bg: #fef2f2; --p1: #d97706; --p1-bg: #fffbeb;
    --p2: #2563eb; --p2-bg: #eff6ff; --ok: #16a34a; --ok-bg: #f0fdf4;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif; color: var(--text); background: var(--bg); margin: 0; padding: 24px 16px 72px; line-height: 1.6; }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  .header-card {{ background: var(--card); border-radius: 14px; padding: 24px 28px; box-shadow: 0 2px 12px rgba(15,23,42,0.05); margin-bottom: 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .summary-box {{ margin-top: 16px; background: {'#fffbeb' if issues else '#f0fdf4'}; border: 1px solid {'#fde68a' if issues else '#bbf7d0'}; border-left: 4px solid {'var(--p1)' if issues else 'var(--ok)'}; border-radius: 8px; padding: 14px 18px; font-size: 14px; }}
  .summary-box ul {{ margin: 8px 0 0; padding-left: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin: 4px 0; }}
  .kpi .sub {{ font-size: 12px; color: #4b5563; }}
  .section {{ background: var(--card); border-radius: 14px; padding: 22px 26px; box-shadow: 0 2px 12px rgba(15,23,42,0.04); margin-bottom: 18px; }}
  h2 {{ font-size: 17px; margin: 0 0 14px; padding-left: 10px; border-left: 4px solid var(--primary); display: flex; justify-content: space-between; align-items: center; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 10px; text-align: left; vertical-align: middle; }}
  th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .sub-code {{ font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }}
  .bar-wrap {{ display: inline-block; width: 130px; height: 8px; background: #e5e7eb; border-radius: 99px; overflow: hidden; vertical-align: middle; margin-right: 8px; }}
  .bar-fill {{ height: 100%; background: var(--primary); border-radius: 99px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; vertical-align: middle; }}
  .b-ok {{ background: var(--ok-bg); color: var(--ok); border: 1px solid #bbf7d0; }}
  .b-p0 {{ background: var(--p0-bg); color: var(--p0); border: 1px solid #fecaca; }}
  .b-p1 {{ background: var(--p1-bg); color: var(--p1); border: 1px solid #fde68a; }}
  .b-p2 {{ background: var(--p2-bg); color: var(--p2); border: 1px solid #bfdbfe; }}
  .b-env {{ background: #f3f4f6; color: #374151; border: 1px solid #d1d5db; margin-right: 4px; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 4px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .case-card {{ border: 1px solid var(--border); border-radius: 12px; margin-bottom: 16px; overflow: hidden; background: #fff; }}
  .case-card.sev-p0 {{ border-left: 4px solid var(--p0); }}
  .case-card.sev-p1 {{ border-left: 4px solid var(--p1); }}
  .case-card.sev-p2 {{ border-left: 4px solid var(--p2); }}
  .case-header {{ background: #f9fafb; padding: 12px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
  .case-title {{ display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 14px; }}
  .case-idx {{ font-weight: 700; color: var(--muted); }}
  .meta-pill {{ font-size: 12px; color: #4b5563; background: #fff; border: 1px solid var(--border); padding: 1px 8px; border-radius: 6px; }}
  .case-actions {{ display: flex; gap: 8px; }}
  .btn-link {{ display: inline-block; text-decoration: none; font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 6px; background: var(--primary); color: #fff; }}
  .btn-sec {{ background: #fff; color: var(--primary); border: 1px solid #bfdbfe; }}
  .diag-section {{ padding: 14px 16px; background: #fff; border-bottom: 1px solid var(--border); }}
  .diag-item {{ margin-bottom: 10px; }}
  .diag-item:last-child {{ margin-bottom: 0; }}
  .diag-head {{ margin-bottom: 6px; }}
  .diag-row {{ font-size: 13.5px; margin: 4px 0; }}
  .scene-details {{ padding: 12px 16px; background: #fafbfc; }}
  .scene-details > summary {{ cursor: pointer; font-size: 13px; font-weight: 600; color: #374151; user-select: none; }}
  .sub-details {{ margin: 8px 0; }}
  .sub-details > summary {{ cursor: pointer; font-size: 12.5px; color: var(--primary); }}
  .chat-flow {{ display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }}
  .bubble {{ border-radius: 10px; padding: 10px 14px; font-size: 13.5px; white-space: pre-wrap; word-break: break-word; }}
  .bubble-user {{ background: #eff6ff; border: 1px solid #dbeafe; }}
  .bubble-ai {{ background: #ffffff; border: 1px solid #e5e7eb; }}
  .b-role {{ font-size: 11.5px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }}
  .tools-wrap {{ display: flex; flex-direction: column; gap: 6px; }}
  .tool-box {{ background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; padding: 8px 12px; font-size: 12.5px; }}
  .tool-box > summary {{ cursor: pointer; }}
  .code-pre {{ background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 6px; font-size: 11.5px; overflow-x: auto; max-height: 320px; margin: 8px 0 0; }}
  .filter-btns button {{ border: 1px solid var(--border); background: #fff; padding: 4px 12px; border-radius: 6px; font-size: 12px; cursor: pointer; margin-left: 6px; }}
  .filter-btns button.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
  .row-issue {{ background: #fffdf5; }}
  .muted {{ color: var(--muted); }}
  a {{ color: var(--primary); text-decoration: none; }}
  .footer {{ text-align: center; font-size: 12px; color: var(--muted); margin-top: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header-card">
    <h1>AI Agent 自动评测与轨迹归因报告 · {html.escape(meta['report_date'])}</h1>
    <div class="meta">
      环境 <code>{html.escape(meta['env'] or 'all')}</code> ·
      窗口：近 {meta['hours']} 小时 ·
      样本：<strong>{total}</strong> 条 ·
      裁判：<code>{html.escape(meta['judge_model'])}</code> ·
      分类表：<code>{html.escape(taxonomy.get('version', 'v1'))}</code>
    </div>
    <div class="summary-box">
      <strong>一句话结论：</strong>
      共抽检 <strong>{total}</strong> 条完整轨迹，健康通过 <strong>{ok_count} 条（{pass_rate:.1f}%）</strong>，检出异常 <strong>{len(issues)} 条（{issue_rate:.1f}%）</strong>（P0: {p0_cnt} · P1: {p1_cnt} · P2: {p2_cnt}）。
      <ul>{''.join(summary_items)}</ul>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">健康通过率</div>
      <div class="val" style="color:var(--ok)">{pass_rate:.1f}%</div>
      <div class="sub">通过 {ok_count} / 总抽检 {total}</div>
    </div>
    <div class="kpi">
      <div class="label">检出异常数</div>
      <div class="val" style="color:{'var(--p0)' if p0_cnt else 'var(--p1)' if p1_cnt else 'var(--ok)'}">{len(issues)} 条</div>
      <div class="sub">P0 严重 {p0_cnt} · P1 需关注 {p1_cnt} · P2 优化 {p2_cnt}</div>
    </div>
    <div class="kpi">
      <div class="label">检出来源（硬规则 / AI 裁判）</div>
      <div class="val">{sum(1 for r in issues if any(i['source']=='代码规则' for i in r['issues']))} / {sum(1 for r in issues if any(i['source']=='AI 裁判' for i in r['issues']))}</div>
      <div class="sub">硬规则抓取消/报错/超时，裁判抓静默失败</div>
    </div>
    <div class="kpi">
      <div class="label">头号修复落点</div>
      <div class="val" style="font-size:17px;padding-top:6px;">{html.escape(target_labels.get(target_counter.most_common(1)[0][0], '无') if target_counter else '无异常')}</div>
      <div class="sub">{f"共涉及 {target_counter.most_common(1)[0][1]} 条异常" if target_counter else "全量健康"}</div>
    </div>
  </div>

  <div class="section">
    <h2>一、错误分类分布（Error Taxonomy）</h2>
    <table>
      <thead><tr><th>错误类型</th><th class="num">条数</th><th>占比</th><th>严重度</th><th>主要修复落点</th></tr></thead>
      <tbody>{''.join(cat_rows) if cat_rows else '<tr><td colspan="5" class="muted">本次窗口无异常命中</td></tr>'}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>二、异常轨迹逐条诊断（共 {len(issues)} 条）</h2>
    {''.join(issue_cards) if issue_cards else '<p class="muted">本次窗口内无异常轨迹。</p>'}
  </div>

  <div class="section">
    <h2>
      <span>三、全部抽检明细（共 {total} 条）</span>
      <span class="filter-btns">
        <button class="active" onclick="filterRows('all', this)">全部 ({total})</button>
        <button onclick="filterRows('issue', this)">只看异常 ({len(issues)})</button>
        <button onclick="filterRows('ok', this)">只看正常 ({ok_count})</button>
      </span>
    </h2>
    <table>
      <thead><tr><th>时间</th><th>用户</th><th>输入摘要</th><th>调用工具</th><th class="num">耗时</th><th>判定结果</th><th>Trace 链接</th></tr></thead>
      <tbody id="all-tbody">{''.join(all_rows)}</tbody>
    </table>
  </div>

  <div class="footer">
    Generated by <code>agent-trace-rca</code>
  </div>
</div>
<script>
function filterRows(mode, btn) {{
  document.querySelectorAll('.filter-btns button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#all-tbody tr').forEach(tr => {{
    const isIssue = tr.getAttribute('data-issue') === '1';
    tr.style.display = (mode === 'all' || (mode === 'issue' && isIssue) || (mode === 'ok' && !isIssue)) ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description="agent-trace-rca: Automated Root Cause Attribution for Langfuse v4 Traces")
    parser.add_argument("--env", default="production", help="Langfuse environment filter (empty for all)")
    parser.add_argument("--root-name", default="", help="Root observation name filter (e.g. agent.ChatService/StreamChat)")
    parser.add_argument("--hours", type=int, default=24, help="Lookback window in hours (default: 24)")
    parser.add_argument("--limit", type=int, default=30, help="Max traces to sample (default: 30)")
    parser.add_argument("--judge-model", default="", help=f"OpenAI-compatible judge model (default: env or {DEFAULT_JUDGE_MODEL})")
    parser.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium"], help="Reasoning effort for reasoning models")
    parser.add_argument("--skip-judge", action="store_true", help="Run Layer 1 deterministic rules only (0 token cost)")
    parser.add_argument("--latency-threshold", type=float, default=8.5, help="High latency threshold in seconds")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Path to .env file")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY_PATH, help="Path to Error Taxonomy JSON")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Report output directory")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads")
    args = parser.parse_args()

    env_vars = load_env_file(args.env_file)
    pk = env_vars.get("LANGFUSE_PUBLIC_KEY") or os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sk = env_vars.get("LANGFUSE_SECRET_KEY") or os.environ.get("LANGFUSE_SECRET_KEY", "")
    lf_base = env_vars.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")

    openai_key = env_vars.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    openai_base = env_vars.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE
    judge_model = args.judge_model or env_vars.get("OPENAI_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL

    trace_ui_tpl = env_vars.get("TRACE_UI_URL_TEMPLATE") or os.environ.get("TRACE_UI_URL_TEMPLATE") or f"{lf_base.rstrip('/')}/trace/{{trace_id}}"
    sess_ui_tpl = env_vars.get("SESSION_UI_URL_TEMPLATE") or os.environ.get("SESSION_UI_URL_TEMPLATE") or ""

    if not pk or not sk:
        print("ERROR: Missing LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY", file=sys.stderr)
        return 1
    if not args.skip_judge and not openai_key:
        print("WARN: OPENAI_API_KEY not found, running Layer 1 deterministic rules only.", file=sys.stderr)

    with args.taxonomy.open("r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    lf = LangfuseClient(lf_base, pk, sk)
    since_iso = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    t0 = time.time()
    print(f"[1/4] Fetching up to {args.limit} root observations (env={args.env or 'all'}, hours={args.hours})...")
    roots = lf.fetch_root_observations(args.env, args.root_name, since_iso, args.limit)
    print(f"      Fetched {len(roots)} root observations ({time.time()-t0:.1f}s)")
    if not roots:
        return 0

    print(f"[2/4] Fetching full observation subtrees (workers={args.workers})...")
    t1 = time.time()
    digests: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(lf.fetch_trace_observations, r["traceId"]): r for r in roots}
        for fut in as_completed(fut_map):
            r = fut_map[fut]
            try:
                obs = fut.result()
            except Exception as e:
                print(f"      WARN subtree fetch failed tid={r['traceId'][:10]}: {e}", file=sys.stderr)
                obs = [r]
            digests.append(build_trace_digest(r, obs))
    digests.sort(key=lambda d: d.get("start_time") or "", reverse=True)
    print(f"      Subtrees ready ({time.time()-t1:.1f}s)")

    print(f"[3/4] Running Layer 1 rules + Layer 2 RCA Judge (model={'SKIP' if (args.skip_judge or not openai_key) else judge_model})...")
    t2 = time.time()
    judge = None if args.skip_judge or not openai_key else OpenAIJudge(openai_key, openai_base, judge_model, reasoning_effort=args.reasoning_effort)

    def eval_one(d: dict[str, Any]) -> dict[str, Any]:
        l1 = run_layer1_rules(d, latency_threshold=args.latency_threshold)
        l2 = None
        if judge and d.get("outcome") == "ok" and d.get("final_output"):
            try:
                l2 = judge.judge_trace(taxonomy, d, l1)
            except Exception as e:
                print(f"      WARN judge failed tid={d['trace_id'][:10]}: {e}", file=sys.stderr)
        return merge_attribution(d, l1, l2)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(eval_one, digests):
            results.append(res)
    print(f"      Attribution done ({time.time()-t2:.1f}s)")

    today_str = datetime.now().strftime("%Y-%m-%d")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.out_dir / f"{today_str}-trace-rca.html"
    json_path = args.out_dir / f"{today_str}-trace-rca.json"

    meta = {
        "report_date": today_str,
        "env": args.env,
        "hours": args.hours,
        "since_iso": since_iso,
        "judge_model": "SKIP" if not judge else judge_model,
        "trace_ui_url_template": trace_ui_tpl,
        "session_ui_url_template": sess_ui_tpl,
    }

    html_path.write_text(render_html_report(results, taxonomy, meta), encoding="utf-8")
    json_path.write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    issues = [r for r in results if r["has_issue"]]
    print(f"\n[4/4] Report generated:")
    print(f"  HTML: {html_path}")
    print(f"  JSON: {json_path}")
    print(f"  Total: {len(results)} | Issues: {len(issues)} ({len(issues)/len(results)*100:.1f}%) | Healthy: {len(results)-len(issues)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
