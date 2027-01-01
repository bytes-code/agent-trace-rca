#!/usr/bin/env python3
"""
agent-trace-rca (V2.1.1): Generic Automated Root Cause Attribution (RCA) for AI Agent Traces on Langfuse v4.

Four-stage funnel architecture (zero external dependencies, Python 3.10+ stdlib only):
  0. Layer 0 (Full-Window Scan & Stratified High-Value Sampling, 0 Token):
     Paginate all root observations in the target window to build an unbiased full-window overview,
     isolate synthetic/probe traffic (e.g. prodcheck/smoke), and select the highest-value traces via a
     tiered priority funnel:
       T0 Explicit Hard Issues (100%) -> T1 Active User Chats (priority 100%, cap 50%)
       -> T2 Complex/Special Paths -> T3 Deduplicated Time-Balanced Baseline.
  1. Layer 1 (Deterministic Code Rules, 0 Token):
     Client cancel/timeout, tool/RPC errors, empty/duplicate output, duplicate identical tool calls,
     high latency bottlenecks, plus profile-driven declarative regex rules (zero-code domain rules).
  2. Layer 2 (Trace-Level LLM-as-a-Judge RCA, 1 call per trace):
     Full-context span-level root cause localization against a configurable Error Taxonomy JSON and
     domain rules, with built-in anti-duplication against Layer 1 findings.
  3. Layer 3 (Anti-Bias Reporting):
     Interactive HTML report featuring unbiased full-window KPIs, per-bucket sampling funnel rates,
     isolated synthetic probe health bar, root-cause clusters, full conversation/context/tool replay,
     and structured JSON artifact.
"""

from __future__ import annotations

import argparse
import base64
import html
import inspect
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

SCRIPT_VERSION = "V2.1.1"
DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parent / "taxonomy.example.json"
DEFAULT_DEMO_PATH = Path(__file__).resolve().parent / "demo_traces.example.json"
DEFAULT_PROFILE_EXAMPLE_PATH = Path(__file__).resolve().parent / "profile.example.json"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "reports"
DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"
DEFAULT_BASELINE_RESERVE_RATIO = 0.2
DEFAULT_CASCADE_GRAY_ZONE = 0.75
DEFAULT_CALIBRATION_MAX_AGE_DAYS = 30
DEFAULT_MIN_CLUSTER_SIZE = 2
SYMPTOM_CATEGORIES = frozenset({"HIGH_LATENCY_BOTTLENECK", "CLIENT_CANCEL_OR_TIMEOUT"})
WRAPPER_SPAN_TYPES = frozenset({"AGENT", "CHAIN", "WORKFLOW", "GRAPH"})
DEFAULT_REMEDIATION_TARGETS = frozenset({
    "system_prompt",
    "skill_prompt",
    "tool_schema",
    "retrieval_or_memory",
    "backend_code",
    "client_ux",
    "none",
})
VALID_SEVERITIES = frozenset({"P0", "P1", "P2"})

DEFAULT_SYNTHETIC_EXACT = {"prodcheck", "healthcheck", "smoke", "smoketest", "eval", "canary", "qa"}
DEFAULT_SYNTHETIC_PREFIXES = ("prodcheck", "healthcheck", "smoke_", "smoke-", "eval_", "eval-", "test_", "test-", "qa_")
DEFAULT_SYNTHETIC_SUBSTRINGS = ("-smoke", "_smoke", "-canary", "_canary", "smoketest", "healthcheck")

BUCKET_META: dict[str, dict[str, str]] = {
    "T0_EXPLICIT_ISSUE": {
        "label": "T0 显性出事",
        "short": "T0 显性异常",
        "desc": "报错、超时、>=2s 取消、空/重复输出、高延迟或命中配置硬规则（全窗口真实用户 100% 必选）",
    },
    "T1_USER_CHAT": {
        "label": "T1 真实主动对话",
        "short": "T1 主动对话",
        "desc": "真实用户主动提问与连续多轮追问（优先 100% 必选，最易暴露语义/工具/多轮问题）",
    },
    "T2_COMPLEX_OR_SPECIAL": {
        "label": "T2 复杂/特色路径",
        "short": "T2 复杂路径",
        "desc": "特色入口、小语种、或接近延迟阈值的偏慢请求",
    },
    "T3_PAGE_BASELINE": {
        "label": "T3 常规基线抽样",
        "short": "T3 常规基线",
        "desc": "按 (用户, 入口/页面) 去重限额 + 全天 4 时段轮询均匀覆盖的常规基线",
    },
    "T4_SYNTHETIC_CHECK": {
        "label": "T4 巡检/测试流量",
        "short": "T4 测试流量",
        "desc": "自动化探活/压测/巡检流量（默认不占真实用户裁判配额，仅在 0 Token 全量大盘中体检）",
    },
}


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


def validate_profile(profile: Any) -> dict[str, Any]:
    """Validate profile schema eagerly so misconfigurations fail fast at load time."""
    if not isinstance(profile, dict):
        raise ValueError(f"Profile root must be a JSON object, got {type(profile).__name__}")
    str_list_fields = (
        "root_names",
        "synthetic_users",
        "synthetic_prefixes",
        "synthetic_substrings",
        "special_root_keywords",
        "baseline_page_names",
        "context_preview_prefixes",
        "domain_rules",
    )
    for field in str_list_fields:
        if field in profile and profile[field] is not None:
            _validate_str_list(profile[field], field)
    if "baseline_reserve_ratio" in profile and profile["baseline_reserve_ratio"] is not None:
        raw_ratio = profile["baseline_reserve_ratio"]
        if not isinstance(raw_ratio, (int, float)) or isinstance(raw_ratio, bool) or not (0.0 <= float(raw_ratio) <= 0.8):
            raise ValueError("Profile field 'baseline_reserve_ratio' must be a number in [0.0, 0.8]")
    if "output_regex_rules" in profile and profile["output_regex_rules"] is not None:
        rules = profile["output_regex_rules"]
        if not isinstance(rules, list) or any(not isinstance(r, dict) for r in rules):
            raise ValueError("Profile field 'output_regex_rules' must be a list of rule objects")
        for idx, rule in enumerate(rules):
            flags = re.IGNORECASE if rule.get("ignore_case", True) else 0
            pats = rule.get("patterns")
            if pats is not None:
                pat_list = _validate_str_list(pats, f"output_regex_rules[{idx}].patterns")
                for p in pat_list:
                    try:
                        re.compile(p, flags)
                    except re.error as exc:
                        raise ValueError(f"Invalid regex in output_regex_rules[{idx}].patterns ({p!r}): {exc}") from exc
            excl = rule.get("exclude_before_regex")
            if excl is not None:
                if not isinstance(excl, str):
                    raise ValueError(f"Profile field 'output_regex_rules[{idx}].exclude_before_regex' must be a string")
                try:
                    re.compile(excl, flags)
                except re.error as exc:
                    raise ValueError(f"Invalid regex in output_regex_rules[{idx}].exclude_before_regex ({excl!r}): {exc}") from exc
    return profile


def load_profile(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    return validate_profile(json.loads(path.read_text(encoding="utf-8")))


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


def _local_period_slot(iso_str: str | None) -> int:
    """Map ISO timestamp to 4 local 6-hour slots: 0(00-06), 1(06-12), 2(12-18), 3(18-24)."""
    if not iso_str:
        return 0
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone()
        return dt.hour // 6
    except Exception:
        return 0


def _validate_str_list(val: Any, field_name: str) -> list[str]:
    if not isinstance(val, (list, tuple)) or any(not isinstance(item, str) for item in val):
        raise ValueError(f"Profile field '{field_name}' must be a list of strings, got {type(val).__name__}")
    return [item for item in val if item]


def classify_traffic_type(user_id: str, session_id: str = "", profile: dict[str, Any] | None = None) -> str:
    """Distinguish real user traffic from synthetic probes/healthchecks."""
    prof = profile or {}
    raw_users = prof.get("synthetic_users")
    extra_users = _validate_str_list(raw_users, "synthetic_users") if raw_users is not None else []
    raw_prefixes = prof.get("synthetic_prefixes")
    extra_prefixes = _validate_str_list(raw_prefixes, "synthetic_prefixes") if raw_prefixes is not None else []

    exact = {s.lower() for s in extra_users} | DEFAULT_SYNTHETIC_EXACT
    prefixes = tuple(s.lower() for s in extra_prefixes) + DEFAULT_SYNTHETIC_PREFIXES

    if "synthetic_substrings" in prof and prof["synthetic_substrings"] is not None:
        sub_list = _validate_str_list(prof["synthetic_substrings"], "synthetic_substrings")
        substrings = tuple(dict.fromkeys(s.lower() for s in sub_list))
    else:
        substrings = DEFAULT_SYNTHETIC_SUBSTRINGS

    uid = (user_id or "").strip().lower()
    sid = (session_id or "").strip().lower()
    if uid in exact or (uid and uid.startswith(prefixes)):
        return "synthetic_check"
    if sid and sid.startswith(prefixes):
        return "synthetic_check"
    if substrings and ((uid and any(sub in uid for sub in substrings)) or (sid and any(sub in sid for sub in substrings))):
        return "synthetic_check"
    return "real_user"


def eval_declarative_regex_rules(final_out: str, profile: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run profile-configured zero-cost Layer 1 regex rules on final output."""
    if not final_out:
        return []
    rules = (profile or {}).get("output_regex_rules") or []
    findings: list[dict[str, Any]] = []
    for rule in rules:
        req_sub = rule.get("require_substring")
        if req_sub and req_sub not in final_out:
            continue
        flags = re.IGNORECASE if rule.get("ignore_case", True) else 0
        excl_pat = re.compile(rule["exclude_before_regex"], flags) if rule.get("exclude_before_regex") else None
        hits: list[str] = []
        for pat_str in rule.get("patterns") or []:
            pat = re.compile(pat_str, flags)
            for m in pat.finditer(final_out):
                if excl_pat:
                    prefix_ctx = final_out[max(0, m.start() - 20): m.start()]
                    if excl_pat.search(prefix_ctx):
                        continue
                txt = m.group(0).replace("**", "").strip().strip("*").strip()
                if txt and txt not in hits:
                    hits.append(txt)
        if hits:
            tpl = rule.get("causal_template") or "命中确定性规则 {rule_id}：{hits}"
            findings.append({
                "rule_id": rule.get("id") or "custom_regex",
                "category": rule.get("category") or "DATA_HALLUCINATION",
                "severity": rule.get("severity") or "P2",
                "first_failure_span_id": "root",
                "first_failure_span_name": rule.get("span_name") or "answer_llm",
                "causal_chain": tpl.format(rule_id=rule.get("id", ""), hits="、".join(hits[:4])),
                "remediation_target": rule.get("remediation_target") or "system_prompt",
                "actionable_fix": rule.get("actionable_fix") or "",
                "dedup_judge_keywords": rule.get("dedup_judge_keywords") or [],
            })
    return findings


class LangfuseClient:
    def __init__(self, base_url: str, public_key: str, secret_key: str, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        token = base64.b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode("ascii")
        self.headers = {"Authorization": f"Basic {token}"}
        self.timeout = timeout

    def query_observations_page(self, params: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        clean_params = {k: v for k, v in params.items() if v is not None and v != ""}
        qs = urllib.parse.urlencode(clean_params)
        url = f"{self.base_url}/api/public/v2/observations?{qs}"
        req = urllib.request.Request(url, headers=self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            cursor = meta.get("cursor")
            return data.get("data", []), (str(cursor) if cursor else None)

    def query_observations(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows, _ = self.query_observations_page(params)
        return rows

    def fetch_all_root_observations(
        self,
        env_name: str,
        root_names: list[str],
        since_iso: str,
        max_scan: int = 600,
    ) -> list[dict[str, Any]]:
        """Paginate all root observations in window across one or more root names."""
        names = [n.strip() for n in root_names if n and n.strip()] or [""]
        by_trace: dict[str, dict[str, Any]] = {}
        page_size = 100
        for name in names:
            cursor: str | None = None
            fetched = 0
            while fetched < max_scan:
                params: dict[str, Any] = {
                    "fromStartTime": since_iso,
                    "limit": min(page_size, max_scan - fetched),
                    "fields": "core,basic,metadata,time,io,usage",
                }
                if env_name:
                    params["environment"] = env_name
                if name:
                    params["name"] = name
                if cursor:
                    params["cursor"] = cursor
                rows, next_cursor = self.query_observations_page(params)
                if not rows:
                    break
                fetched += len(rows)
                for row in rows:
                    if row.get("parentObservationId"):
                        continue
                    tid = row.get("traceId")
                    if tid and tid not in by_trace:
                        by_trace[tid] = row
                if not next_cursor or len(rows) < params["limit"]:
                    break
                cursor = next_cursor
        return sorted(by_trace.values(), key=lambda r: r.get("startTime") or "", reverse=True)

    def fetch_root_observations(self, env_name: str, root_name: str, since_iso: str, limit: int) -> list[dict[str, Any]]:
        return self.fetch_all_root_observations(env_name, [root_name] if root_name else [], since_iso, max_scan=max(limit * 3, 300))[:limit]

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

    def judge_trace(
        self,
        taxonomy: dict[str, Any],
        trace_digest: dict[str, Any],
        code_findings: list[dict[str, Any]],
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        domain_rules = list(taxonomy.get("domain_rules") or []) + list((profile or {}).get("domain_rules") or [])
        rules_text = "\n".join(f"- {r}" for r in domain_rules) if domain_rules else "- 仅基于完整 Trace 证据做客观归因。"

        system_prompt = (
            "你是资深 AI Agent 质量与轨迹归因专家（RCA Engineer），负责审查 AI Agent 的完整执行轨迹。\n"
            "你的任务是做【轨迹级首个故障点定位】，只报真正影响用户体验或事实准确性的明确问题。\n"
            "请严格遵守以下原则：\n"
            "1. 仔细核对完整输入、llm_context（包含多轮对话历史、记忆与预加载数据）、每个 Tool 的完整入参和返回结果、以及最终输出文本。\n"
            "2. 【禁止重复上报 Layer 1 硬规则】`layer1_code_findings` 仅供知晓已被代码规则捕获的问题，严禁把 Layer 1 已报的纯高延迟（HIGH_LATENCY_BOTTLENECK）、取消/超时、工具报错、空输出或确定性规则问题再次输出为 UNKNOWN_NEW_FAILURE 或重复项！若除 Layer 1 问题外回答内容与工具使用均正常，必须输出 has_issue=false, severity='NONE', primary_category='OK'。\n"
            "3. 严格避免吹毛求疵与误报：只有存在明确、可验证的软硬伤时才判 has_issue=true；对于正常合理的解释、概念通俗转述或常规条件式建议，一律判 has_issue=false。\n"
            "4. 若发现问题，必须定位【最先出错的 Span】（first_failure_span_id 与 first_failure_span_name），用简洁大白话写清因果链（causal_chain），并指明具体的非 none 修复落点（remediation_target）与非空可执行建议（actionable_fix）。\n"
            "5. 【先推理后定罪】必须先在 reasoning 字段中逐项核对事实证据与领域规则，再依据推理结论填写 has_issue；严禁先写 has_issue=true 又在 causal_chain 中自我推翻。若推理后未发现明确可验证的软错误，必须输出 has_issue=false, severity='NONE', primary_category='OK', remediation_target='none', actionable_fix=''。\n"
            "6. 必须只输出合法 JSON。\n\n"
            f"领域补充规则：\n{rules_text}\n\n"
            f"可用软错误分类表（Error Taxonomy）：\n{json.dumps(judge_cats, ensure_ascii=False, indent=2)}\n\n"
            "输出 JSON Schema（严格按字段顺序，先完成 reasoning 再给结论）：\n"
            "{\n"
            '  "reasoning": "<先逐项核对用户输入、上下文/工具证据与最终回复，确认是否存在明确可验证的软错误>",\n'
            '  "has_issue": true | false,\n'
            '  "severity": "P0" | "P1" | "P2" | "NONE",\n'
            '  "primary_category": "<category_id 或 OK>",\n'
            '  "secondary_categories": ["<optional_category_id>"],\n'
            '  "first_failure_span_id": "<具体 observation id 或 root>",\n'
            '  "first_failure_span_name": "<节点名>",\n'
            '  "causal_chain": "<大白话说明：第几步做了什么 -> 导致最终回复哪里错了；无问题写 正常>",\n'
            '  "remediation_target": "system_prompt" | "skill_prompt" | "tool_schema" | "retrieval_or_memory" | "backend_code" | "client_ux" | "none",\n'
            '  "actionable_fix": "<具体可执行的修改建议；无问题留空>",\n'
            '  "confidence": 0.92\n'
            "}"
        )

        user_payload = {
            "trace_digest": {
                k: v for k, v in trace_digest.items()
                if k not in ("history_turns_display", "tools_display", "context_preview", "page_data_preview")
            },
            "layer1_code_findings": code_findings,
        }

        return self._chat_json(system_prompt, user_payload, max_completion_tokens=2000)

    def _chat_json(self, system_prompt: str, user_payload: Any, max_completion_tokens: int = 2000) -> dict[str, Any]:
        req_payload: dict[str, Any] = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "max_completion_tokens": max_completion_tokens,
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

    def cluster_issue_items(
        self,
        items: list[dict[str, Any]],
        cat_map: dict[str, str],
        allowed_targets: set[str] | frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Single-call lightweight Axial Coding reducer (Docent Reduce-style):
        Groups residual root-cause issue summaries by shared actionable fix rather than raw logs.
        """
        compact_items = [
            {
                "item_id": it["item_id"],
                "category": it["category"],
                "category_name": cat_map.get(it["category"], it["category"]),
                "severity": it["severity"],
                "span_name": truncate_text(redact_sensitive_text(str(it["span_name"])), 120),
                "remediation_target": it["remediation_target"],
                "causal_chain": truncate_text(redact_sensitive_text(str(it["causal_chain"])), 240),
            }
            for it in items
        ]
        target_choices = sorted(
            (set(allowed_targets) if allowed_targets is not None else set(DEFAULT_REMEDIATION_TARGETS)) - {"none"}
        )
        targets_schema = " | ".join(f'"{t}"' for t in target_choices) or '"system_prompt"'
        system_prompt = (
            "你是资深 AI Agent 错误分析与轴向归簇（Axial Coding）专家。\n"
            "输入是一批尚未命中预设规则的线上故障诊断条目（每条有唯一 item_id 和一句话因果链）。\n"
            "请按【能否通过同一处代码/提示词/技能/工具改动一起修复】的原则，将语义同根的条目归并为具体、可落地的病灶簇。\n"
            "严格遵守：\n"
            "1. 只有真正属于同一具体病灶的条目才能合并；彼此无关的独立个案不要强行硬凑，各自保留为单条分组即可。\n"
            "2. 每个输入 item_id 必须且只能出现在一个分组的 item_ids 列表中，严禁编造不存在的 item_id。\n"
            "3. 分组标题（title）用简短清晰的大白话直指具体病根（10–24字），不要只复读泛泛的大类名。\n"
            "4. 必须只输出合法 JSON：\n"
            "{\n"
            '  "clusters": [\n'
            "    {\n"
            '      "title": "<具体病灶大白话标题>",\n'
            '      "desc": "<一句话说清共性病根与统一修法>",\n'
            f'      "remediation_target": {targets_schema},\n'
            '      "item_ids": ["I0", "I3"]\n'
            "    }\n"
            "  ]\n"
            "}"
        )
        data = self._chat_json(system_prompt, {"items": compact_items}, max_completion_tokens=1600)
        raw_clusters = data.get("clusters") if isinstance(data, dict) else None
        if not isinstance(raw_clusters, list):
            raise ValueError("Axial reducer response missing 'clusters' list")
        return [c for c in raw_clusters if isinstance(c, dict)]


def detect_model_family(model_name: str) -> str:
    """Infer coarse model vendor/family to warn against correlated same-family cascade errors."""
    raw = (model_name or "").strip().lower()
    if not raw:
        return "unknown"
    parts = [p for p in re.split(r"[/:\s]+", raw) if p]
    for p in parts:
        if p in ("openai", "anthropic", "google", "deepseek", "qwen", "meta", "mistral", "xai", "cohere"):
            return p
    slug = parts[-1] if parts else raw
    if slug.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    if "claude" in slug:
        return "anthropic"
    if "gemini" in slug:
        return "google"
    if "deepseek" in slug:
        return "deepseek"
    if "qwen" in slug:
        return "qwen"
    if "llama" in slug:
        return "meta"
    if "mistral" in slug or "mixtral" in slug:
        return "mistral"
    if "grok" in slug:
        return "xai"
    return slug.split("-", 1)[0]


class CascadeJudge:
    """
    Two-stage cascade judge (cheap Stage-1 screener -> independent Stage-2 flagship verifier).
    Stage-2 judges blind (without seeing Stage-1's verdict) to prevent anchoring/sycophancy bias.
    """

    def __init__(self, stage1_judge: Any, stage2_judge: Any, gray_zone_threshold: float = DEFAULT_CASCADE_GRAY_ZONE):
        if not isinstance(gray_zone_threshold, (int, float)) or isinstance(gray_zone_threshold, bool) or not (0.0 <= gray_zone_threshold <= 1.0):
            raise ValueError("gray_zone_threshold must be a float in [0.0, 1.0]")
        self.stage1_judge = stage1_judge
        self.stage2_judge = stage2_judge
        self.gray_zone_threshold = float(gray_zone_threshold)
        self.stage1_family = detect_model_family(getattr(stage1_judge, "model", ""))
        self.stage2_family = detect_model_family(getattr(stage2_judge, "model", ""))
        self.same_family_warning = (
            self.stage1_family != "unknown"
            and self.stage1_family == self.stage2_family
        )
        self.model = f"{getattr(stage1_judge, 'model', 'stage1')} -> {getattr(stage2_judge, 'model', 'stage2')}"

    def judge_trace_with_audit(
        self,
        taxonomy: dict[str, Any],
        trace_digest: dict[str, Any],
        code_findings: list[dict[str, Any]],
        profile: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        s1 = self.stage1_judge.judge_trace(taxonomy, trace_digest, code_findings, profile=profile)
        s1_issue = bool(s1.get("has_issue"))
        s1_cat = s1.get("primary_category") or ("OK" if not s1_issue else "UNKNOWN_NEW_FAILURE")
        raw_conf = s1.get("confidence")
        s1_conf = float(raw_conf) if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool) else None

        escalate = False
        escalation_reason = ""
        if s1_issue and s1_cat != "OK":
            escalate = True
            escalation_reason = "stage1_flagged_issue"
        elif s1_conf is not None and s1_conf < self.gray_zone_threshold:
            escalate = True
            escalation_reason = f"gray_zone_confidence<{self.gray_zone_threshold:.2f}"

        audit: dict[str, Any] = {
            "mode": "two_stage",
            "stage1_model": getattr(self.stage1_judge, "model", ""),
            "stage2_model": getattr(self.stage2_judge, "model", ""),
            "stage1_family": self.stage1_family,
            "stage2_family": self.stage2_family,
            "same_family_warning": self.same_family_warning,
            "stage1_has_issue": s1_issue,
            "stage1_primary": s1_cat,
            "stage1_confidence": s1_conf,
            "escalated": escalate,
            "escalation_reason": escalation_reason,
            "stage2_has_issue": None,
            "stage2_primary": "",
            "stage2_confidence": None,
            "disagreement": False,
            "outcome": "stage1_pass",
        }
        if not escalate:
            return s1, audit

        try:
            # Independent blind verification (do NOT leak Stage-1 verdict to prevent anchoring bias)
            s2 = self.stage2_judge.judge_trace(taxonomy, trace_digest, code_findings, profile=profile)
        except Exception as exc:
            audit["outcome"] = "stage2_error_fallback"
            audit["stage2_error"] = truncate_text(str(exc), 200)
            return s1, audit

        s2_issue = bool(s2.get("has_issue"))
        s2_cat = s2.get("primary_category") or ("OK" if not s2_issue else "UNKNOWN_NEW_FAILURE")
        raw_s2_conf = s2.get("confidence")
        s2_conf = float(raw_s2_conf) if isinstance(raw_s2_conf, (int, float)) and not isinstance(raw_s2_conf, bool) else None

        audit["stage2_has_issue"] = s2_issue
        audit["stage2_primary"] = s2_cat
        audit["stage2_confidence"] = s2_conf
        audit["disagreement"] = (s1_issue != s2_issue) or (s1_issue and s2_issue and s1_cat != s2_cat)
        if s1_issue and s2_issue:
            audit["outcome"] = "stage2_confirmed"
        elif s1_issue and not s2_issue:
            audit["outcome"] = "stage2_overturned_fp"
        elif not s1_issue and s2_issue:
            audit["outcome"] = "stage2_caught_gray_fn"
        else:
            audit["outcome"] = "stage2_confirmed_ok"
        return s2, audit

    def cluster_issue_items(
        self,
        items: list[dict[str, Any]],
        cat_map: dict[str, str],
        allowed_targets: set[str] | frozenset[str] | None = None,
    ) -> list[dict[str, Any]]:
        return _invoke_axial_reducer(self.stage1_judge, items, cat_map, allowed_targets=allowed_targets)

    def judge_trace(
        self,
        taxonomy: dict[str, Any],
        trace_digest: dict[str, Any],
        code_findings: list[dict[str, Any]],
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        verdict, _ = self.judge_trace_with_audit(taxonomy, trace_digest, code_findings, profile=profile)
        return verdict


def extract_message_text(msg: dict[str, Any]) -> str:
    """Support both OpenAI messages.content and OTel GenAI messages.parts[].content."""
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
    """Extract dynamic LLM context (multi-turn history + preloaded context) from longest GENERATION span."""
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
            if idx == 0 and role == "system" and (text.startswith("# Who you are") or len(text) > 1500):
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


def extract_context_preview(llm_ctx: list[dict[str, str]], profile: dict[str, Any] | None = None) -> dict[str, str]:
    """Extract key structured lines from system context using profile-configured prefixes."""
    prefixes = (profile or {}).get("context_preview_prefixes") or []
    if not prefixes:
        return {}
    preview: dict[str, str] = {}
    for m in llm_ctx:
        if m.get("role") != "system":
            continue
        for line in (m.get("content") or "").splitlines():
            for prefix in prefixes:
                if line.startswith(prefix):
                    k = prefix.rstrip(":").strip()
                    val = line[len(prefix):].strip()
                    if len(val) > 1600:
                        val = val[:400] + " ... [middle omitted] ... " + val[-1100:]
                    preview[k] = val
    return preview


def _extract_outcome(root: dict[str, Any]) -> str:
    md = root.get("metadata") or {}
    attrs = md.get("attributes") if isinstance(md.get("attributes"), dict) else {}
    for k, v in list(md.items()) + list(attrs.items()):
        if str(k).endswith(".outcome") or k == "outcome":
            return str(v)
    return "error" if root.get("level") == "ERROR" else "ok"


def _root_quick_profile(root: dict[str, Any], latency_threshold: float, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """0-token fast root profiling for full-window overview and stratified sampling."""
    prof = profile or {}
    inp_obj = parse_json_maybe(root.get("input"))
    out_raw = root.get("output")
    out_str = (out_raw if isinstance(out_raw, str) else json.dumps(out_raw, ensure_ascii=False) if out_raw else "").strip()
    md = root.get("metadata") or {}
    outcome = _extract_outcome(root).lower()
    status_msg = str(root.get("statusMessage") or "")
    session_id = str(root.get("sessionId") or inp_obj.get("session_id") or md.get("session_id") or "")
    user_id = str(root.get("userId") or inp_obj.get("user_id") or "")
    root_name = str(root.get("name") or "")
    latency_s = round(root.get("latency") or 0.0, 2)
    level = str(root.get("level") or "")
    mode = "page_analysis" if inp_obj.get("page_context") and not inp_obj.get("question") else "user_chat"
    page_name = str((inp_obj.get("page_context") or {}).get("page") or "") if isinstance(inp_obj.get("page_context"), dict) else ""
    resp_lang = str(inp_obj.get("response_language") or "").lower()
    traffic_type = classify_traffic_type(user_id, session_id, prof)

    explicit_reasons: list[str] = []
    is_timeout = "DEADLINE" in status_msg.upper() or "TIMEOUT" in status_msg.upper()
    is_cancel = outcome == "canceled" or "CANCEL" in status_msg.upper()
    if is_timeout:
        explicit_reasons.append("超时中断")
    elif is_cancel and latency_s >= 2.0:
        explicit_reasons.append(f"等待 {latency_s}s 取消")
    elif level == "ERROR" and not is_cancel:
        explicit_reasons.append("根 Span 报错")
    if outcome == "ok" and not out_str:
        explicit_reasons.append("ok 但空回复")
    elif outcome == "ok" and len(out_str) > 40:
        mid = len(out_str) // 2
        head_chunk = out_str[: min(40, mid)].strip()
        if head_chunk and out_str.count(head_chunk) >= 2:
            explicit_reasons.append("输出重复拼接")
    if outcome == "ok" and latency_s >= latency_threshold:
        explicit_reasons.append(f"高延迟 {latency_s}s")
    if outcome == "ok" and out_str:
        for rf in eval_declarative_regex_rules(out_str, prof):
            explicit_reasons.append(rf.get("rule_id") or "命中硬规则")

    special_reasons: list[str] = []
    special_kws = tuple(k.lower() for k in prof.get("special_root_keywords", []))
    baseline_pages = set(prof.get("baseline_page_names", []))
    if (special_kws and any(k in root_name.lower() for k in special_kws)) or (
        page_name and baseline_pages and page_name not in baseline_pages
    ):
        special_reasons.append(f"特色入口({root_name or page_name})")
    if resp_lang and not resp_lang.startswith(("en", "zh")):
        special_reasons.append(f"小语种({resp_lang})")
    slow_warn = float(prof.get("slow_warn_threshold", 6.0))
    if mode == "page_analysis" and slow_warn <= latency_s < latency_threshold:
        special_reasons.append(f"偏慢请求({latency_s}s)")

    return {
        "root": root,
        "trace_id": root.get("traceId") or "",
        "root_id": root.get("id") or "",
        "user_id": user_id,
        "session_id": session_id,
        "traffic_type": traffic_type,
        "mode": mode,
        "page_name": page_name,
        "root_name": root_name,
        "start_time": root.get("startTime") or "",
        "latency_s": latency_s,
        "outcome": outcome,
        "slot": _local_period_slot(root.get("startTime")),
        "explicit_reasons": explicit_reasons,
        "special_reasons": special_reasons,
    }


def _round_robin_by_slot(items: list[dict[str, Any]], quota: int, user_key_cap: int, used_counts: Counter) -> list[dict[str, Any]]:
    if quota <= 0 or not items:
        return []
    by_slot: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for it in items:
        by_slot[it["slot"]].append(it)
    picked: list[dict[str, Any]] = []
    while len(picked) < quota:
        progressed = False
        for s in (3, 2, 1, 0):
            queue = by_slot[s]
            while queue:
                cand = queue.pop(0)
                key = (cand["user_id"], cand["page_name"] or cand["root_name"] or cand["mode"])
                if used_counts[key] >= user_key_cap:
                    continue
                used_counts[key] += 1
                picked.append(cand)
                progressed = True
                break
            if len(picked) >= quota:
                break
        if not progressed:
            break
    return picked


def sample_high_value_roots(
    all_roots: list[dict[str, Any]],
    limit: int,
    latency_threshold: float = 8.5,
    include_synthetic: bool = False,
    profile: dict[str, Any] | None = None,
    baseline_reserve_ratio: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, Any]]:
    """
    Five-tier high-value stratified sampler (0 Token):
      - Scans all window roots to produce an unbiased window_overview.
      - Excludes synthetic/probe traffic from the main judge quota by default.
      - Reserves a protected baseline quota (default 20%) so T0 error spikes never starve T3 (or T1 in chat-only apps).
      - Allocates remaining budget: T0 Explicit Issues -> T1 Active User Chats -> T2 Complex/Special -> T3 Baseline.
    """
    raw_ratio = (
        baseline_reserve_ratio
        if baseline_reserve_ratio is not None
        else (profile or {}).get("baseline_reserve_ratio", DEFAULT_BASELINE_RESERVE_RATIO)
    )
    if not isinstance(raw_ratio, (int, float)) or isinstance(raw_ratio, bool) or not (0.0 <= float(raw_ratio) <= 0.8):
        raise ValueError("baseline_reserve_ratio must be a float in [0.0, 0.8]")
    reserve_ratio = float(raw_ratio)

    profiles = [_root_quick_profile(r, latency_threshold, profile) for r in all_roots]
    real_profiles = [p for p in profiles if p["traffic_type"] != "synthetic_check"]
    syn_profiles = [p for p in profiles if p["traffic_type"] == "synthetic_check"]

    real_times = [p["start_time"] for p in real_profiles if p["start_time"]]
    all_times = [p["start_time"] for p in profiles if p["start_time"]]
    real_explicit_all = [p for p in real_profiles if p["explicit_reasons"]]
    syn_explicit_all = [p for p in syn_profiles if p["explicit_reasons"]]

    explicit_breakdown = Counter()
    for p in real_explicit_all:
        for reason in p["explicit_reasons"]:
            if reason.startswith(("等待", "客户端取消")):
                tag = "客户端取消"
            elif reason.startswith("高延迟"):
                tag = "高延迟"
            else:
                tag = reason
            explicit_breakdown[tag] += 1

    pool_t0: list[dict[str, Any]] = []
    pool_t1: list[dict[str, Any]] = []
    pool_t2: list[dict[str, Any]] = []
    pool_t3: list[dict[str, Any]] = []
    for p in real_profiles:
        if p["explicit_reasons"]:
            pool_t0.append(p)
        elif p["mode"] == "user_chat":
            pool_t1.append(p)
        elif p["special_reasons"]:
            pool_t2.append(p)
        else:
            pool_t3.append(p)

    # Hard baseline reserve: protects normal non-explicit traffic (T3 first; T1 fallback in chat-only apps)
    total_reserve = min(limit, int(limit * reserve_ratio))
    t3_reserve = min(len(pool_t3), total_reserve)
    t1_reserve = min(len(pool_t1), max(0, total_reserve - t3_reserve))

    window_overview = {
        "total_roots": len(profiles),
        "real_user_total": len(real_profiles),
        "real_user_chat_total": sum(1 for p in real_profiles if p["mode"] == "user_chat"),
        "real_user_page_total": sum(1 for p in real_profiles if p["mode"] == "page_analysis"),
        "real_user_unique_users": len({p["user_id"] for p in real_profiles if p["user_id"]}),
        "real_user_explicit_issues": len(real_explicit_all),
        "real_user_explicit_rate_pct": round(len(real_explicit_all) / len(real_profiles) * 100, 1) if real_profiles else 0.0,
        "real_user_explicit_breakdown": dict(explicit_breakdown),
        "baseline_reserve_ratio": reserve_ratio,
        "baseline_reserved_slots": t3_reserve + t1_reserve,
        "synthetic_total": len(syn_profiles),
        "synthetic_explicit_issues": len(syn_explicit_all),
        "synthetic_sample_issues": [
            {"trace_id": p["trace_id"], "root_id": p["root_id"], "user_id": p["user_id"], "latency_s": p["latency_s"], "reasons": p["explicit_reasons"]}
            for p in syn_explicit_all[:8]
        ],
        "window_earliest": format_local_time(min(all_times)) if all_times else "",
        "window_latest": format_local_time(max(all_times)) if all_times else "",
        "real_earliest": format_local_time(min(real_times)) if real_times else "",
        "real_latest": format_local_time(max(real_times)) if real_times else "",
    }

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    used_user_key: Counter = Counter()

    def add_item(p: dict[str, Any], bucket: str, reason: str) -> None:
        tid = p["trace_id"]
        if tid in selected_ids:
            return
        selected_ids.add(tid)
        r_copy = dict(p["root"])
        r_copy["_sampling_bucket"] = bucket
        r_copy["_sampling_reason"] = reason
        selected.append(r_copy)
        used_user_key[(p["user_id"], p["page_name"] or p["root_name"] or p["mode"])] += 1

    # T0: Explicit hard issues (capped to preserve baseline reserve)
    t0_cap = max(0, limit - t3_reserve - t1_reserve)
    for p in pool_t0[:t0_cap]:
        add_item(p, "T0_EXPLICIT_ISSUE", "、".join(p["explicit_reasons"]))

    # T1: Active user chats (respects T3 reserve, honors T1 fallback reserve in chat-only apps)
    avail_before_t3 = max(0, limit - len(selected) - t3_reserve)
    t1_cap = max(10, limit // 2) if (pool_t2 or pool_t3) else limit
    t1_cap = max(t1_cap, t1_reserve)
    t1_quota = min(len(pool_t1), avail_before_t3, t1_cap)
    sess_counts = Counter(p["session_id"] for p in pool_t1 if p["session_id"])
    pool_t1_sorted = sorted(
        pool_t1,
        key=lambda p: (1 if (p["session_id"] and sess_counts[p["session_id"]] >= 2) else 0, p["start_time"]),
        reverse=True,
    )
    for p in pool_t1_sorted[:t1_quota]:
        turns = sess_counts[p["session_id"]] if p["session_id"] else 1
        add_item(p, "T1_USER_CHAT", f"真实用户多轮对话({turns}轮)" if turns >= 2 else "真实用户主动提问")

    syn_picked = 0
    avail_before_t3 = max(0, limit - len(selected) - t3_reserve)
    if include_synthetic and syn_profiles and avail_before_t3 > 0:
        syn_quota = min(5, avail_before_t3, len(syn_profiles))
        syn_sorted = sorted(syn_profiles, key=lambda p: (1 if p["explicit_reasons"] else 0, p["start_time"]), reverse=True)
        for p in syn_sorted[:syn_quota]:
            add_item(p, "T4_SYNTHETIC_CHECK", "、".join(p["explicit_reasons"]) if p["explicit_reasons"] else "巡检测试抽样")
            syn_picked += 1

    # T2: Complex / special paths (never encroach on T3 reserved slots)
    rem_before_t3 = max(0, limit - len(selected) - t3_reserve)
    t2_quota = min(len(pool_t2), rem_before_t3, max(4, rem_before_t3 // 2)) if pool_t3 else min(len(pool_t2), rem_before_t3)
    for p in _round_robin_by_slot(pool_t2, t2_quota, user_key_cap=2, used_counts=used_user_key):
        add_item(p, "T2_COMPLEX_OR_SPECIAL", "、".join(p["special_reasons"]))

    # T3: Deduplicated time-balanced baseline (guaranteed >= t3_reserve slots)
    rem = max(0, limit - len(selected))
    if rem > 0 and pool_t3:
        left = [p for p in pool_t3 if p["trace_id"] not in selected_ids]
        for p in _round_robin_by_slot(left, rem, user_key_cap=1, used_counts=used_user_key):
            add_item(p, "T3_PAGE_BASELINE", "去重分时段基线(每用户每入口1条)")
        rem = max(0, limit - len(selected))
        if rem > 0:
            left = [p for p in pool_t3 if p["trace_id"] not in selected_ids]
            for p in _round_robin_by_slot(left, rem, user_key_cap=2, used_counts=used_user_key):
                add_item(p, "T3_PAGE_BASELINE", "去重分时段基线(放宽至2条)")
        rem = max(0, limit - len(selected))
        if rem > 0:
            left_t3 = [p for p in pool_t3 if p["trace_id"] not in selected_ids]
            for p in left_t3[:rem]:
                add_item(p, "T3_PAGE_BASELINE", "常规基线保底补齐")
    rem = max(0, limit - len(selected))
    if rem > 0:
        leftovers = [p for p in (pool_t2 + pool_t3 + pool_t1 + pool_t0) if p["trace_id"] not in selected_ids]
        for p in leftovers[:rem]:
            b = (
                "T0_EXPLICIT_ISSUE" if p in pool_t0 else
                "T2_COMPLEX_OR_SPECIAL" if p in pool_t2 else
                "T1_USER_CHAT" if p in pool_t1 else "T3_PAGE_BASELINE"
            )
            add_item(p, b, "低量窗口全量补齐")

    counts = Counter(r["_sampling_bucket"] for r in selected)
    sampling_stats = {
        "T0_EXPLICIT_ISSUE": {"pool": len(pool_t0), "sampled": counts["T0_EXPLICIT_ISSUE"]},
        "T1_USER_CHAT": {"pool": len(pool_t1), "sampled": counts["T1_USER_CHAT"]},
        "T2_COMPLEX_OR_SPECIAL": {"pool": len(pool_t2), "sampled": counts["T2_COMPLEX_OR_SPECIAL"]},
        "T3_PAGE_BASELINE": {"pool": len(pool_t3), "sampled": counts["T3_PAGE_BASELINE"]},
        "T4_SYNTHETIC_CHECK": {"pool": len(syn_profiles), "sampled": syn_picked},
    }
    selected.sort(key=lambda r: r.get("startTime") or "", reverse=True)
    return selected, sampling_stats, window_overview


def compute_weighted_global_estimate(sampling_buckets: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Reconstruct unbiased global real-user issue rate by weighting each sampled bucket's
    issue rate by its true population share (excludes T4 synthetic probe traffic).
    """
    real_ids = {"T0_EXPLICIT_ISSUE", "T1_USER_CHAT", "T2_COMPLEX_OR_SPECIAL", "T3_PAGE_BASELINE"}
    real_buckets = [b for b in sampling_buckets if b.get("bucket") in real_ids]
    real_user_pool = sum(int(b.get("pool") or 0) for b in real_buckets)
    total_sampled_real = sum(int(b.get("sampled") or 0) for b in real_buckets)
    covered_pool = sum(int(b.get("pool") or 0) for b in real_buckets if int(b.get("sampled") or 0) > 0 and int(b.get("pool") or 0) > 0)
    unsampled = [b["bucket"] for b in real_buckets if int(b.get("pool") or 0) > 0 and int(b.get("sampled") or 0) == 0]

    weighted_issues_est = 0.0
    for b in real_buckets:
        pool = int(b.get("pool") or 0)
        sampled = int(b.get("sampled") or 0)
        issues = int(b.get("issues") or 0)
        if pool > 0 and sampled > 0:
            weighted_issues_est += pool * (issues / sampled)

    weighted_rate_pct = round(weighted_issues_est / covered_pool * 100.0, 1) if covered_pool > 0 else 0.0
    coverage_pct = round(covered_pool / real_user_pool * 100.0, 1) if real_user_pool > 0 else 100.0
    return {
        "real_user_pool": real_user_pool,
        "covered_pool": covered_pool,
        "total_sampled_real": total_sampled_real,
        "coverage_pct": coverage_pct,
        "unsampled_buckets": unsampled,
        "weighted_issues_estimate": round(weighted_issues_est, 1),
        "weighted_issue_rate_pct": weighted_rate_pct,
    }


def calibrate_issue_rate(
    raw_rate_pct: float,
    calibration_data: dict[str, Any],
    current_judge_model: str = "",
    current_verifier_model: str = "",
    current_taxonomy_version: str = "",
    current_mode: str = "",
    max_age_days: int = DEFAULT_CALIBRATION_MAX_AGE_DAYS,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """
    Rogan-Gladen bias correction:
      pi = (p_hat - (1 - TNR)) / (TPR + TNR - 1)
    Also checks mode / model / verifier / taxonomy / age drift so stale calibrations warn loudly.
    """
    tpr = float(calibration_data.get("tpr", 0.0))
    tnr = float(calibration_data.get("tnr", 0.0))
    pos_count = int(calibration_data.get("pos_count", 0))
    neg_count = int(calibration_data.get("neg_count", 0))
    youden_j = tpr + tnr - 1.0

    cal_mode = str(calibration_data.get("mode") or "").strip()
    cal_judge = str(calibration_data.get("judge_model") or "").strip()
    cal_verifier = str(calibration_data.get("verifier_model") or "").strip()
    cal_tax = str(calibration_data.get("taxonomy_version") or "").strip()
    cal_at_str = str(calibration_data.get("calibrated_at") or "").strip()

    eff_mode = current_mode.strip() or (
        "layer1_only" if current_judge_model == "SKIP"
        else ("two_stage_cascade" if current_verifier_model else ("single_judge" if current_judge_model else ""))
    )

    drift_warnings: list[str] = []
    if cal_mode and eff_mode and cal_mode != eff_mode:
        drift_warnings.append(f"运行模式不一致（校准时: {cal_mode} → 当前: {eff_mode}）")
    if cal_judge and current_judge_model and cal_judge != current_judge_model:
        drift_warnings.append(f"裁判模型已变更（校准时: {cal_judge} → 当前: {current_judge_model}）")
    if (cal_verifier or current_verifier_model) and cal_verifier != current_verifier_model:
        drift_warnings.append(f"二级复核模型配置已变更（校准时: {cal_verifier or '无'} → 当前: {current_verifier_model or '无'}）")
    if cal_tax and current_taxonomy_version and cal_tax != current_taxonomy_version:
        drift_warnings.append(f"错误分类表版本已变更（校准时: {cal_tax} → 当前: {current_taxonomy_version}）")

    age_days: int | None = None
    if cal_at_str:
        try:
            cal_dt = datetime.fromisoformat(cal_at_str.replace("Z", "+00:00"))
            if cal_dt.tzinfo is None:
                cal_dt = cal_dt.replace(tzinfo=timezone.utc)
            ref_now = now_utc or datetime.now(timezone.utc)
            age_days = max(0, int((ref_now - cal_dt).total_seconds() // 86400))
            if age_days > max_age_days:
                drift_warnings.append(f"校准参数已超过 {age_days} 天未复校（阈值 {max_age_days} 天），存在线上分布漂移风险")
        except ValueError:
            drift_warnings.append(f"校准时间格式异常（{cal_at_str}），建议重新校准")

    sample_size_note = ""
    if pos_count < 20 or neg_count < 20:
        sample_size_note = f"黄金考卷样本量偏小（正例 {pos_count} / 负例 {neg_count}），建议扩充至各 ≥ 30 题以提高校准稳健度"

    if youden_j <= 0.05:
        return {
            "status": "uncalibratable",
            "reason": f"裁判区分度过低（TPR={tpr:.2f}, TNR={tnr:.2f}, J={youden_j:.2f} <= 0.05），无法进行统计校准",
            "raw_rate_pct": round(raw_rate_pct, 1),
            "calibrated_rate_pct": None,
            "tpr": tpr,
            "tnr": tnr,
            "youden_j": round(youden_j, 3),
            "is_stale": bool(drift_warnings),
            "drift_warnings": drift_warnings,
            "sample_size_note": sample_size_note,
            "calibrated_at": cal_at_str,
        }

    p_hat = raw_rate_pct / 100.0
    pi_raw = (p_hat - (1.0 - tnr)) / youden_j
    clamped_low = pi_raw < 0.0
    clamped_high = pi_raw > 1.0
    pi = max(0.0, min(1.0, pi_raw))

    return {
        "status": "ok",
        "raw_rate_pct": round(raw_rate_pct, 1),
        "calibrated_rate_pct": round(pi * 100.0, 1),
        "unclamped_rate_pct": round(pi_raw * 100.0, 1),
        "clamped_low": clamped_low,
        "clamped_high": clamped_high,
        "tpr": tpr,
        "tnr": tnr,
        "youden_j": round(youden_j, 3),
        "pos_count": pos_count,
        "neg_count": neg_count,
        "is_stale": bool(drift_warnings),
        "drift_warnings": drift_warnings,
        "sample_size_note": sample_size_note,
        "calibrated_at": cal_at_str,
        "age_days": age_days,
    }


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-/+=]{12,}"
    r"|\b(?:sk|pk)-[A-Za-z0-9_\-]{12,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b)"
)
_LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{11,19}(?!\d)")


def redact_sensitive_text(text: str, literal_replacements: list[tuple[str, str]] | None = None) -> str:
    """Scrub emails, API keys/Bearer tokens, phone/card digit sequences, and exact user/session/trace IDs."""
    if not text:
        return text
    cleaned = text
    if literal_replacements:
        for raw_val, replacement in literal_replacements:
            if raw_val and len(raw_val) >= 4:
                cleaned = cleaned.replace(raw_val, replacement)
    cleaned = _SECRET_RE.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _LONG_DIGITS_RE.sub("[REDACTED_NUM]", cleaned)
    return cleaned


def _redact_obj(val: Any, literal_replacements: list[tuple[str, str]] | None = None) -> Any:
    if isinstance(val, str):
        return redact_sensitive_text(val, literal_replacements=literal_replacements)
    if isinstance(val, list):
        return [_redact_obj(v, literal_replacements=literal_replacements) for v in val]
    if isinstance(val, dict):
        return {k: _redact_obj(v, literal_replacements=literal_replacements) for k, v in val.items()}
    return val


def build_golden_draft_pack(
    results: list[dict[str, Any]],
    digests_by_id: dict[str, dict[str, Any]],
    max_cases: int = 30,
    target_negative_ratio: float = 0.4,
) -> dict[str, Any]:
    """
    Nominate high-value redacted candidate traces for human-in-the-loop golden set expansion:
      1. Cascade disagreement cases (highest signal: cheap & flagship judges disagreed)
      2. Diverse confirmed positive issues (P0 -> P1 -> P2, balanced across categories)
      3. Healthy baseline negatives (ensures TNR calibration stays balanced)
    Every case is locked with review_status='PENDING_HUMAN_REVIEW' until a human verifies it.
    """
    sev_rank = {"P0": 0, "P1": 1, "P2": 2, "NONE": 3}
    disagreements = [
        r for r in results
        if isinstance(r.get("cascade_audit"), dict) and r["cascade_audit"].get("disagreement")
    ]
    disagreements.sort(key=lambda r: (sev_rank.get(r.get("severity", "NONE"), 3), r.get("trace_id", "")))

    disagree_ids = {r["trace_id"] for r in disagreements}
    positives = [r for r in results if r.get("has_issue") and r["trace_id"] not in disagree_ids]
    positives.sort(key=lambda r: (sev_rank.get(r.get("severity", "NONE"), 3), -(r.get("latency_s") or 0)))

    # Round-robin positives across categories so one repeated error doesn't crowd out other failure modes
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in positives:
        by_cat.setdefault(r.get("primary_category") or "UNKNOWN", []).append(r)
    pos_balanced: list[dict[str, Any]] = []
    while by_cat:
        for cat in list(by_cat.keys()):
            pos_balanced.append(by_cat[cat].pop(0))
            if not by_cat[cat]:
                del by_cat[cat]

    negatives = [r for r in results if not r.get("has_issue") and r["trace_id"] not in disagree_ids]
    bucket_pref = {"T3_PAGE_BASELINE": 0, "T1_USER_CHAT": 1, "T2_COMPLEX_OR_SPECIAL": 2, "T0_EXPLICIT_ISSUE": 3}
    negatives.sort(key=lambda r: (bucket_pref.get(r.get("sampling_bucket") or "", 9), r.get("trace_id", "")))

    neg_target = max(1, int(max_cases * target_negative_ratio)) if negatives else 0
    chosen: list[tuple[dict[str, Any], str]] = []
    chosen_ids: set[str] = set()

    def take(r: dict[str, Any], reason: str) -> None:
        tid = r["trace_id"]
        if tid in chosen_ids or tid not in digests_by_id or len(chosen) >= max_cases:
            return
        chosen_ids.add(tid)
        chosen.append((r, reason))

    # 1. Disagreements first (up to max_cases - min(len(negatives), neg_target))
    pos_budget = max(1, max_cases - min(len(negatives), neg_target)) if max_cases > 1 else max_cases
    for r in disagreements:
        if len(chosen) >= pos_budget:
            break
        take(r, "cascade_disagreement")

    # 2. Confirmed issues
    for r in pos_balanced:
        if len(chosen) >= pos_budget:
            break
        take(r, "confirmed_issue")

    # 3. Healthy negatives for balanced TNR coverage
    for r in negatives:
        if len(chosen) >= max_cases:
            break
        take(r, "healthy_baseline")

    # 4. Backfill remaining slots if negatives were scarce
    for r in disagreements + pos_balanced:
        if len(chosen) >= max_cases:
            break
        take(r, "cascade_disagreement" if r["trace_id"] in disagree_ids else "confirmed_issue")

    cases: list[dict[str, Any]] = []
    for idx, (r, reason) in enumerate(chosen, 1):
        raw_digest = digests_by_id[r["trace_id"]]
        draft_trace_id = f"draft-trace-{idx:03d}"
        draft_root_id = f"draft-root-{idx:03d}"
        draft_user_id = f"draft_user_{idx:03d}"
        draft_sess_id = f"draft_sess_{idx:03d}"

        orig_trace_id = str(raw_digest.get("trace_id") or "")
        orig_root_id = str(raw_digest.get("root_id") or "")
        orig_user_id = str(raw_digest.get("user_id") or "")
        orig_sess_id = str(raw_digest.get("session_id") or "")

        # Pseudonymize every span ID while preserving root_id == span["id"] invariant for Layer 1 rules
        raw_spans = raw_digest.get("spans") or []
        span_id_map: dict[str, str] = {}
        if orig_root_id:
            span_id_map[orig_root_id] = draft_root_id
        span_seq = 1
        for sp in raw_spans:
            sp_id = str(sp.get("id") or "")
            if sp_id and sp_id not in span_id_map:
                span_id_map[sp_id] = f"draft-span-{idx:03d}-{span_seq:02d}"
                span_seq += 1

        literal_reps: list[tuple[str, str]] = [
            (orig_trace_id, draft_trace_id),
            (orig_root_id, draft_root_id),
            (orig_user_id, draft_user_id),
            (orig_sess_id, draft_sess_id),
        ]
        for orig_sp_id, new_sp_id in span_id_map.items():
            if orig_sp_id != orig_root_id:
                literal_reps.append((orig_sp_id, new_sp_id))
        # Replace longest identifiers first to prevent partial prefix substitution
        literal_reps = sorted([(k, v) for k, v in literal_reps if k], key=lambda kv: len(kv[0]), reverse=True)

        clean_spans: list[dict[str, Any]] = []
        for sp in raw_spans:
            sp_copy = dict(sp)
            sp_id = str(sp_copy.get("id") or "")
            if sp_id in span_id_map:
                sp_copy["id"] = span_id_map[sp_id]
            sp_pid = str(sp_copy.get("parent_id") or "")
            if sp_pid in span_id_map:
                sp_copy["parent_id"] = span_id_map[sp_pid]
            clean_spans.append(_redact_obj(sp_copy, literal_replacements=literal_reps))

        clean_digest = _redact_obj(
            {
                "trace_id": draft_trace_id,
                "root_id": draft_root_id,
                "root_name": raw_digest.get("root_name", ""),
                "user_id": draft_user_id,
                "session_id": draft_sess_id,
                "start_time": raw_digest.get("start_time", ""),
                "latency_s": raw_digest.get("latency_s", 0.0),
                "outcome": raw_digest.get("outcome", "ok"),
                "status_message": raw_digest.get("status_message", ""),
                "question": raw_digest.get("question", ""),
                "final_output": raw_digest.get("final_output", ""),
                "spans": clean_spans,
            },
            literal_replacements=literal_reps,
        )
        if raw_digest.get("llm_context"):
            clean_digest["llm_context"] = _redact_obj(raw_digest["llm_context"], literal_replacements=literal_reps)
        if raw_digest.get("page_context"):
            clean_digest["page_context"] = _redact_obj(raw_digest["page_context"], literal_replacements=literal_reps)

        reason_cn = {
            "cascade_disagreement": "初筛与复核裁判存在分歧（最高标注价值），请人工终裁",
            "confirmed_issue": f"模型/规则检出 {r.get('severity')} 异常 ({r.get('primary_category')})，请人工确认真伪",
            "healthy_baseline": "健康基线负例候选（用于校验防误报率 TNR），请人工确认确实无缺陷",
        }[reason]
        polarity = (
            "needs_review" if reason == "cascade_disagreement"
            else ("positive_candidate" if reason == "confirmed_issue" else "negative_candidate")
        )
        cases.append({
            "case_id": f"DRAFT_{idx:02d}_{reason}",
            "review_status": "PENDING_HUMAN_REVIEW",
            "draft_reason": reason,
            "polarity": polarity,
            "note": reason_cn,
            "check_layer": "both",
            "machine_suggestion": {
                "has_issue": bool(r.get("has_issue")),
                "severity": r.get("severity", "NONE"),
                "primary_category": r.get("primary_category", "OK"),
                "causal_chain": redact_sensitive_text(r.get("causal_chain", ""), literal_replacements=literal_reps),
                "cascade_audit": r.get("cascade_audit"),
            },
            "expected": {
                "has_issue": None,
                "primary_category": "",
                "must_include_categories": [],
                "forbidden_categories": [],
            },
            "digest": clean_digest,
        })

    return {
        "version": f"draft-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "description": (
            "由 agent-trace-rca 自动脱敏提名的黄金考卷草稿。"
            "人工核对每条 digest 后，填写 expected 并把 review_status 改为 APPROVED，方可合并进只读黄金考卷。"
        ),
        "stats": {
            "total_candidates": len(cases),
            "cascade_disagreements": sum(1 for c in cases if c["draft_reason"] == "cascade_disagreement"),
            "confirmed_issues": sum(1 for c in cases if c["draft_reason"] == "confirmed_issue"),
            "healthy_baselines": sum(1 for c in cases if c["draft_reason"] == "healthy_baseline"),
        },
        "cases": cases,
    }


def build_trace_digest(root: dict[str, Any], obs_list: list[dict[str, Any]], profile: dict[str, Any] | None = None) -> dict[str, Any]:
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
        if o.get("parentObservationId"):
            item["parent_id"] = o.get("parentObservationId")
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
    outcome = _extract_outcome(root)
    session_id = root.get("sessionId") or inp_obj.get("session_id") or md.get("session_id") or ""
    user_id = root.get("userId") or inp_obj.get("user_id") or ""
    mode = "page_analysis" if inp_obj.get("page_context") and not inp_obj.get("question") else "user_chat"
    question = inp_obj.get("question") or inp_obj.get("query") or inp_obj.get("message") or (inp_raw if isinstance(inp_raw, str) and not inp_obj else "")

    llm_ctx, history_display = extract_llm_context(sorted_obs)
    context_preview = extract_context_preview(llm_ctx, profile)

    return {
        "trace_id": root.get("traceId"),
        "root_id": root.get("id"),
        "root_name": root.get("name") or "",
        "user_id": str(user_id),
        "session_id": str(session_id),
        "traffic_type": classify_traffic_type(str(user_id), str(session_id), profile),
        "sampling_bucket": str(root.get("_sampling_bucket") or ""),
        "sampling_reason": str(root.get("_sampling_reason") or ""),
        "start_time": root.get("startTime"),
        "latency_s": round(root.get("latency") or 0.0, 2),
        "level": root.get("level"),
        "outcome": outcome,
        "status_message": truncate_text(root.get("statusMessage"), 200),
        "mode": mode,
        "local_time": inp_obj.get("local_time"),
        "response_language": inp_obj.get("response_language"),
        "page_context": inp_obj.get("page_context"),
        "context_preview": context_preview,
        "root_input": truncate_text(inp_raw, 4000),
        "question": truncate_text(question, 1000),
        "llm_context": llm_ctx,
        "history_turns_display": history_display,
        "tools_display": tools_display,
        "final_output": truncate_text(out_str, 20000),
        "spans": spans_compact,
    }


def _cat_id(default_id: str, profile: dict[str, Any] | None = None) -> str:
    aliases = (profile or {}).get("category_aliases") or {}
    return str(aliases.get(default_id, default_id))


def run_layer1_rules(
    digest: dict[str, Any],
    latency_threshold: float = 8.5,
    profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Layer 1: Deterministic code rules (0 Token, 100% stable) + profile declarative regex rules."""
    findings: list[dict[str, Any]] = []
    status_msg = digest.get("status_message") or ""
    outcome = (digest.get("outcome") or "").lower()
    final_out = (digest.get("final_output") or "").strip()
    root_name = digest.get("root_name") or "root"

    cat_cancel = _cat_id("CLIENT_CANCEL_OR_TIMEOUT", profile)
    cat_tool_err = _cat_id("TOOL_OR_BACKEND_ERROR", profile)
    cat_output = _cat_id("OUTPUT_OR_GUARDRAIL_DEFECT", profile)
    cat_redundant = _cat_id("REDUNDANT_TOOL_OR_SKILL", profile)
    cat_latency = _cat_id("HIGH_LATENCY_BOTTLENECK", profile)

    is_timeout = "DEADLINE" in status_msg.upper() or "TIMEOUT" in status_msg.upper()
    is_cancel = outcome == "canceled" or "CANCEL" in status_msg.upper()
    if is_timeout:
        findings.append({
            "category": cat_cancel,
            "severity": "P1",
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": root_name,
            "causal_chain": f"请求耗时 {digest['latency_s']}s 后超时中断（status={status_msg[:100]}）。",
            "remediation_target": "client_ux",
            "actionable_fix": "排查慢模型或慢下游取数节点，缩短首字延迟（TTFT）。",
        })
    elif is_cancel and digest["latency_s"] >= 2.0:
        sev = "P1" if digest["latency_s"] >= 3.0 else "P2"
        findings.append({
            "category": cat_cancel,
            "severity": sev,
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": root_name,
            "causal_chain": f"用户等待 {digest['latency_s']}s 后主动取消请求（outcome={outcome}），可能因首字偏慢导致流失。",
            "remediation_target": "client_ux",
            "actionable_fix": "排查首字延迟（TTFT）与前置取数耗时，减少等待超 3s 导致的取消。",
        })

    for sp in digest.get("spans", []):
        if sp["id"] == digest["root_id"]:
            continue
        is_tool_or_rpc = sp["type"] == "TOOL" or "/" in sp["name"]
        if is_tool_or_rpc and sp.get("level") == "ERROR":
            sm = sp.get("status_message") or ""
            if "context canceled" in sm.lower() and is_cancel:
                continue
            findings.append({
                "category": cat_tool_err,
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
            "category": cat_output,
            "severity": "P0",
            "first_failure_span_id": digest["root_id"],
            "first_failure_span_name": root_name,
            "causal_chain": "请求返回正常状态，但最终回复为空。",
            "remediation_target": "backend_code",
            "actionable_fix": "检查流式聚合与空输出兜底逻辑。",
        })
    elif outcome == "ok" and len(final_out) > 40:
        mid = len(final_out) // 2
        head_chunk = final_out[: min(40, mid)].strip()
        if head_chunk and final_out.count(head_chunk) >= 2:
            findings.append({
                "category": cat_output,
                "severity": "P0",
                "first_failure_span_id": digest["root_id"],
                "first_failure_span_name": root_name,
                "causal_chain": "最终回复出现明显重复拼接的段落（疑似门控或模板重复发射）。",
                "remediation_target": "backend_code",
                "actionable_fix": "排查护栏/门控与流式输出回调是否重复写入同一文案。",
            })

    seen_tools: set[tuple[str, str]] = set()
    for sp in digest.get("spans", []):
        if sp["type"] == "TOOL":
            sig = (sp["name"], sp.get("input", ""))
            if sig in seen_tools:
                findings.append({
                    "category": cat_redundant,
                    "severity": "P2",
                    "first_failure_span_id": sp["id"],
                    "first_failure_span_name": sp["name"],
                    "causal_chain": f"同一轮对话中用完全相同的入参重复调用了工具 {sp['name']}。",
                    "remediation_target": "system_prompt",
                    "actionable_fix": "在工具去重层或 Prompt 中约束避免相同参数重复调用。",
                })
                break
            seen_tools.add(sig)

    if outcome == "ok" and final_out:
        for rf in eval_declarative_regex_rules(final_out, profile):
            rf["first_failure_span_id"] = digest["root_id"]
            findings.append(rf)

    if outcome == "ok" and digest["latency_s"] >= latency_threshold:
        slowest = _pick_critical_path_bottleneck(digest)
        findings.append({
            "category": cat_latency,
            "severity": "P2",
            "first_failure_span_id": slowest.get("id") or digest["root_id"],
            "first_failure_span_name": slowest.get("name") or "root",
            "causal_chain": f"端到端耗时 {digest['latency_s']}s（超过 {latency_threshold}s 阈值），关键路径瓶颈节点为 {slowest.get('name')}（{slowest.get('latency_s')}s）。",
            "remediation_target": "backend_code",
            "actionable_fix": f"优化 {slowest.get('name')} 的耗时或减少串行调用轮次。",
        })

    return findings


def _pick_critical_path_bottleneck(digest: dict[str, Any]) -> dict[str, Any]:
    """
    Locate the true latency bottleneck via critical-path drill-down + self-time comparison:
      1. Tree mode (when parent_id links exist among non-root spans): start from the slowest top-level
         non-root span and drill down along the slowest direct child ONLY while that child accounts for
         more time than the parent's own self-time. Self-time handles both sequential children
         (latency - sum(children)) and parallel children (latency - max(children) when sum > latency).
         Thus a slow TOOL (10s) with a tiny child EVENT (0s) or http subcall (0.1s) keeps self_time ~9.9s
         and correctly stops at the TOOL instead of misattributing to a sibling GENERATION (2s).
      2. Flat fallback (when no parent_id hierarchy is present): skip explicit orchestration wrappers
         (AGENT/CHAIN/WORKFLOW/GRAPH) while preserving SPAN so legacy Langfuse SPAN tools compete fairly.
    """
    root_id = str(digest.get("root_id") or "")
    non_root = [s for s in (digest.get("spans") or []) if str(s.get("id") or "") != root_id]
    if not non_root:
        return {"id": root_id, "name": digest.get("root_name") or "root", "latency_s": digest.get("latency_s", 0)}

    by_id: dict[str, dict[str, Any]] = {}
    children_map: dict[str, list[dict[str, Any]]] = {}
    for s in non_root:
        sid = str(s.get("id") or "")
        if sid:
            by_id[sid] = s
        pid = str(s.get("parent_id") or "")
        if pid:
            children_map.setdefault(pid, []).append(s)

    non_root_parents = {pid for pid in children_map if pid in by_id}
    if non_root_parents:
        top_level = [s for s in non_root if str(s.get("parent_id") or "") not in by_id] or non_root
        cur = max(top_level, key=lambda x: float(x.get("latency_s") or 0.0))
        visited: set[str] = set()
        while True:
            cid = str(cur.get("id") or "")
            if cid in visited:
                break
            visited.add(cid)
            kids = children_map.get(cid) or []
            if not kids:
                break
            cur_lat = float(cur.get("latency_s") or 0.0)
            slowest_kid = max(kids, key=lambda x: float(x.get("latency_s") or 0.0))
            kid_max = float(slowest_kid.get("latency_s") or 0.0)
            kid_sum = sum(float(k.get("latency_s") or 0.0) for k in kids)
            # Sequential children: subtract sum; parallel children (sum > parent): subtract max child
            occupied = kid_sum if kid_sum <= cur_lat else kid_max
            self_time = max(0.0, cur_lat - occupied)
            if kid_max > self_time:
                cur = slowest_kid
            else:
                break
        return cur

    non_wrappers = [
        s for s in non_root
        if str(s.get("type") or "").upper() not in WRAPPER_SPAN_TYPES
    ]
    candidates = non_wrappers or non_root
    return max(candidates, key=lambda x: float(x.get("latency_s") or 0.0))


def _as_clean_str(val: Any, default: str = "") -> str:
    if isinstance(val, str):
        return val.strip()
    if val is None:
        return default
    if isinstance(val, list):
        parts = [str(v).strip() for v in val if v is not None and str(v).strip()]
        return "; ".join(parts) if parts else default
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False).strip()
    return str(val).strip()


def _normalize_severity(val: Any, default: str = "P1") -> str:
    candidate = _as_clean_str(val).upper()
    return candidate if candidate in VALID_SEVERITIES else default


def _allowed_remediation_targets(taxonomy: dict[str, Any] | None = None) -> set[str]:
    targets = set(DEFAULT_REMEDIATION_TARGETS)
    if isinstance(taxonomy, dict):
        for cat in taxonomy.get("categories") or []:
            if isinstance(cat, dict) and isinstance(cat.get("remediation_target"), str):
                t = cat["remediation_target"].strip().lower()
                if t:
                    targets.add(t)
    return targets


def _normalize_remediation_target(
    val: Any,
    default: str = "system_prompt",
    allow_none: bool = True,
    allowed_targets: set[str] | frozenset[str] | None = None,
    preserve_custom: bool = False,
) -> str:
    candidate = ""
    if isinstance(val, str):
        candidate = val.strip().lower()
    elif isinstance(val, list):
        for item in val:
            if isinstance(item, str) and item.strip():
                candidate = item.strip().lower()
                break
    if not candidate:
        return default
    allowed = set(allowed_targets) if allowed_targets is not None else set(DEFAULT_REMEDIATION_TARGETS)
    if not allow_none:
        allowed.discard("none")
    if candidate in allowed:
        return candidate
    if preserve_custom and (allow_none or candidate != "none"):
        return candidate
    return default


def merge_attribution(
    digest: dict[str, Any],
    code_findings: list[dict[str, Any]],
    judge_result: dict[str, Any] | None,
    cascade_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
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

    judge_dropped_reason = ""
    judge_reasoning = ""
    if judge_result and isinstance(judge_result.get("reasoning"), str) and judge_result.get("reasoning").strip():
        judge_reasoning = truncate_text(judge_result["reasoning"].strip(), 1200)

    if judge_result and judge_result.get("has_issue"):
        cat = _as_clean_str(judge_result.get("primary_category")) or "UNKNOWN_NEW_FAILURE"
        j_chain = _as_clean_str(judge_result.get("causal_chain"))
        j_target = _normalize_remediation_target(
            judge_result.get("remediation_target"),
            default="system_prompt",
            allow_none=True,
            preserve_custom=True,
        )
        j_fix = _as_clean_str(judge_result.get("actionable_fix"))
        # Structured self-contradiction guard: judge marked has_issue=true yet gave remediation_target="none" and empty actionable_fix.
        is_self_contradictory = (j_target == "none" and not j_fix)
        has_l1_latency = any(f["category"] == "HIGH_LATENCY_BOTTLENECK" for f in code_findings)
        is_dup_latency = (
            cat == "UNKNOWN_NEW_FAILURE"
            and has_l1_latency
            and any(k in j_chain for k in ("耗时", "延迟", "阈值", "latency", "timeout"))
        )
        is_dup_custom = any(
            f["category"] == cat and any(kw in j_chain for kw in (f.get("dedup_judge_keywords") or []))
            for f in code_findings
        )
        if cat == "OK":
            judge_dropped_reason = "category_ok"
        elif is_self_contradictory:
            judge_dropped_reason = "self_contradictory"
        elif is_dup_latency:
            judge_dropped_reason = "duplicate_layer1_latency"
        elif is_dup_custom:
            judge_dropped_reason = "duplicate_layer1_rule"
        else:
            all_issues.append({
                "source": "AI 裁判",
                "category": cat,
                "severity": _normalize_severity(judge_result.get("severity"), default="P1"),
                "first_failure_span_id": _as_clean_str(judge_result.get("first_failure_span_id")) or digest["root_id"],
                "first_failure_span_name": _as_clean_str(judge_result.get("first_failure_span_name")) or "unknown",
                "causal_chain": j_chain,
                "remediation_target": j_target,
                "actionable_fix": j_fix,
                "confidence": judge_result.get("confidence"),
            })

    base = {
        "trace_id": digest["trace_id"],
        "root_id": digest["root_id"],
        "root_name": digest.get("root_name", ""),
        "user_id": digest["user_id"],
        "session_id": digest["session_id"],
        "traffic_type": digest.get("traffic_type", "real_user"),
        "sampling_bucket": digest.get("sampling_bucket", ""),
        "sampling_reason": digest.get("sampling_reason", ""),
        "start_time": digest["start_time"],
        "mode": digest.get("mode", "user_chat"),
        "latency_s": digest["latency_s"],
        "outcome": digest["outcome"],
        "question": digest["question"],
        "page_context": digest.get("page_context"),
        "context_preview": digest.get("context_preview") or {},
        "root_input": digest.get("root_input", ""),
        "history_turns": digest.get("history_turns_display", []),
        "tools": digest.get("tools_display", []),
        "final_output": digest["final_output"],
    }
    if judge_reasoning:
        base["judge_reasoning"] = judge_reasoning
    if judge_dropped_reason:
        base["judge_dropped_reason"] = judge_dropped_reason
    if cascade_audit:
        base["cascade_audit"] = cascade_audit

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


def _issue_role(category: str) -> str:
    return "symptom" if category in SYMPTOM_CATEGORIES else "root_cause"


def _iter_trace_issue_entries(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a trace result into all independent issue entries (multi-label, fallback to primary)."""
    raw_issues = r.get("issues")
    if isinstance(raw_issues, list) and raw_issues:
        return [iss for iss in raw_issues if isinstance(iss, dict) and iss.get("category")]
    if r.get("has_issue") and r.get("primary_category"):
        return [{
            "source": "归因",
            "category": r["primary_category"],
            "severity": r.get("severity") or "P2",
            "first_failure_span_id": r.get("first_failure_span_id") or r.get("root_id") or "",
            "first_failure_span_name": r.get("first_failure_span_name") or "root",
            "causal_chain": r.get("causal_chain") or "",
            "remediation_target": r.get("remediation_target") or "system_prompt",
            "actionable_fix": r.get("actionable_fix") or "",
        }]
    return []


def _match_deterministic_cluster_key(
    iss: dict[str, Any],
    tools: list[str],
    cat_map: dict[str, str],
    custom_rules: list[dict[str, Any]],
) -> tuple[str, str, str, str]:
    """Return (key, title, desc, clustering_method) where method is 'profile_rule' | 'symptom_rule' | 'taxonomy_fallback'."""
    cat = str(iss.get("category") or "UNKNOWN_NEW_FAILURE")
    chain = str(iss.get("causal_chain") or "")
    for cr in custom_rules:
        if cr.get("category") and cr["category"] != cat:
            continue
        kws = cr.get("chain_keywords") or []
        if kws and not any(k in chain for k in kws):
            continue
        if cr.get("min_tool_name") and tools.count(cr["min_tool_name"]) < int(cr.get("min_tool_count", 1)):
            continue
        return (cr["key"], cr["title"], cr.get("desc") or chain[:120], "profile_rule")

    if cat == "CLIENT_CANCEL_OR_TIMEOUT":
        return ("CLIENT_CANCEL_TIMEOUT", "客户端取消或超时中断", "请求耗时偏长触发客户端取消或超时中断。", "symptom_rule")
    if cat == "HIGH_LATENCY_BOTTLENECK":
        span = str(iss.get("first_failure_span_name") or "root")
        return (f"HIGH_LATENCY:{span}", f"高延迟瓶颈（{span}）", chain[:120], "symptom_rule")
    span = str(iss.get("first_failure_span_name") or "other")
    return (f"{cat}:{span}", f"{cat_map.get(cat, cat)}（{span}）", chain[:120], "taxonomy_fallback")


def _build_cluster_records(grouped_entries: list[tuple[str, str, str, str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    role_rank = {"root_cause": 0, "symptom": 1}
    out: list[dict[str, Any]] = []
    for key, title, desc, method, entries in grouped_entries:
        if not entries:
            continue
        # Deduplicate same trace_id inside the same cluster so multi-hit on one trace does not inflate counts
        dedup_entries: list[dict[str, Any]] = []
        seen_tids: set[str] = set()
        for e in entries:
            tid = e["trace_id"]
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            dedup_entries.append(e)

        severities = [e["severity"] for e in dedup_entries]
        best_sev = min(severities, key=lambda s: sev_rank.get(s, 9))
        cats = Counter(e["category"] for e in dedup_entries)
        top_cat = cats.most_common(1)[0][0]
        targets = Counter(e["remediation_target"] for e in dedup_entries if e.get("remediation_target"))
        top_target = targets.most_common(1)[0][0] if targets else "system_prompt"
        roles = {_issue_role(e["category"]) for e in dedup_entries}
        cluster_role = "root_cause" if "root_cause" in roles else "symptom"

        real_cnt = sum(1 for e in dedup_entries if e["traffic_type"] != "synthetic_check")
        syn_cnt = len(dedup_entries) - real_cnt
        real_users = {e["user_id"] or f"anon:{e['trace_id']}" for e in dedup_entries if e["traffic_type"] != "synthetic_check"}
        all_users = {e["user_id"] or f"anon:{e['trace_id']}" for e in dedup_entries}

        out.append({
            "key": key,
            "title": title,
            "category": top_cat,
            "categories": sorted(cats.keys()),
            "issue_role": cluster_role,
            "clustering_method": method,
            "severity": best_sev,
            "remediation_target": top_target,
            "desc": desc,
            "count": len(dedup_entries),
            "unique_user_count": len(real_users) if real_cnt > 0 else len(all_users),
            "real_unique_user_count": len(real_users),
            "real_user_count": real_cnt,
            "synthetic_count": syn_cnt,
            "traces": [
                {
                    "trace_id": e["trace_id"],
                    "root_id": e["root_id"],
                    "user_id": e["user_id"],
                    "traffic_type": e["traffic_type"],
                }
                for e in dedup_entries
            ],
        })

    out.sort(
        key=lambda x: (
            sev_rank.get(x["severity"], 9),
            role_rank.get(x["issue_role"], 9),
            -x["real_unique_user_count"],
            -x["real_user_count"],
            -x["count"],
            x["key"],
        )
    )
    return out


def _invoke_axial_reducer(
    reducer: Any,
    items: list[dict[str, Any]],
    cat_map: dict[str, str],
    allowed_targets: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Inspect signature before invoking so runtime TypeError inside the reducer never causes a duplicate paid LLM call."""
    fn = reducer.cluster_issue_items
    supports_allowed_targets = False
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        supports_allowed_targets = (
            "allowed_targets" in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
    except (TypeError, ValueError):
        supports_allowed_targets = False
    if supports_allowed_targets:
        return fn(items, cat_map, allowed_targets=allowed_targets)
    return fn(items, cat_map)


def build_cluster_analysis(
    issues: list[dict[str, Any]],
    cat_map: dict[str, str],
    profile: dict[str, Any] | None = None,
    axial_reducer: Any | None = None,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    allowed_targets: set[str] | frozenset[str] | None = None,
    axial_requested: bool = False,
    axial_skip_reason: str = "",
) -> dict[str, Any]:
    """
    Two-tier multi-label root cause clustering (inspired by Transluce Docent / Clio / Braintrust / Hamel Axial Coding):
      1. Multi-label expansion: every independent issue on a trace enters its own cluster (latency never hides soft root causes).
      2. Track A (Deterministic, 0 Token): profile custom rules + latency/cancel symptom rules.
      3. Track B (Optional single-call Axial Coding Reduce): groups residual unclustered root-cause summaries by shared fix,
         with strict item_id verification and graceful fallback to taxonomy+span grouping.
      4. Partition into systemic clusters (count >= min_cluster_size or P0) vs isolated outliers (single-off P1/P2),
         ranked by severity -> root_cause before symptom -> unique real users -> count.
    """
    if not isinstance(min_cluster_size, int) or isinstance(min_cluster_size, bool) or min_cluster_size < 1:
        raise ValueError(f"min_cluster_size must be a positive integer, got {min_cluster_size!r}")

    custom_rules = (profile or {}).get("cluster_rules") or []
    det_groups: dict[str, tuple[str, str, str, list[dict[str, Any]]]] = {}
    residual_items: list[dict[str, Any]] = []
    total_entries = 0

    for r in issues:
        tools = [t["name"] for t in (r.get("tools") or []) if isinstance(t, dict) and t.get("name")]
        for iss in _iter_trace_issue_entries(r):
            total_entries += 1
            key, title, desc, method = _match_deterministic_cluster_key(iss, tools, cat_map, custom_rules)
            entry = {
                "trace_id": r["trace_id"],
                "root_id": r.get("root_id", ""),
                "user_id": str(r.get("user_id") or ""),
                "traffic_type": r.get("traffic_type", "real_user"),
                "category": str(iss.get("category") or "UNKNOWN_NEW_FAILURE"),
                "severity": str(iss.get("severity") or r.get("severity") or "P2"),
                "span_name": str(iss.get("first_failure_span_name") or "other"),
                "causal_chain": str(iss.get("causal_chain") or ""),
                "remediation_target": str(iss.get("remediation_target") or r.get("remediation_target") or "system_prompt"),
                "fallback_key": key,
                "fallback_title": title,
                "fallback_desc": desc,
            }
            if method == "taxonomy_fallback":
                entry["item_id"] = f"I{len(residual_items)}"
                residual_items.append(entry)
            else:
                if key not in det_groups:
                    det_groups[key] = (title, desc, method, [])
                det_groups[key][3].append(entry)

    supports_axial = axial_reducer is not None and callable(getattr(axial_reducer, "cluster_issue_items", None))
    skip_err = ""
    if axial_reducer is not None and not supports_axial:
        skip_err = "axial_reducer does not implement cluster_issue_items"
    elif axial_requested and not supports_axial:
        skip_err = axial_skip_reason or "axial clustering requested without an available LLM judge"

    axial_audit: dict[str, Any] = {
        "enabled": supports_axial,
        "requested": bool(axial_requested or axial_reducer is not None),
        "status": "skipped",
        "input_items": len(residual_items),
        "merged_clusters": 0,
        "error": skip_err,
    }
    axial_groups: list[tuple[str, str, str, str, list[dict[str, Any]]]] = []
    claimed_ids: set[str] = set()
    valid_override_targets = set(allowed_targets) if allowed_targets is not None else set(DEFAULT_REMEDIATION_TARGETS)
    for it in residual_items:
        t = str(it.get("remediation_target") or "").strip().lower()
        if t and t != "none":
            valid_override_targets.add(t)

    if supports_axial and len(residual_items) >= 2:
        by_id = {it["item_id"]: it for it in residual_items}
        try:
            raw_clusters = _invoke_axial_reducer(
                axial_reducer, residual_items, cat_map, allowed_targets=valid_override_targets
            )
            staged_groups: list[tuple[str, str, str, str, list[dict[str, Any]]]] = []
            staged_claimed: set[str] = set()
            for idx, rc in enumerate(raw_clusters):
                if not isinstance(rc, dict):
                    continue
                raw_ids = rc.get("item_ids")
                if not isinstance(raw_ids, list):
                    continue
                override_target = _normalize_remediation_target(
                    rc.get("remediation_target"),
                    default="",
                    allow_none=False,
                    allowed_targets=valid_override_targets,
                )
                valid_entries: list[dict[str, Any]] = []
                for iid in raw_ids:
                    if isinstance(iid, str) and iid in by_id and iid not in staged_claimed:
                        staged_claimed.add(iid)
                        copied = dict(by_id[iid])
                        if override_target:
                            copied["remediation_target"] = override_target
                        valid_entries.append(copied)
                if not valid_entries:
                    continue
                title = _as_clean_str(rc.get("title")) or valid_entries[0]["fallback_title"]
                desc = _as_clean_str(rc.get("desc")) or valid_entries[0]["causal_chain"][:120]
                staged_groups.append((f"AXIAL:{idx + 1}", title, desc, "axial_llm", valid_entries))
            axial_groups = staged_groups
            claimed_ids = staged_claimed
            axial_audit["status"] = "ok"
            axial_audit["merged_clusters"] = sum(
                1 for g in axial_groups if len({e["trace_id"] for e in g[4]}) >= min_cluster_size
            )
        except Exception as exc:
            axial_audit["status"] = "fallback"
            axial_audit["error"] = truncate_text(str(exc), 200)
            axial_groups = []
            claimed_ids = set()

    # Any residual item not claimed by axial reducer falls back deterministically to taxonomy+span
    for it in residual_items:
        if it["item_id"] in claimed_ids:
            continue
        k = it["fallback_key"]
        if k not in det_groups:
            det_groups[k] = (it["fallback_title"], it["fallback_desc"], "taxonomy_fallback", [])
        det_groups[k][3].append(it)

    all_grouped: list[tuple[str, str, str, str, list[dict[str, Any]]]] = [
        (k, v[0], v[1], v[2], v[3]) for k, v in det_groups.items()
    ] + axial_groups

    all_records = _build_cluster_records(all_grouped)
    systemic = [c for c in all_records if c["count"] >= min_cluster_size or c["severity"] == "P0"]
    outliers = [c for c in all_records if c["count"] < min_cluster_size and c["severity"] != "P0"]

    return {
        "clusters": systemic,
        "outliers": outliers,
        "axial_reduce": axial_audit,
        "stats": {
            "total_issue_traces": len(issues),
            "total_issue_entries": total_entries,
            "min_cluster_size": min_cluster_size,
            "cluster_count": len(systemic),
            "outlier_count": len(outliers),
        },
    }


def build_root_cause_clusters(
    issues: list[dict[str, Any]],
    cat_map: dict[str, str],
    profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Multi-label cluster list wrapper (note: expands all issues per trace, so total cluster counts may exceed trace count)."""
    pack = build_cluster_analysis(issues, cat_map, profile=profile, axial_reducer=None, min_cluster_size=1)
    return pack["clusters"]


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


def render_html_report(
    results: list[dict[str, Any]],
    taxonomy: dict[str, Any],
    meta: dict[str, Any],
    window_overview: dict[str, Any] | None = None,
    sampling_buckets: list[dict[str, Any]] | None = None,
    profile: dict[str, Any] | None = None,
    weighted_estimate: dict[str, Any] | None = None,
    calibration_estimate: dict[str, Any] | None = None,
    cascade_summary: dict[str, Any] | None = None,
    cluster_analysis: dict[str, Any] | None = None,
) -> str:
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
    ca = cluster_analysis or build_cluster_analysis(issues, cat_map, profile=profile)
    clusters = ca["clusters"]
    outliers = ca.get("outliers") or []
    axial_info = ca.get("axial_reduce") or {}
    cluster_stats = ca.get("stats") or {}
    wo = window_overview or {}
    buckets = sampling_buckets or []
    we = weighted_estimate or (compute_weighted_global_estimate(buckets) if buckets else None)
    ce = calibration_estimate
    cs = cascade_summary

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
    report_title = meta.get("report_title") or "AI Agent 自动评测与轨迹归因报告"

    def sev_badge(sev: str) -> str:
        cls = {"P0": "b-p0", "P1": "b-p1", "P2": "b-p2"}.get(sev, "b-ok")
        lbl = {"P0": "P0 严重", "P1": "P1 需关注", "P2": "P2 优化", "NONE": "正常"}.get(sev, sev)
        return f"<span class='badge {cls}'>{html.escape(lbl)}</span>"

    def bucket_badge(b: str) -> str:
        if not b:
            return ""
        bm = BUCKET_META.get(b, {"short": b})
        cls = {
            "T0_EXPLICIT_ISSUE": "b-t0",
            "T1_USER_CHAT": "b-t1",
            "T2_COMPLEX_OR_SPECIAL": "b-t2",
            "T3_PAGE_BASELINE": "b-t3",
            "T4_SYNTHETIC_CHECK": "b-syn",
        }.get(b, "b-env")
        return f"<span class='badge {cls}'>{html.escape(bm['short'])}</span>"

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

    bucket_rows = []
    for bk in buckets:
        b_id = bk["bucket"]
        bm = BUCKET_META.get(b_id, {"label": b_id, "desc": ""})
        rate_str = f"{bk['issue_rate_pct']:.1f}%" if bk["sampled"] > 0 else "未进裁判"
        sev_str = bk.get("severity_summary") or ("—" if bk["sampled"] == 0 else "全部正常")
        bucket_rows.append(
            f"<tr>"
            f"<td>{bucket_badge(b_id)} <strong>{html.escape(bm['label'])}</strong><div class='muted' style='font-size:12px;margin-top:2px;'>{html.escape(bm['desc'])}</div></td>"
            f"<td class='num'>{bk['pool']}</td>"
            f"<td class='num'><strong>{bk['sampled']}</strong></td>"
            f"<td class='num'><strong>{bk['issues']}</strong></td>"
            f"<td class='num'>{html.escape(rate_str)}</td>"
            f"<td>{html.escape(sev_str)}</td>"
            f"</tr>"
        )

    syn_health_html = ""
    if wo.get("synthetic_total", 0) > 0:
        syn_bad = wo.get("synthetic_explicit_issues", 0)
        syn_links = " · ".join(
            f"<a href='{html.escape(build_ui_link(trace_tpl, item, meta['env']) or '#')}' target='_blank'><code>{html.escape(item['trace_id'][:8])}</code>({html.escape('/'.join(item['reasons']))})</a>"
            for item in wo.get("synthetic_sample_issues", [])[:5]
        )
        syn_health_html = (
            f"<div class='syn-bar'>🧪 <strong>巡检/测试流量独立体检栏：</strong>共 <strong>{wo['synthetic_total']}</strong> 条已剥离主配额，"
            f"0 Token 硬体检发现 <strong style='color:{'var(--p1)' if syn_bad else 'var(--ok)'}'>{syn_bad} 条</strong>硬异常"
            + (f"：{syn_links}" if syn_links else "（全部通过）")
            + "</div>"
        )

    def _render_cluster_row(cl: dict[str, Any]) -> str:
        t_lbl = target_labels.get(cl["remediation_target"], cl["remediation_target"])
        sample_links = " · ".join(
            f"<a href='{html.escape(build_ui_link(trace_tpl, tr, meta['env']) or '#')}' target='_blank'><code>{html.escape(tr['trace_id'][:8])}</code></a>"
            for tr in cl["traces"][:6]
        )
        if len(cl["traces"]) > 6:
            sample_links += f" 等 {len(cl['traces'])} 条"
        role_badge = (
            "<span class='badge b-t1'>病根</span>"
            if cl.get("issue_role") == "root_cause"
            else "<span class='badge b-t2'>症状</span>"
        )
        method_lbl = {
            "profile_rule": "规则簇",
            "axial_llm": "语义归簇",
            "symptom_rule": "症状簇",
            "taxonomy_fallback": "兜底簇",
        }.get(cl.get("clustering_method", ""), "")
        method_badge = f"<span class='badge b-env'>{html.escape(method_lbl)}</span>" if method_lbl else ""
        u_cnt = cl.get("unique_user_count", 0)
        scope_text = (
            f"<strong>{u_cnt} 人</strong>（真实 {cl['real_user_count']} 条"
            + (f" / 测试 {cl['synthetic_count']}" if cl["synthetic_count"] else "")
            + "）"
        )
        return (
            f"<tr>"
            f"<td>{sev_badge(cl['severity'])} {role_badge} {method_badge} <strong>{html.escape(cl['title'])}</strong>"
            f"<div class='muted' style='font-size:12px;margin-top:2px;'>{html.escape(cl['desc'])}</div></td>"
            f"<td class='num'><strong>{cl['count']}</strong></td>"
            f"<td>{scope_text}</td>"
            f"<td>{html.escape(t_lbl)}</td>"
            f"<td>{sample_links}</td>"
            f"</tr>"
        )

    cluster_rows = [_render_cluster_row(cl) for cl in clusters]
    outlier_rows = [_render_cluster_row(cl) for cl in outliers]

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

        cur_q = r["question"] or (json.dumps(r["page_context"], ensure_ascii=False) if r.get("page_context") else r.get("root_input")) or "(empty input)"
        chat_parts.append(f"<div class='bubble bubble-user'><div class='b-role'>本轮输入 · {format_local_time(r['start_time'])}</div><div class='b-text'>{html.escape(cur_q)}</div></div>")

        if r.get("context_preview"):
            pv_text = "\n".join(f"{k}: {v}" for k, v in r["context_preview"].items())
            chat_parts.append(
                f"<details class='tool-box'><summary>📄 预加载上下文摘录（<code>{', '.join(r['context_preview'].keys())}</code>）</summary>"
                f"<pre class='code-pre'>{html.escape(pv_text)}</pre></details>"
            )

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
            f"      <span class='case-idx'>#{idx}</span> {sev_badge(r['severity'])} {bucket_badge(r.get('sampling_bucket', ''))} "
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
        q_short = r["question"] or (r.get("page_context") or {}).get("page") or r.get("root_name") or ""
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
        b_id = r.get("sampling_bucket") or ""
        row_cls = "row-issue" if r["has_issue"] else "row-ok"
        all_rows.append(
            f"<tr class='{row_cls}' data-issue='{'1' if r['has_issue'] else '0'}' data-bucket='{html.escape(b_id)}'>"
            f"<td style='white-space:nowrap;'>{format_local_time(r['start_time'])}</td>"
            f"<td>{bucket_badge(b_id)} {html.escape(r['user_id'] or '-')}</td>"
            f"<td>{html.escape(truncate_text(q_short, 40))}</td>"
            f"<td><code>{html.escape(t_names)}</code></td>"
            f"<td class='num'>{r['latency_s']}s</td>"
            f"<td>{sev_badge(r['severity'])} {html.escape(cat_label)}</td>"
            f"<td style='white-space:nowrap;'>{link_html}</td>"
            f"</tr>"
        )

    funnel_section = ""
    if bucket_rows or syn_health_html:
        funnel_section = f"""
  <div class="section">
    <h2>一、高价值分层抽样漏斗与各桶独立异常率（防抽偏口径）</h2>
    <table>
      <thead><tr><th>价值分桶</th><th class="num">窗口全量</th><th class="num">抽中深查</th><th class="num">检出异常</th><th class="num">本桶异常率</th><th>严重度分布</th></tr></thead>
      <tbody>{''.join(bucket_rows)}</tbody>
    </table>
    {syn_health_html}
  </div>"""

    alert_banners: list[str] = []
    if we and we.get("unsampled_buckets"):
        unsampled_lbls = "、".join(BUCKET_META.get(b, {"short": b})["short"] for b in we["unsampled_buckets"])
        alert_banners.append(
            f"⚠️ <strong>部分流量分桶未抽样：</strong>{html.escape(unsampled_lbls)} 抽样数为 0，"
            f"当前加权大盘仅覆盖 <strong>{we['coverage_pct']:.1f}%</strong> 真实流量。"
        )
    if cs and cs.get("same_family_warning"):
        alert_banners.append(
            f"⚠️ <strong>同源模型共振提醒：</strong>初筛裁判（<code>{html.escape(cs.get('stage1_model', ''))}</code>）与复核裁判"
            f"（<code>{html.escape(cs.get('stage2_model', ''))}</code>）属于同一模型家族（{html.escape(cs.get('stage1_family', ''))}），"
            "存在同源误杀共振风险，建议跨模型家族配置。"
        )
    if cs and cs.get("error_fallback", 0) > 0:
        alert_banners.append(
            f"⚠️ <strong>二级复核裁判异常降级：</strong>共 <strong>{cs['error_fallback']}</strong> 条升级复核请求失败，"
            "已自动回退采用初筛裁判结论，请检查二级复核密钥、接口兼容性与限流状态。"
        )
    if ce and ce.get("status") == "uncalibratable":
        alert_banners.append(
            f"⚠️ <strong>统计校准未生效：</strong>{html.escape(str(ce.get('reason') or '校准参数无效'))}，当前报告仍展示未去皮的加权原始率。"
        )
    if ce and ce.get("drift_warnings"):
        w_text = "；".join(ce["drift_warnings"])
        alert_banners.append(
            f"⚠️ <strong>校准漂移提醒：</strong>{html.escape(w_text)}。请重跑 <code>golden_eval.py --save-calibration</code> 复校。"
        )
    if ce and ce.get("sample_size_note"):
        alert_banners.append(f"ℹ️ <strong>样本量提示：</strong>{html.escape(ce['sample_size_note'])}。")
    if axial_info.get("status") == "fallback":
        alert_banners.append(
            f"⚠️ <strong>语义轴向归簇异常降级：</strong>轻量归簇调用失败（<code>{html.escape(str(axial_info.get('error') or 'error'))}</code>），"
            "已自动回退为确定性兜底分组，未丢失任何异常条目。"
        )

    alert_banner_html = ""
    if alert_banners:
        alert_banner_html = (
            "<div class='warn-box'>"
            + "".join(f"<div class='warn-line'>{line}</div>" for line in alert_banners)
            + "</div>"
        )

    weighted_kpi_val = f"{we['weighted_issue_rate_pct']:.1f}%" if we and we.get("covered_pool", 0) > 0 else f"{issue_rate:.1f}%"
    weighted_kpi_sub = (
        f"按真实各桶占比加权还原（覆盖 {we['coverage_pct']:.1f}% 流量）；原始抽检 {issue_rate:.1f}%"
        if we and we.get("covered_pool", 0) > 0
        else f"通过 {ok_count} / 总抽检 {total}（P0:{p0_cnt} · P1:{p1_cnt} · P2:{p2_cnt}）"
    )
    if ce and ce.get("status") == "ok" and ce.get("calibrated_rate_pct") is not None:
        cal_badge = "（已去皮校准）" if not ce.get("is_stale") else "（校准已过期）"
        weighted_kpi_val = f"{ce['calibrated_rate_pct']:.1f}%"
        weighted_kpi_sub = (
            f"校准前加权原始率 {ce['raw_rate_pct']:.1f}% · 金标 TPR={ce['tpr']*100:.0f}% / TNR={ce['tnr']*100:.0f}% {cal_badge}"
        )

    if cs and cs.get("enabled"):
        judge_kpi_label = "双级裁判漏斗（初筛 → 旗舰复核）"
        judge_kpi_val = f"{cs['escalated']} / {cs['stage1_total']}"
        fallback_note = f" · 复核异常回退 {cs['error_fallback']} 条" if cs.get("error_fallback") else ""
        judge_kpi_sub = (
            f"旗舰复核推翻误杀 {cs['overturned_fp']} 条 · 灰区捞回漏报 {cs['caught_gray_fn']} 条 · 分歧 {cs['disagreements']} 条{fallback_note}"
        )
    else:
        judge_kpi_label = "检出来源（硬规则 / AI 裁判）"
        judge_kpi_val = (
            f"{sum(1 for r in issues if any(i['source']=='代码规则' for i in r['issues']))} / "
            f"{sum(1 for r in issues if any(i['source']=='AI 裁判' for i in r['issues']))}"
        )
        judge_kpi_sub = "硬规则零成本兜底，裁判抓语义软缺陷"

    real_total_disp = wo.get("real_user_total", total)
    exp_cnt_disp = wo.get("real_user_explicit_issues", 0)
    exp_rate_disp = wo.get("real_user_explicit_rate_pct", 0.0)
    time_span = f"{wo.get('real_earliest')} ~ {wo.get('real_latest')}" if wo.get("real_earliest") else f"近 {meta['hours']} 小时"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(report_title)} · {html.escape(meta['report_date'])}</title>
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
  .b-syn {{ background: #f3e8ff; color: #7e22ce; border: 1px solid #d8b4fe; }}
  .b-t0 {{ background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }}
  .b-t1 {{ background: #eef2ff; color: #3730a3; border: 1px solid #c7d2fe; }}
  .b-t2 {{ background: #fff7ed; color: #c2410c; border: 1px solid #fed7aa; }}
  .b-t3 {{ background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }}
  .syn-bar {{ margin-top: 12px; padding: 10px 14px; border-radius: 8px; background: #faf5ff; border: 1px solid #e9d5ff; font-size: 13px; color: #581c87; }}
  .warn-box {{ margin-bottom: 16px; padding: 12px 16px; border-radius: 10px; background: #fffbeb; border: 1px solid #fcd34d; border-left: 4px solid #d97706; font-size: 13px; color: #92400e; }}
  .warn-line {{ margin: 4px 0; }}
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
    <h1>{html.escape(report_title)} · {html.escape(meta['report_date'])}</h1>
    <div class="meta">
      环境 <code>{html.escape(meta['env'] or 'all')}</code> ·
      窗口：近 {meta['hours']} 小时（覆盖 {html.escape(time_span)}） ·
      全量真实用户 <strong>{real_total_disp}</strong> 条 → 深度归因 <strong>{total}</strong> 条 ·
      裁判：<code>{html.escape(meta['judge_model'])}</code> ·
      分类表：<code>{html.escape(taxonomy.get('version', 'v1'))}</code> ·
      引擎：<code>agent-trace-rca {SCRIPT_VERSION}</code>
    </div>
    <div class="summary-box">
      <strong>一句话结论：</strong>
      共抽检 <strong>{total}</strong> 条高价值轨迹，健康通过 <strong>{ok_count} 条（{pass_rate:.1f}%）</strong>，检出异常 <strong>{len(issues)} 条（{issue_rate:.1f}%）</strong>（P0: {p0_cnt} · P1: {p1_cnt} · P2: {p2_cnt}）。
      <ul>{''.join(summary_items)}</ul>
    </div>
  </div>

  {alert_banner_html}
  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">窗口全量真实用户（无偏大盘）</div>
      <div class="val" style="color:var(--primary)">{real_total_disp} 条</div>
      <div class="sub">0 Token 显性硬异常 {exp_cnt_disp} 条（{exp_rate_disp:.1f}%）</div>
    </div>
    <div class="kpi">
      <div class="label">{'校准后估计真实异常率' if (ce and ce.get('status') == 'ok') else '加权还原大盘异常率'}</div>
      <div class="val" style="color:{'var(--p1)' if issues else 'var(--ok)'}">{weighted_kpi_val}</div>
      <div class="sub">{html.escape(weighted_kpi_sub)}</div>
    </div>
    <div class="kpi">
      <div class="label">{html.escape(judge_kpi_label)}</div>
      <div class="val">{judge_kpi_val}</div>
      <div class="sub">{html.escape(judge_kpi_sub)}</div>
    </div>
    <div class="kpi">
      <div class="label">共性问题簇 / 偶发孤例</div>
      <div class="val" style="font-size:17px;padding-top:6px;">{len(clusters)} 簇 · {len(outliers)} 孤例</div>
      <div class="sub">{f"头号落点：{html.escape(target_labels.get(target_counter.most_common(1)[0][0], '无'))}（{target_counter.most_common(1)[0][1]} 条）" if target_counter else "全量健康"}</div>
    </div>
  </div>
  {funnel_section}

  <div class="section">
    <h2>共性根因问题簇（共 {len(clusters)} 簇 · 按严重度 / 病根优先 / 独立用户数排序）</h2>
    <div class="muted" style="font-size:12.5px;margin:-8px 0 12px;">
      多标签入簇口径：{cluster_stats.get('total_issue_traces', len(issues))} 条异常轨迹共拆出 <strong>{cluster_stats.get('total_issue_entries', len(issues))} 个</strong>独立问题项（高延迟不再遮蔽叠加的软病根）；命中 ≥{cluster_stats.get('min_cluster_size', DEFAULT_MIN_CLUSTER_SIZE)} 条或 P0 归入共性簇，其余单次偶发隔离至下方孤例区。{'（已启用 1 次轻量语义轴向归簇）' if axial_info.get('status') == 'ok' else ''}
    </div>
    <table>
      <thead><tr><th>共性病灶 / 症状</th><th class="num">条数</th><th>影响用户与口径</th><th>修复落点</th><th>直达样本</th></tr></thead>
      <tbody>{''.join(cluster_rows) if cluster_rows else '<tr><td colspan="5" class="muted">本次窗口无共性问题簇（单次偶发项见下方孤例区）</td></tr>'}</tbody>
    </table>
    {f"<details class='sub-details' style='margin-top:14px;'><summary><strong>待观察偶发孤例（仅出现 1 次且非 P0，共 {len(outliers)} 项）</strong></summary><table style='margin-top:8px;'><thead><tr><th>孤例病灶 / 症状</th><th class='num'>条数</th><th>影响用户与口径</th><th>修复落点</th><th>直达样本</th></tr></thead><tbody>{''.join(outlier_rows)}</tbody></table></details>" if outlier_rows else ""}
  </div>

  <div class="section">
    <h2>错误分类分布（Error Taxonomy）</h2>
    <table>
      <thead><tr><th>错误类型</th><th class="num">条数</th><th>占比</th><th>严重度</th><th>主要修复落点</th></tr></thead>
      <tbody>{''.join(cat_rows) if cat_rows else '<tr><td colspan="5" class="muted">本次窗口无异常命中</td></tr>'}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>异常轨迹逐条诊断（共 {len(issues)} 条）</h2>
    {''.join(issue_cards) if issue_cards else '<p class="muted">本次窗口内无异常轨迹。</p>'}
  </div>

  <div class="section">
    <h2>
      <span>全部抽检明细（共 {total} 条）</span>
      <span class="filter-btns">
        <button class="active" onclick="filterRows('all', this)">全部 ({total})</button>
        <button onclick="filterRows('issue', this)">只看异常 ({len(issues)})</button>
        <button onclick="filterRows('ok', this)">只看正常 ({ok_count})</button>
        <button onclick="filterRows('T0_EXPLICIT_ISSUE', this)">T0 显性</button>
        <button onclick="filterRows('T1_USER_CHAT', this)">T1 对话</button>
        <button onclick="filterRows('T2_COMPLEX_OR_SPECIAL', this)">T2 复杂</button>
        <button onclick="filterRows('T3_PAGE_BASELINE', this)">T3 基线</button>
      </span>
    </h2>
    <table>
      <thead><tr><th>时间</th><th>分桶 / 用户</th><th>输入摘要</th><th>调用工具</th><th class="num">耗时</th><th>判定结果</th><th>Trace 链接</th></tr></thead>
      <tbody id="all-tbody">{''.join(all_rows)}</tbody>
    </table>
  </div>

  <div class="footer">
    Generated by <code>agent-trace-rca ({SCRIPT_VERSION})</code>
  </div>
</div>
<script>
function filterRows(mode, btn) {{
  document.querySelectorAll('.filter-btns button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#all-tbody tr').forEach(tr => {{
    const isIssue = tr.getAttribute('data-issue') === '1';
    const bucket = tr.getAttribute('data-bucket') || '';
    const show = (
      mode === 'all' ||
      (mode === 'issue' && isIssue) ||
      (mode === 'ok' && !isIssue) ||
      (mode === bucket)
    );
    tr.style.display = show ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""


def summarize_cascade_audits(
    results: list[dict[str, Any]],
    stage1_model: str = "",
    stage2_model: str = "",
) -> dict[str, Any] | None:
    audits = [r["cascade_audit"] for r in results if isinstance(r.get("cascade_audit"), dict)]
    if not audits:
        return None
    s1_m = stage1_model or audits[0].get("stage1_model", "")
    s2_m = stage2_model or audits[0].get("stage2_model", "")
    s1_fam = detect_model_family(s1_m)
    s2_fam = detect_model_family(s2_m)
    return {
        "enabled": True,
        "stage1_model": s1_m,
        "stage2_model": s2_m,
        "stage1_family": s1_fam,
        "stage2_family": s2_fam,
        "same_family_warning": (s1_fam != "unknown" and s1_fam == s2_fam),
        "stage1_total": len(audits),
        "escalated": sum(1 for a in audits if a.get("escalated")),
        "confirmed_issue": sum(1 for a in audits if a.get("outcome") == "stage2_confirmed"),
        "overturned_fp": sum(1 for a in audits if a.get("outcome") == "stage2_overturned_fp"),
        "caught_gray_fn": sum(1 for a in audits if a.get("outcome") == "stage2_caught_gray_fn"),
        "confirmed_ok": sum(1 for a in audits if a.get("outcome") == "stage2_confirmed_ok"),
        "error_fallback": sum(1 for a in audits if a.get("outcome") == "stage2_error_fallback"),
        "disagreements": sum(1 for a in audits if a.get("disagreement")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"agent-trace-rca ({SCRIPT_VERSION}): Generic Automated RCA for Langfuse v4 Traces")
    parser.add_argument("--env", default="production", help="Langfuse environment filter (empty for all)")
    parser.add_argument("--root-name", default="", help="Single root observation name filter")
    parser.add_argument("--root-names", default="", help="Comma-separated root observation names (overrides profile root_names)")
    parser.add_argument("--profile", type=Path, default=None, help="Optional domain profile JSON (declarative rules/roots/URLs)")
    parser.add_argument("--hours", type=int, default=24, help="Lookback window in hours (default: 24)")
    parser.add_argument("--limit", type=int, default=40, help="Max high-value traces to sample (default: 40)")
    parser.add_argument("--baseline-reserve-ratio", type=float, default=None, help="Protected quota ratio [0.0-0.8] reserved for non-explicit baseline (default: 0.2)")
    parser.add_argument("--max-scan", type=int, default=600, help="Max roots per name to scan in Layer 0 (default: 600)")
    parser.add_argument("--include-synthetic", action="store_true", help="Include up to 5 synthetic/probe traces in judge budget")
    parser.add_argument("--judge-model", default="", help=f"Stage-1 OpenAI-compatible judge model (default: env or {DEFAULT_JUDGE_MODEL})")
    parser.add_argument("--reasoning-effort", default="low", choices=["none", "low", "medium"], help="Reasoning effort for Stage-1 reasoning models")
    parser.add_argument("--verifier-model", default="", help="Optional Stage-2 flagship verifier model for two-stage cascade (cross-family recommended)")
    parser.add_argument("--verifier-base-url", default="", help="Optional OpenAI-compatible base URL for Stage-2 verifier")
    parser.add_argument("--verifier-reasoning-effort", default="medium", choices=["none", "low", "medium"], help="Reasoning effort for Stage-2 verifier")
    parser.add_argument("--cascade-gray-zone", type=float, default=DEFAULT_CASCADE_GRAY_ZONE, help="Escalate Stage-1 OK verdicts with confidence below this threshold to Stage-2 (default: 0.75)")
    parser.add_argument("--skip-judge", action="store_true", help="Run Layer 1 deterministic rules only (0 token cost)")
    parser.add_argument("--axial-cluster", action="store_true", help="Opt-in single-call LLM axial clustering for residual root causes (sends regex-redacted diagnosis summaries; adds 1 LLM call)")
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER_SIZE, help="Min issue count to form a systemic cluster (P0 always forms a cluster; default: 2)")
    parser.add_argument("--latency-threshold", type=float, default=8.5, help="High latency threshold in seconds")
    parser.add_argument("--calibration-file", type=Path, default=None, help="Optional calibration JSON exported by golden_eval.py --save-calibration")
    parser.add_argument("--calibration-max-age-days", type=int, default=DEFAULT_CALIBRATION_MAX_AGE_DAYS, help="Max age in days before flagging calibration drift (default: 30)")
    parser.add_argument("--export-golden-drafts", type=Path, default=None, help="Optional output path to export redacted human-review golden draft candidates JSON")
    parser.add_argument("--golden-drafts-limit", type=int, default=30, help="Max golden draft candidates to export (default: 30)")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Path to .env file")
    parser.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY_PATH, help="Path to Error Taxonomy JSON")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Report output directory")
    parser.add_argument("--report-prefix", default="", help="Report filename suffix after date (default: trace-rca or profile setting)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads")
    parser.add_argument("--demo", action="store_true", help="Run zero-key offline demo using bundled synthetic traces (no Langfuse/OpenAI required)")
    parser.add_argument("--demo-file", type=Path, default=DEFAULT_DEMO_PATH, help="Optional custom synthetic demo fixture JSON")
    args = parser.parse_args(argv)
    if args.min_cluster_size < 1:
        print(f"ERROR: --min-cluster-size must be >= 1, got {args.min_cluster_size}", file=sys.stderr)
        return 2

    if args.demo:
        return run_demo_mode(args)

    profile = load_profile(args.profile)
    env_vars = load_env_file(args.env_file)
    pk = env_vars.get("LANGFUSE_PUBLIC_KEY") or os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sk = env_vars.get("LANGFUSE_SECRET_KEY") or os.environ.get("LANGFUSE_SECRET_KEY", "")
    lf_base = (
        env_vars.get("LANGFUSE_PUBLIC_BASE_URL")
        or os.environ.get("LANGFUSE_PUBLIC_BASE_URL")
        or profile.get("langfuse_base_url")
        or env_vars.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_BASE_URL")
        or profile.get("default_langfuse_base_url")
        or "https://cloud.langfuse.com"
    )

    openai_key = env_vars.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    openai_base = env_vars.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE
    judge_model = args.judge_model or env_vars.get("OPENAI_JUDGE_MODEL") or profile.get("default_judge_model") or DEFAULT_JUDGE_MODEL

    verifier_model = (
        args.verifier_model
        or env_vars.get("VERIFIER_JUDGE_MODEL")
        or os.environ.get("VERIFIER_JUDGE_MODEL", "")
        or env_vars.get("OPENAI_VERIFIER_MODEL")
        or os.environ.get("OPENAI_VERIFIER_MODEL", "")
        or profile.get("default_verifier_model", "")
    )
    verifier_key = env_vars.get("VERIFIER_API_KEY") or os.environ.get("VERIFIER_API_KEY") or openai_key
    verifier_base = (
        args.verifier_base_url
        or env_vars.get("VERIFIER_BASE_URL")
        or os.environ.get("VERIFIER_BASE_URL")
        or openai_base
    )

    trace_ui_tpl = (
        env_vars.get("TRACE_UI_URL_TEMPLATE")
        or os.environ.get("TRACE_UI_URL_TEMPLATE")
        or profile.get("trace_ui_url_template")
        or f"{lf_base.rstrip('/')}/trace/{{trace_id}}"
    )
    sess_ui_tpl = (
        env_vars.get("SESSION_UI_URL_TEMPLATE")
        or os.environ.get("SESSION_UI_URL_TEMPLATE")
        or profile.get("session_ui_url_template")
        or ""
    )

    if not pk or not sk:
        print("ERROR: Missing LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY", file=sys.stderr)
        return 1
    if not args.skip_judge and not openai_key:
        print("WARN: OPENAI_API_KEY not found, running Layer 1 deterministic rules only.", file=sys.stderr)

    with args.taxonomy.open("r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    calibration_data = None
    if args.calibration_file:
        if not args.calibration_file.exists():
            print(f"ERROR: Calibration file not found: {args.calibration_file}", file=sys.stderr)
            return 1
        calibration_data = json.loads(args.calibration_file.read_text(encoding="utf-8"))

    if args.root_names:
        root_names = [x.strip() for x in args.root_names.split(",") if x.strip()]
    elif args.root_name:
        root_names = [args.root_name]
    else:
        root_names = list(profile.get("root_names") or [])

    lf = LangfuseClient(lf_base, pk, sk)
    since_iso = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    t0 = time.time()
    print(f"[1/4] Scanning full {args.hours}h roots (env={args.env or 'all'}, limit={args.limit})...")
    all_roots = lf.fetch_all_root_observations(args.env, root_names, since_iso, max_scan=args.max_scan)
    if not all_roots:
        print("      No root observations found in window.")
        return 0
    roots, sampling_stats, window_overview = sample_high_value_roots(
        all_roots,
        limit=args.limit,
        latency_threshold=args.latency_threshold,
        include_synthetic=args.include_synthetic,
        profile=profile,
        baseline_reserve_ratio=args.baseline_reserve_ratio,
    )
    print(
        f"      Scanned {window_overview['total_roots']} roots (real={window_overview['real_user_total']}, "
        f"synthetic={window_overview['synthetic_total']}, reserve={window_overview['baseline_reserved_slots']}, "
        f"span={window_overview['real_earliest']}~{window_overview['real_latest']}, {time.time()-t0:.1f}s)"
    )
    print(
        f"      Selected {len(roots)}: "
        f"T0={sampling_stats['T0_EXPLICIT_ISSUE']['sampled']}/{sampling_stats['T0_EXPLICIT_ISSUE']['pool']} | "
        f"T1={sampling_stats['T1_USER_CHAT']['sampled']}/{sampling_stats['T1_USER_CHAT']['pool']} | "
        f"T2={sampling_stats['T2_COMPLEX_OR_SPECIAL']['sampled']}/{sampling_stats['T2_COMPLEX_OR_SPECIAL']['pool']} | "
        f"T3={sampling_stats['T3_PAGE_BASELINE']['sampled']}/{sampling_stats['T3_PAGE_BASELINE']['pool']} | "
        f"T4={sampling_stats['T4_SYNTHETIC_CHECK']['sampled']}/{sampling_stats['T4_SYNTHETIC_CHECK']['pool']}"
    )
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
            digests.append(build_trace_digest(r, obs, profile=profile))
    digests.sort(key=lambda d: d.get("start_time") or "", reverse=True)
    digests_by_id = {d["trace_id"]: d for d in digests}
    print(f"      Subtrees ready ({time.time()-t1:.1f}s)")

    stage1_judge = None if args.skip_judge or not openai_key else OpenAIJudge(openai_key, openai_base, judge_model, reasoning_effort=args.reasoning_effort)
    cascade_judge: CascadeJudge | None = None
    active_verifier_model = ""
    if stage1_judge and verifier_model and verifier_key:
        stage2_judge = OpenAIJudge(verifier_key, verifier_base, verifier_model, reasoning_effort=args.verifier_reasoning_effort)
        cascade_judge = CascadeJudge(stage1_judge, stage2_judge, gray_zone_threshold=args.cascade_gray_zone)
        active_verifier_model = verifier_model
        if cascade_judge.same_family_warning:
            print(
                f"      WARN: Stage-1 ({judge_model}) and Stage-2 ({verifier_model}) belong to the same model family "
                f"({cascade_judge.stage1_family}); consider cross-family verification to avoid correlated false positives.",
                file=sys.stderr,
            )

    judge_label = "SKIP" if not stage1_judge else (cascade_judge.model if cascade_judge else judge_model)
    print(f"[3/4] Running Layer 1 rules + Layer 2 RCA Judge (model={judge_label})...")
    t2 = time.time()

    def eval_one(d: dict[str, Any]) -> dict[str, Any]:
        l1 = run_layer1_rules(d, latency_threshold=args.latency_threshold, profile=profile)
        l2 = None
        audit = None
        if stage1_judge and (d.get("outcome") or "").lower() == "ok" and d.get("final_output"):
            try:
                if cascade_judge is not None:
                    l2, audit = cascade_judge.judge_trace_with_audit(taxonomy, d, l1, profile=profile)
                    if audit and audit.get("outcome") == "stage2_error_fallback":
                        print(
                            f"      WARN Stage-2 verifier failed tid={d['trace_id'][:10]} "
                            f"(fallback to Stage-1): {audit.get('stage2_error', '')}",
                            file=sys.stderr,
                        )
                else:
                    l2 = stage1_judge.judge_trace(taxonomy, d, l1, profile=profile)
            except Exception as e:
                print(f"      WARN judge failed tid={d['trace_id'][:10]}: {e}", file=sys.stderr)
        return merge_attribution(d, l1, l2, cascade_audit=audit)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(eval_one, digests):
            results.append(res)
    print(f"      Attribution done ({time.time()-t2:.1f}s)")

    today_str = datetime.now().strftime("%Y-%m-%d")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.report_prefix or profile.get("report_prefix") or "trace-rca"
    html_path = args.out_dir / f"{today_str}-{prefix}.html"
    json_path = args.out_dir / f"{today_str}-{prefix}.json"

    meta = {
        "script_version": SCRIPT_VERSION,
        "sampling_strategy": "stratified_high_value_v2_reserved_baseline",
        "report_title": profile.get("report_title") or "AI Agent 自动评测与轨迹归因报告",
        "report_date": today_str,
        "env": args.env,
        "hours": args.hours,
        "since_iso": since_iso,
        "judge_model": judge_label,
        "stage1_model": "SKIP" if not stage1_judge else judge_model,
        "verifier_model": active_verifier_model,
        "reasoning_effort": args.reasoning_effort,
        "taxonomy_version": taxonomy.get("version", "v1"),
        "trace_ui_url_template": trace_ui_tpl,
        "session_ui_url_template": sess_ui_tpl,
    }

    cat_map = {c["id"]: c["name"] for c in taxonomy["categories"]}
    allowed_targets = _allowed_remediation_targets(taxonomy)
    issues = [r for r in results if r["has_issue"]]
    active_judge = cascade_judge if cascade_judge is not None else stage1_judge
    axial_reducer = active_judge if (args.axial_cluster and active_judge) else None
    axial_skip_reason = ""
    if args.axial_cluster and not stage1_judge:
        axial_skip_reason = "skip_judge enabled" if args.skip_judge else "missing OPENAI_API_KEY"
        print(f"      WARN --axial-cluster skipped ({axial_skip_reason}); falling back to deterministic clustering.", file=sys.stderr)
    cluster_analysis = build_cluster_analysis(
        issues,
        cat_map,
        profile=profile,
        axial_reducer=axial_reducer,
        min_cluster_size=args.min_cluster_size,
        allowed_targets=allowed_targets,
        axial_requested=args.axial_cluster,
        axial_skip_reason=axial_skip_reason,
    )
    clusters = cluster_analysis["clusters"]
    outliers = cluster_analysis["outliers"]
    if cluster_analysis["axial_reduce"]["status"] == "fallback":
        print(
            f"      WARN Axial clustering failed (fallback to deterministic): {cluster_analysis['axial_reduce']['error']}",
            file=sys.stderr,
        )

    sampling_buckets: list[dict[str, Any]] = []
    for b_id in ("T0_EXPLICIT_ISSUE", "T1_USER_CHAT", "T2_COMPLEX_OR_SPECIAL", "T3_PAGE_BASELINE", "T4_SYNTHETIC_CHECK"):
        st = sampling_stats[b_id]
        b_res = [r for r in results if r.get("sampling_bucket") == b_id]
        b_iss = [r for r in b_res if r["has_issue"]]
        sevs = Counter(r["severity"] for r in b_iss)
        sev_summary = " / ".join(f"{k}×{sevs[k]}" for k in ("P0", "P1", "P2") if sevs.get(k)) if b_iss else ""
        sampling_buckets.append({
            "bucket": b_id,
            "pool": st["pool"],
            "sampled": st["sampled"],
            "issues": len(b_iss),
            "issue_rate_pct": round(len(b_iss) / len(b_res) * 100, 1) if b_res else 0.0,
            "severity_summary": sev_summary,
        })

    weighted_estimate = compute_weighted_global_estimate(sampling_buckets)
    cascade_summary = summarize_cascade_audits(results, stage1_model=judge_model, stage2_model=active_verifier_model)
    calibration_estimate = None
    if calibration_data is not None:
        cur_mode = "layer1_only" if not stage1_judge else ("two_stage_cascade" if cascade_judge else "single_judge")
        calibration_estimate = calibrate_issue_rate(
            raw_rate_pct=weighted_estimate["weighted_issue_rate_pct"],
            calibration_data=calibration_data,
            current_judge_model=meta["stage1_model"],
            current_verifier_model=active_verifier_model,
            current_taxonomy_version=meta["taxonomy_version"],
            current_mode=cur_mode,
            max_age_days=args.calibration_max_age_days,
        )

    summary = {
        "total": len(results),
        "issues": len(issues),
        "issue_rate_pct": round(len(issues) / len(results) * 100, 1) if results else 0.0,
        "weighted_issue_rate_pct": weighted_estimate["weighted_issue_rate_pct"],
        "calibrated_issue_rate_pct": (
            calibration_estimate["calibrated_rate_pct"]
            if calibration_estimate and calibration_estimate.get("status") == "ok"
            else None
        ),
    }

    html_path.write_text(
        render_html_report(
            results,
            taxonomy,
            meta,
            window_overview=window_overview,
            sampling_buckets=sampling_buckets,
            profile=profile,
            weighted_estimate=weighted_estimate,
            calibration_estimate=calibration_estimate,
            cascade_summary=cascade_summary,
            cluster_analysis=cluster_analysis,
        ),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            {
                "meta": meta,
                "window_overview": window_overview,
                "sampling_buckets": sampling_buckets,
                "weighted_estimate": weighted_estimate,
                "calibration_estimate": calibration_estimate,
                "cascade_summary": cascade_summary,
                "summary": summary,
                "clusters": clusters,
                "outliers": outliers,
                "cluster_analysis": cluster_analysis,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.export_golden_drafts:
        draft_pack = build_golden_draft_pack(results, digests_by_id, max_cases=args.golden_drafts_limit)
        args.export_golden_drafts.parent.mkdir(parents=True, exist_ok=True)
        args.export_golden_drafts.write_text(json.dumps(draft_pack, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Golden drafts exported: {args.export_golden_drafts} ({draft_pack['stats']})")

    cats = Counter(r["primary_category"] for r in issues)
    print(f"\n[4/4] Reports generated ({SCRIPT_VERSION}):")
    print(f"  HTML: {html_path}")
    print(f"  JSON: {json_path}")
    print(
        f"  Full-window overview: real={window_overview['real_user_total']} "
        f"(explicit={window_overview['real_user_explicit_issues']}/{window_overview['real_user_explicit_rate_pct']}%) | "
        f"weighted_issue_rate={weighted_estimate['weighted_issue_rate_pct']}% (coverage={weighted_estimate['coverage_pct']}%)"
    )
    if calibration_estimate:
        if calibration_estimate.get("status") == "ok":
            print(
                f"  Calibrated true rate: {calibration_estimate['calibrated_rate_pct']}% "
                f"(raw={calibration_estimate['raw_rate_pct']}%, stale={calibration_estimate['is_stale']})"
            )
            if calibration_estimate.get("drift_warnings"):
                print(f"  WARN Calibration drift: {'; '.join(calibration_estimate['drift_warnings'])}", file=sys.stderr)
        else:
            print(f"  WARN Calibration not applied: {calibration_estimate.get('reason', 'uncalibratable')}", file=sys.stderr)
    if cascade_summary:
        print(
            f"  Cascade funnel: escalated={cascade_summary['escalated']}/{cascade_summary['stage1_total']} | "
            f"overturned_fp={cascade_summary['overturned_fp']} | caught_gray_fn={cascade_summary['caught_gray_fn']} | "
            f"disagreements={cascade_summary['disagreements']} | error_fallback={cascade_summary['error_fallback']}"
        )
    print(
        "  Buckets: "
        + " | ".join(
            f"{BUCKET_META[b['bucket']]['short']} {b['issues']}/{b['sampled']}({b['issue_rate_pct']}%)"
            for b in sampling_buckets if b["sampled"] > 0
        )
    )
    print(f"  Total sampled: {len(results)} | Issues: {len(issues)} | Healthy: {len(results)-len(issues)}")
    print(f"  Categories: {dict(cats)}")
    return 0


def run_demo_mode(args: argparse.Namespace) -> int:
    """Zero-key, zero-network offline demo exercising the real V2.0 RCA funnel on synthetic traces."""
    demo_path = args.demo_file
    if not demo_path.exists():
        print(f"ERROR: Demo fixture not found: {demo_path}", file=sys.stderr)
        return 1

    demo_data = json.loads(demo_path.read_text(encoding="utf-8"))
    profile_path = args.profile or DEFAULT_PROFILE_EXAMPLE_PATH
    profile = load_profile(profile_path)
    with args.taxonomy.open("r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    calibration_data = None
    if args.calibration_file:
        if not args.calibration_file.exists():
            print(f"ERROR: Calibration file not found: {args.calibration_file}", file=sys.stderr)
            return 1
        calibration_data = json.loads(args.calibration_file.read_text(encoding="utf-8"))

    all_roots = list(demo_data.get("roots") or [])
    subtrees: dict[str, list[dict[str, Any]]] = demo_data.get("subtrees") or {}
    demo_verdicts: dict[str, dict[str, Any]] = demo_data.get("demo_judge_verdicts") or {}
    demo_verifier_verdicts: dict[str, dict[str, Any]] = demo_data.get("demo_verifier_verdicts") or {}
    demo_limit = args.limit if args.limit != 40 else 24

    t0 = time.time()
    print(f"[1/4] [DEMO] Scanning {len(all_roots)} bundled synthetic roots (zero API keys, limit={demo_limit})...")
    roots, sampling_stats, window_overview = sample_high_value_roots(
        all_roots,
        limit=demo_limit,
        latency_threshold=args.latency_threshold,
        include_synthetic=args.include_synthetic,
        profile=profile,
        baseline_reserve_ratio=args.baseline_reserve_ratio,
    )
    print(
        f"      Scanned {window_overview['total_roots']} roots (real={window_overview['real_user_total']}, "
        f"synthetic={window_overview['synthetic_total']}, span={window_overview['real_earliest']}~{window_overview['real_latest']})"
    )

    print(f"[2/4] [DEMO] Building trace digests for {len(roots)} sampled high-value traces...")
    digests: list[dict[str, Any]] = []
    for r in roots:
        tid = r["traceId"]
        obs = [r] + list(subtrees.get(tid) or [])
        digests.append(build_trace_digest(r, obs, profile=profile))
    digests.sort(key=lambda d: d.get("start_time") or "", reverse=True)
    digests_by_id = {d["trace_id"]: d for d in digests}

    print("[3/4] [DEMO] Running real Layer 1 deterministic rules + bundled Layer 2 semantic verdicts...")
    results: list[dict[str, Any]] = []
    for d in digests:
        l1 = run_layer1_rules(d, latency_threshold=args.latency_threshold, profile=profile)
        l2 = None
        audit = None
        if not args.skip_judge:
            s1_v = demo_verdicts.get(d["trace_id"])
            if s1_v is not None and demo_verifier_verdicts:
                s2_v = demo_verifier_verdicts.get(d["trace_id"])
                s1_iss = bool(s1_v.get("has_issue"))
                s1_cat = s1_v.get("primary_category") or ("OK" if not s1_iss else "UNKNOWN_NEW_FAILURE")
                if s2_v is not None:
                    s2_iss = bool(s2_v.get("has_issue"))
                    s2_cat = s2_v.get("primary_category") or ("OK" if not s2_iss else "UNKNOWN_NEW_FAILURE")
                    outcome = (
                        "stage2_confirmed" if (s1_iss and s2_iss) else
                        "stage2_overturned_fp" if (s1_iss and not s2_iss) else
                        "stage2_caught_gray_fn" if (not s1_iss and s2_iss) else "stage2_confirmed_ok"
                    )
                    audit = {
                        "mode": "two_stage",
                        "stage1_model": "gpt-4o-mini (demo)",
                        "stage2_model": "claude-sonnet-4-5 (demo)",
                        "stage1_family": "openai",
                        "stage2_family": "anthropic",
                        "same_family_warning": False,
                        "stage1_has_issue": s1_iss,
                        "stage1_primary": s1_cat,
                        "stage1_confidence": s1_v.get("confidence", 0.85),
                        "escalated": True,
                        "escalation_reason": "stage1_flagged_issue" if s1_iss else "gray_zone_confidence",
                        "stage2_has_issue": s2_iss,
                        "stage2_primary": s2_cat,
                        "stage2_confidence": s2_v.get("confidence", 0.95),
                        "disagreement": (s1_iss != s2_iss) or (s1_iss and s2_iss and s1_cat != s2_cat),
                        "outcome": outcome,
                    }
                    l2 = s2_v
                else:
                    audit = {
                        "mode": "two_stage",
                        "stage1_model": "gpt-4o-mini (demo)",
                        "stage2_model": "claude-sonnet-4-5 (demo)",
                        "stage1_family": "openai",
                        "stage2_family": "anthropic",
                        "same_family_warning": False,
                        "stage1_has_issue": s1_iss,
                        "stage1_primary": s1_cat,
                        "stage1_confidence": s1_v.get("confidence", 0.92),
                        "escalated": False,
                        "escalation_reason": "",
                        "stage2_has_issue": None,
                        "stage2_primary": "",
                        "stage2_confidence": None,
                        "disagreement": False,
                        "outcome": "stage1_pass",
                    }
                    l2 = s1_v
            else:
                l2 = s1_v
        results.append(merge_attribution(d, l1, l2, cascade_audit=audit))

    today_str = datetime.now().strftime("%Y-%m-%d")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.report_prefix or "demo-trace-rca"
    html_path = args.out_dir / f"{prefix}.html"
    json_path = args.out_dir / f"{prefix}.json"

    meta = {
        "script_version": SCRIPT_VERSION,
        "sampling_strategy": "stratified_high_value_v2_reserved_baseline",
        "report_title": "agent-trace-rca · 离线全链路演示报告（Synthetic Demo）",
        "report_date": today_str,
        "env": demo_data.get("env") or "production-demo",
        "hours": int(demo_data.get("hours") or 24),
        "since_iso": "demo-24h-window",
        "judge_model": "SKIP" if args.skip_judge else "demo-judge-replay (0-cost)",
        "stage1_model": "SKIP" if args.skip_judge else "gpt-4o-mini (demo)",
        "verifier_model": "claude-sonnet-4-5 (demo)" if (demo_verifier_verdicts and not args.skip_judge) else "",
        "reasoning_effort": "low",
        "taxonomy_version": taxonomy.get("version", "v1.5"),
        "trace_ui_url_template": "",
        "session_ui_url_template": "",
    }

    cat_map = {c["id"]: c["name"] for c in taxonomy["categories"]}
    allowed_targets = _allowed_remediation_targets(taxonomy)
    issues = [r for r in results if r["has_issue"]]
    demo_axial_skip = ""
    if args.axial_cluster:
        demo_axial_skip = "offline --demo mode has no live LLM judge"
        print(f"      WARN --axial-cluster skipped ({demo_axial_skip}); using deterministic clustering.", file=sys.stderr)
    cluster_analysis = build_cluster_analysis(
        issues,
        cat_map,
        profile=profile,
        axial_reducer=None,
        min_cluster_size=args.min_cluster_size,
        allowed_targets=allowed_targets,
        axial_requested=args.axial_cluster,
        axial_skip_reason=demo_axial_skip,
    )
    clusters = cluster_analysis["clusters"]
    outliers = cluster_analysis["outliers"]

    sampling_buckets: list[dict[str, Any]] = []
    for b_id in ("T0_EXPLICIT_ISSUE", "T1_USER_CHAT", "T2_COMPLEX_OR_SPECIAL", "T3_PAGE_BASELINE", "T4_SYNTHETIC_CHECK"):
        st = sampling_stats[b_id]
        b_res = [r for r in results if r.get("sampling_bucket") == b_id]
        b_iss = [r for r in b_res if r["has_issue"]]
        sevs = Counter(r["severity"] for r in b_iss)
        sev_summary = " / ".join(f"{k}×{sevs[k]}" for k in ("P0", "P1", "P2") if sevs.get(k)) if b_iss else ""
        sampling_buckets.append({
            "bucket": b_id,
            "pool": st["pool"],
            "sampled": st["sampled"],
            "issues": len(b_iss),
            "issue_rate_pct": round(len(b_iss) / len(b_res) * 100, 1) if b_res else 0.0,
            "severity_summary": sev_summary,
        })

    weighted_estimate = compute_weighted_global_estimate(sampling_buckets)
    cascade_summary = summarize_cascade_audits(results)
    calibration_estimate = None
    if calibration_data is not None:
        cur_demo_mode = "layer1_only" if args.skip_judge else ("two_stage_cascade" if meta["verifier_model"] else "single_judge")
        calibration_estimate = calibrate_issue_rate(
            raw_rate_pct=weighted_estimate["weighted_issue_rate_pct"],
            calibration_data=calibration_data,
            current_judge_model=meta["stage1_model"],
            current_verifier_model=meta["verifier_model"],
            current_taxonomy_version=meta["taxonomy_version"],
            current_mode=cur_demo_mode,
            max_age_days=args.calibration_max_age_days,
        )

    summary = {
        "total": len(results),
        "issues": len(issues),
        "issue_rate_pct": round(len(issues) / len(results) * 100, 1) if results else 0.0,
        "weighted_issue_rate_pct": weighted_estimate["weighted_issue_rate_pct"],
        "calibrated_issue_rate_pct": (
            calibration_estimate["calibrated_rate_pct"]
            if calibration_estimate and calibration_estimate.get("status") == "ok"
            else None
        ),
    }

    html_path.write_text(
        render_html_report(
            results,
            taxonomy,
            meta,
            window_overview=window_overview,
            sampling_buckets=sampling_buckets,
            profile=profile,
            weighted_estimate=weighted_estimate,
            calibration_estimate=calibration_estimate,
            cascade_summary=cascade_summary,
            cluster_analysis=cluster_analysis,
        ),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            {
                "meta": meta,
                "window_overview": window_overview,
                "sampling_buckets": sampling_buckets,
                "weighted_estimate": weighted_estimate,
                "calibration_estimate": calibration_estimate,
                "cascade_summary": cascade_summary,
                "summary": summary,
                "clusters": clusters,
                "outliers": outliers,
                "cluster_analysis": cluster_analysis,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.export_golden_drafts:
        draft_pack = build_golden_draft_pack(results, digests_by_id, max_cases=args.golden_drafts_limit)
        args.export_golden_drafts.parent.mkdir(parents=True, exist_ok=True)
        args.export_golden_drafts.write_text(json.dumps(draft_pack, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [DEMO] Golden drafts exported: {args.export_golden_drafts} ({draft_pack['stats']})")

    cats = Counter(r["primary_category"] for r in issues)
    print(f"\n[4/4] [DEMO] Reports generated in {time.time()-t0:.2f}s ({SCRIPT_VERSION}):")
    print(f"  HTML: {html_path}")
    print(f"  JSON: {json_path}")
    print(
        f"  Full-window overview: real={window_overview['real_user_total']} "
        f"(explicit={window_overview['real_user_explicit_issues']}/{window_overview['real_user_explicit_rate_pct']}%) | "
        f"weighted_issue_rate={weighted_estimate['weighted_issue_rate_pct']}% (coverage={weighted_estimate['coverage_pct']}%)"
    )
    if calibration_estimate:
        if calibration_estimate.get("status") == "ok":
            print(
                f"  Calibrated true rate: {calibration_estimate['calibrated_rate_pct']}% "
                f"(raw={calibration_estimate['raw_rate_pct']}%, stale={calibration_estimate['is_stale']})"
            )
            if calibration_estimate.get("drift_warnings"):
                print(f"  WARN Calibration drift: {'; '.join(calibration_estimate['drift_warnings'])}", file=sys.stderr)
        else:
            print(f"  WARN Calibration not applied: {calibration_estimate.get('reason', 'uncalibratable')}", file=sys.stderr)
    if cascade_summary:
        print(
            f"  Cascade funnel: escalated={cascade_summary['escalated']}/{cascade_summary['stage1_total']} | "
            f"overturned_fp={cascade_summary['overturned_fp']} | caught_gray_fn={cascade_summary['caught_gray_fn']} | "
            f"disagreements={cascade_summary['disagreements']} | error_fallback={cascade_summary['error_fallback']}"
        )
    print(
        "  Buckets: "
        + " | ".join(
            f"{BUCKET_META[b['bucket']]['short']} {b['issues']}/{b['sampled']}({b['issue_rate_pct']}%)"
            for b in sampling_buckets if b["sampled"] > 0
        )
    )
    print(f"  Total sampled: {len(results)} | Issues: {len(issues)} | Healthy: {len(results)-len(issues)}")
    print(f"  Categories: {dict(cats)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
