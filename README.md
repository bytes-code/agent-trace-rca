# agent-trace-rca

**Catch AI Agent failures that return `HTTP 200 OK` — before your users churn.**

Zero-dependency, production-grade **Root Cause Attribution (RCA)** & **Anti-Bias Evaluation** engine for **Langfuse v4** traces (Python 3.10+ standard library only).

[English](README.md) | [简体中文](README.zh-CN.md)

---

![agent-trace-rca Overview Dashboard](docs/assets/demo-overview.png)

## Why `agent-trace-rca`?

Standard APM says your AI Agent is **99.9% green (`HTTP 200 OK`)** while users are silently hit by:
- Refund / metric hallucinations that contradict tool outputs
- Wrong tool arguments (e.g., querying `2026-12` when the user asked for *last month*)
- Duplicate identical tool loops burning latency and tokens
- Sycophancy flipping real account entitlements under user pushback

Yet naive LLM-as-a-Judge scripts fail in production for 3 predictable reasons:

| Pain Point | Naive "Latest N + Send All to GPT" | `agent-trace-rca` 4-Layer Funnel |
| :--- | :--- | :--- |
| **Sampling Bias** | Grabs latest 40 traces -> misses overnight chats, gets flooded by 1 user refreshing or synthetic healthchecks | **Layer 0 (0 Token)**: Paginates full window for unbiased KPIs, isolates synthetic probes (`T4`), stratifies budget across `T0 -> T1 -> T2 -> T3` |
| **Cost & Noise** | Pays LLM tokens to detect timeouts, empty outputs, duplicate tool loops, or regex-able defects | **Layer 1 (0 Token)**: Deterministic code rules + zero-code declarative Profile regex rules catch hard & repetitive bugs with 100% stability |
| **Prompt Drift / Regressions** | Tweaking judge prompts fixes today's false positive while silently breaking last week's P0 detection | **Golden Calibration Gate (`golden_eval.py`)**: Offline replay quantifies **TPR** (recall) & **TNR** (anti-false-positive) before shipping changes |
| **Deployment Friction** | Heavy SDK/framework lock-in and hardcoded business logic | **Zero external dependencies** (Python 3.10+ stdlib) + `--profile` / `--taxonomy` cleanly separate private business rules from the generic engine |

---

## 60-Second Zero-Key Demo (No Langfuse or OpenAI Key Needed)

Experience the full 4-layer RCA funnel and interactive HTML report locally in **under 3 seconds**:

```bash
git clone https://github.com/bytes-code/agent-trace-rca.git
cd agent-trace-rca
python3 trace_rca.py --demo
# Open reports/demo-trace-rca.html in your browser
```

### What It Catches (Example: Silent `HTTP 200 OK` Refund Hallucination)

Every flagged trace pinpoints the **first failing span**, **causal chain**, **remediation target** (`system_prompt` / `tool_schema` / `backend_code` / `client_ux`), and embeds the full conversation & tool I/O replay:

![Silent P0 Refund Hallucination Trace Replay](docs/assets/demo-trace-replay.png)

---

## Four-Layer Architecture (`V2.0`)

```mermaid
flowchart TD
    A["Layer 0: Full-Window Scan & Protected Stratified Sampling (0 Token)<br/>Unbiased KPIs + Synthetic isolation (T4) + 20% baseline reserve against T0 spikes<br/>T0 Explicit Issues -> T1 Active User Chats -> T2 Complex Paths -> T3 Baseline"] --> B["Layer 1: Deterministic Hard Rules (0 Token, 100% Stable)<br/>Timeouts / tiered cancels / tool errors / empty or duplicate output / duplicate identical tool calls / high latency<br/>+ Declarative Profile Regex Rules"]
    B --> C["Layer 2: Single or Two-Stage Cross-Family Cascade Judge<br/>Cheap Stage-1 screener -> Independent Stage-2 flagship verifier on flagged / low-confidence traces<br/>Pinpoints first_failure_span + causal_chain + remediation_target"]
    C --> D["Layer 3: Weighted + Rogan-Gladen Calibrated Reports<br/>Population-weighted issue rate / Drift warnings / One-click redacted golden draft export"]
    E["Golden Calibration Gate (golden_eval.py)<br/>Rejects unreviewed drafts -> Quantifies TPR/TNR & exports calibration.json"] -. Calibration & Regression Gate .-> D
```

---

## Run on Your Own Langfuse v4 Production Traces

### 1. Configure read-only credentials

```bash
cp .env.example .env
# Fill in LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and OPENAI_API_KEY
```

### 2. Run automated RCA

```bash
# Scan last 24h and sample up to 40 highest-value traces
python3 trace_rca.py --env production --hours 24 --limit 40

# Mount your private business Profile & Taxonomy (zero code edits to the engine)
python3 trace_rca.py \
  --env production \
  --profile /path/to/my_project_profile.json \
  --taxonomy /path/to/my_taxonomy.json \
  --out-dir /path/to/reports \
  --hours 24 --limit 40

# Layer 1 deterministic rules only (0 Token cost)
python3 trace_rca.py --env production --skip-judge

# V2.0 Production Cascade: protected baseline + cross-family Stage-2 verifier + calibration + golden drafts
python3 trace_rca.py --env production --hours 24 --limit 60 \
  --baseline-reserve-ratio 0.2 \
  --judge-model gpt-4o-mini \
  --verifier-model claude-sonnet-4-5 \
  --calibration-file reports/calibration.json \
  --export-golden-drafts reports/golden-drafts.json
```

### 3. Run Golden Calibration Gate & Unit Tests

```bash
# Offline unit tests (0 Token)
python3 -m unittest test_trace_rca.py -v

# Golden Calibration Gate & export calibration.json (--layer1-only for 0-token CI)
python3 golden_eval.py \
  --golden golden_cases.example.json \
  --profile profile.example.json \
  --save-calibration reports/calibration.json \
  --layer1-only
```

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `trace_rca.py` | Generic 4-layer RCA engine (`V1.5`): full-window scan, stratified sampling, Layer 1 rules, LLM judge, HTML/JSON reports, and `--demo` mode |
| `golden_eval.py` | Offline Golden Calibration Gate reporting **TPR** (recall) and **TNR** (specificity) |
| `demo_traces.example.json` | 100% synthetic multi-bucket production-like trace dataset powering `--demo` |
| `taxonomy.example.json` | Configurable 9-category AI Agent Error Taxonomy (`v1.5`) |
| `profile.example.json` | Declarative business Profile template (root names, synthetic filters, regex rules, clustering rules) |
| `golden_cases.example.json` | Synthetic golden test cases example |
| `test_trace_rca.py` | Offline unit test suite |
| `docs/evolution_log.md` | Architecture evolution log & design decisions |

---

## License

MIT
