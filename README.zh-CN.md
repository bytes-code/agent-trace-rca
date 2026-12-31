# agent-trace-rca

**专门抓出 AI Agent 线上「表面 HTTP 200 OK、暗地静默翻车」的零依赖自动化归因引擎。**

基于 **Langfuse v4** 的通用 AI Agent 自动化轨迹评测与根因归因（Root Cause Attribution, RCA）工具——纯 Python 3.10+ 标准库实现，零外部依赖，内置**防抽偏五档分层抽样**与**黄金考卷校准门禁（TPR / TNR）**。

[English](README.md) | [简体中文](README.zh-CN.md)

---

![agent-trace-rca 全量无偏大盘与五档分层抽样漏斗](docs/assets/demo-overview.png)

## 为什么需要 `agent-trace-rca`？

传统监控显示接口 **99.9% 绿灯（HTTP 200 OK）**，但真实用户却在静默踩坑：
- 工具明明返回了可退金额 `$84.50`，模型回复却承诺全额退 `$129.00`（数据幻觉）
- 用户问“上个月账单”，工具入参传成当月导致误报“费用为 `$0`”（参数口径错）
- 同一轮对话用完全相同的参数重复调工具，把响应拖成高延迟
- 被用户一句反问带偏，推翻工具真实权益盲目道歉（逢迎矛盾）

而常规的「拉最新 N 条全丢给大模型当裁判」脚本，在线上很快会撞上 3 个死穴：

| 痛点 | 传统「截最新 N 条 + 全量 AI 裁判」 | `agent-trace-rca` 四层防抽偏漏斗 |
| :--- | :--- | :--- |
| **抽样严重失真** | 硬截最新 40 条 → 漏夜间真实对话，被单用户刷页或巡检探活占满配额 | **Layer 0（0 Token）**：翻页扫全时间窗口出无偏大盘，自动剥离巡检流量（`T4`），按 `T0 → T1 → T2 → T3` 分配高价值配额 |
| **算力浪费与噪音** | 花昂贵 Token 让大模型查超时、空输出、重复调工具、可正则命中的硬缺陷 | **Layer 1（0 Token）**：确定性代码硬规则 + 零代码 Profile 声明式正则，100% 稳定兜底 |
| **改完今天、反弹昨天** | 调一下裁判 Prompt 修好今天误报，结果把上周 P0 漏放了 | **黄金考卷门禁（`golden_eval.py`）**：离线脱敏考卷重放，量化校验 **TPR（防漏报）** 与 **TNR（防误报）** |
| **与业务紧耦合** | 业务规则硬编码进脚本，换个 Agent 项目就得重写 | **零外部依赖**（纯 Python 标准库）+ `--profile` / `--taxonomy` 外挂，通用内核与业务隐私彻底隔离 |

---

## 60 秒免密钥一键体验（无需 Langfuse / OpenAI Key）

不填任何密钥、不联网，3 秒直接在本地生成一份交互式演示报告：

```bash
git clone https://github.com/bytes-code/agent-trace-rca.git
cd agent-trace-rca
python3 trace_rca.py --demo
# 在浏览器打开 reports/demo-trace-rca.html 即可体验
```

### 真实捕获效果示例（静默 P0 退款金额幻觉 + 完整现场回放）

每条异常轨迹自动定位**首个故障节点（Span）**、**因果链**、**明确修复落点**（`system_prompt` / `tool_schema` / `backend_code` / `client_ux`），并直接嵌入上下文与工具入参/返回原文：

![静默 P0 数据幻觉根因定位与工具回放](docs/assets/demo-trace-replay.png)

---

## 四层漏斗架构（V2.0）

```mermaid
flowchart TD
    A["Layer 0: Langfuse v4 全量体检 + 保底分层抽样 (0 Token)<br/>无偏全量大盘 + 剥离巡检流量(T4) + 默认 20% 基线保底防挤占<br/>T0显性出事 → T1主动对话 → T2复杂路径 → T3去重分时段基线"] --> B["Layer 1: 确定性代码硬规则 (0 Token, 100% 稳定)<br/>超时 / 分级取消 / 工具报错 / 空或重复输出 / 同参重复调工具 / 高延迟<br/>+ Profile 声明式业务正则硬规则"]
    B --> C["Layer 2: 单级或双级跨家族裁判漏斗<br/>便宜初筛 → 仅把疑似异常/低置信灰区送给跨家族旗舰盲审复核<br/>定位 first_failure_span + causal_chain + remediation_target"]
    C --> D["Layer 3: 加权还原 + Rogan-Gladen 去皮校准报告<br/>分桶加权真实异常率 / 校准漂移提醒 / 一键导出脱敏金标草稿"]
    E["Golden Calibration Gate (golden_eval.py)<br/>拒绝未人工终裁草稿 → 量化 TPR/TNR 并导出 calibration.json"] -. 校准参数 & 回归门禁 .-> D
```

---

## 接入你自己的 Langfuse v4 线上环境

### 1. 配置只读密钥

```bash
cp .env.example .env
# 填入只读 LANGFUSE_BASE_URL / LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 与 OPENAI_API_KEY
```

### 2. 运行自动归因

```bash
# 使用通用默认配置跑近 24h 高价值分层抽样（最多 40 条）
python3 trace_rca.py --env production --hours 24 --limit 40

# 挂载自定义业务 Profile 与 Error Taxonomy（私有数据与通用内核彻底分离）
python3 trace_rca.py \
  --env production \
  --profile /path/to/my_project_profile.json \
  --taxonomy /path/to/my_taxonomy.json \
  --out-dir /path/to/reports \
  --hours 24 --limit 40

# 仅跑 Layer 1 硬规则（0 Token）
python3 trace_rca.py --env production --skip-judge

# V2.0 高阶用法：双级跨家族裁判 + Rogan-Gladen 校准 + 自动导出脱敏金标草稿
python3 trace_rca.py --env production --hours 24 --limit 60 \
  --baseline-reserve-ratio 0.2 \
  --judge-model gpt-4o-mini \
  --verifier-model claude-sonnet-4-5 \
  --calibration-file reports/calibration.json \
  --export-golden-drafts reports/golden-drafts.json
```

### 3. 运行黄金考卷校准门禁 & 单元测试

```bash
# 运行核心单元测试（纯离线，0 Token）
python3 -m unittest test_trace_rca.py -v

# 运行黄金考卷校准并导出校准参数（--layer1-only 为 0 Token 秒跑；去掉参数跑全链路真裁判）
python3 golden_eval.py \
  --golden golden_cases.example.json \
  --profile profile.example.json \
  --save-calibration reports/calibration.json \
  --layer1-only
```

---

## 文件清单

| 文件 | 作用 |
| :--- | :--- |
| `trace_rca.py` | 通用四层漏斗归因主引擎（V1.5：全量翻页 + 高价值分层抽样 + 声明式硬规则 + 裁判 + 聚类报告 + `--demo` 离线演示） |
| `golden_eval.py` | 通用黄金考卷离线校准门禁（输出 TPR / TNR） |
| `demo_traces.example.json` | 100% 脱敏合成多桶演示数据集（供 `--demo` 一键体验） |
| `taxonomy.example.json` | 通用 AI Agent 9 类错误分类考纲示例（v1.5） |
| `profile.example.json` | 业务 Profile 声明式配置示例（零业务隐私） |
| `golden_cases.example.json` | 100% 合成脱敏黄金考卷示例 |
| `test_trace_rca.py` | 通用内核离线单元测试套件 |
| `docs/evolution_log.md` | 通用归因引擎演进日志与架构决策记录 |

---

## License

MIT
