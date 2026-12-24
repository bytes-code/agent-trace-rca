# agent-trace-rca

基于 **Langfuse v4** 的轻量级 **AI Agent 自动化轨迹评测与根因归因（Root Cause Attribution, RCA）** 工具。

只聚焦一件事：**把线上「看似 HTTP 200 OK 的静默失败」从海量 Trace 里自动揪出来，精准定位到首个出错节点（Span）、因果链与修复落点。**

## 为什么做这个工具？

传统监控只看报错率与耗时，但 AI Agent 90% 的线上问题是 **静默失败（Silent Failure）**——接口返回成功、工具正常返回，但模型调错了参数、产生了数据幻觉、空触发了 Skill 或被用户反问带偏。

本项目采用业界通用的 **三层漏斗归因架构**，零外部依赖（仅使用 Python 3.10+ 标准库）：

```mermaid
flowchart TD
    A["Langfuse v4 (/api/public/v2/observations)"] --> B["完整 Span 树还原<br/>(保留多轮历史 + 工具全量 I/O + 最终输出)"]
    B --> C["Layer 1: 确定性代码规则 (0 Token 成本)<br/>超时 / 分级取消 / 工具报错 / 重复输出 / 重复调用 / 慢请求"]
    C --> D["Layer 2: 轨迹级 RCA 裁判 (LLM-as-a-Judge)<br/>基于可配置 Error Taxonomy JSON 定位首个故障 Span + 因果链 + 修复落点"]
    D --> E["Layer 3: 可视化 HTML 报告 + 结构化 JSON<br/>含完整对话与工具现场回放、OB/Langfuse 直达链接、全量筛选表"]
```

## 核心特性

* **零外部依赖**：纯 Python 3 标准库实现，开箱即用，极易嵌入 CI/CD 或每日定时巡检任务。
* **完整轨迹上下文还原**：自动兼容标准 OpenAI `messages.content` 与 OpenTelemetry GenAI `messages.parts[].content` 格式，完整保留多轮历史与工具入参/出参，避免截断导致的假阳性误报。
* **配置驱动的 Error Taxonomy**：所有错误分类与业务规则均定义在 JSON 文件（`taxonomy.example.json`）中，发现新死法只需更新 JSON，无需改代码。
* **分级取消过滤**：区分用户快速切走（`<2s` 忽略）与真实等待流失（`2s~3s` P2，`>=3s` P1），减少噪音告警。
* **高可读性 HTML 归因报告**：顶部一句话结论 + KPI 卡片 + 分类分布条形图 + 逐条异常诊断卡片（带前序历史对话、工具 I/O 折叠框、修复建议与一键跳转 Trace/Session）+ 全量抽检筛选表。

## 快速开始

### 1. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的只读 Langfuse v4 凭据与 OpenAI-compatible 裁判模型 Key：

```bash
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...

OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_JUDGE_MODEL=gpt-4o-mini

# 可选：自定义点击跳转链接模板
# TRACE_UI_URL_TEMPLATE=https://your-ui.example.com/traces/{trace_id}/{root_id}
# SESSION_UI_URL_TEMPLATE=https://your-ui.example.com/sessions?session_id={session_id}
```

### 2. 运行自动归因

```bash
# 抽检近 24 小时 production 环境最多 30 条轨迹
python3 trace_rca.py --env production --hours 24 --limit 30

# 按指定根 Span 名称过滤（例如只查对话入口）
python3 trace_rca.py --env production --root-name "agent.ChatService/StreamChat" --hours 24 --limit 40

# 仅运行 Layer 1 确定性规则（0 Token 成本）
python3 trace_rca.py --env production --skip-judge
```

运行完成后会在 `reports/` 目录下生成：
* `YYYY-MM-DD-trace-rca.html`：可视化归因巡检报告
* `YYYY-MM-DD-trace-rca.json`：结构化明细（便于下游看板或飞书/Slack 日报消费）

## 自定义你的 Error Taxonomy

推荐遵循 **Open Coding → Axial Coding** 迭代飞轮：
1. 复制 `taxonomy.example.json` 为 `taxonomy.json`；
2. 人工抽查 30~50 条真实业务 Trace，把高频失败模式与业务口径写进 `categories` 和 `domain_rules`；
3. 运行 `python3 trace_rca.py --taxonomy taxonomy.json`；
4. 定期复核报告中命中 `UNKNOWN_NEW_FAILURE` 或误报的样本，持续更新 `taxonomy.json`。

## 运行测试

```bash
python3 -m unittest test_trace_rca.py -v
```

## License

MIT
