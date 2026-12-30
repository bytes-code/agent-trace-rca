# agent-trace-rca

基于 **Langfuse v4** 的通用 AI Agent 自动化轨迹评测与根因归因（Root Cause Attribution, RCA）引擎（当前版本：**V1.5**）。

**核心目标**：面向任意 AI Agent 项目，把线上「看似 HTTP 200 OK 的静默失败」从海量 Trace 中高价值抽样、自动揪出、精准定位到首个出错节点（Span）、因果链与修复落点，并通过**黄金考卷校准门禁（TPR / TNR）**保证归因系统自身越迭代越准。

---

## 一、四层漏斗架构（V1.5，零外部依赖，Python 3.10+ 标准库）

```mermaid
flowchart TD
    A["Layer 0: Langfuse v4 翻页全量体检 + 五档高价值分层抽样 (0 Token)<br/>无偏全量大盘 + 剥离巡检流量(T4)<br/>T0显性出事(100%) → T1主动对话(优先100%) → T2复杂路径 → T3去重分时段基线"] --> B["Layer 1: 确定性代码硬规则 (0 Token, 100% 稳定)<br/>超时 / 分级取消 / 工具报错 / 空或重复输出 / 同参重复调工具 / 高延迟<br/>+ Profile 声明式业务正则硬规则"]
    B --> C["Layer 2: 单 AI 轨迹级 RCA 裁判 (1 Trace = 1 Call)<br/>加载可配置 Taxonomy + Domain Rules<br/>定位 first_failure_span + causal_chain + remediation_target<br/>内置防重复上报 Layer 1 兜底"]
    C --> D["Layer 3: 防抽偏分桶报告 + 共性根因聚类<br/>HTML(全量无偏大盘 / 分桶独立异常率漏斗 / 巡检体检栏 / 根因聚类 / 完整回放) + JSON"]
    E["Golden Calibration Gate (golden_eval.py)<br/>离线脱敏考卷重放 → 量化 TPR(防漏报) / TNR(防误报) 门禁"] -. 每次改规则/Prompt必跑 .-> B
```

---

## 二、核心设计特性（通用内核与业务配置彻底解耦）

- **零外部依赖**：纯 Python 3.10+ 标准库，易于集成到任意定时巡检或 CI/CD。
- **高价值分层抽样 + 防抽偏双层口径**：
  - 彻底告别「按时间倒序硬截最新 N 条」（漏夜间对话、被单用户刷页和测试探活占坑）；
  - 先用 0 Token 翻页扫全整个时间窗口产出无偏大盘，再把有限 AI 裁判预算 100% 留给高价值真实用户轨迹，并在报告里分桶呈现各桶独立异常率。
- **配置驱动的通用内核（`--profile` + `--taxonomy`）**：
  - 业务私有域名、根 Trace 名称、合成探活账号识别、业务口径卡（`domain_rules`）、确定性正则硬规则（`output_regex_rules`）、共性聚类规则（`cluster_rules`）全部放在独立 JSON Profile 中；
  - 接入新 AI Agent 项目无需改核心代码，新增一个私有 Profile 即可运行。
- **黄金考卷校准门禁（`golden_eval.py`）**：
  - 每次修改规则、分类表或裁判 Prompt 后离线重放考卷，量化校验 **TPR（正例检出率 / 防漏报）** 与 **TNR（负例通过率 / 防误报）**，防止「修好今天误报、反弹历史误报」。

---

## 三、快速开始

### 1. 配置环境变量
```bash
cp .env.example .env
```
填入只读 `LANGFUSE_BASE_URL` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 与 `OPENAI_API_KEY`。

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
```

### 3. 运行黄金考卷校准门禁 & 单元测试
```bash
# 运行核心单元测试（纯离线，0 Token）
python3 -m unittest test_trace_rca.py -v

# 运行黄金考卷校准（--layer1-only 为 0 Token 秒跑；去掉参数则跑全链路真裁判）
python3 golden_eval.py --golden golden_cases.example.json --profile profile.example.json --layer1-only
```

---

## 四、文件清单

| 文件 | 作用 |
| --- | --- |
| `trace_rca.py` | 通用四层漏斗归因主引擎（V1.5：全量翻页 + 高价值分层抽样 + 声明式硬规则 + 裁判 + 聚类报告） |
| `golden_eval.py` | 通用黄金考卷离线校准门禁（输出 TPR / TNR） |
| `taxonomy.example.json` | 通用 AI Agent 9 类错误分类考纲示例（v1.5） |
| `profile.example.json` | 业务 Profile 声明式配置示例（零业务隐私） |
| `golden_cases.example.json` | 100% 合成脱敏黄金考卷示例 |
| `test_trace_rca.py` | 通用内核离线单元测试套件 |
| `docs/evolution_log.md` | 通用归因引擎演进日志与架构决策记录 |

---

## License

MIT
