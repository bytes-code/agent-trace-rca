# agent-trace-rca 通用归因引擎演进日志

> 本日志记录通用 AI Agent Trace 自动化归因引擎（`github.com/bytes-code/agent-trace-rca`）自身的架构演进与核心能力迭代。  
> **核心原则**：本仓库保持 100% 业务无关、零外部依赖、零私有业务数据；具体业务项目的口径、脱敏考卷与日常报告通过 `--profile` / `--taxonomy` / `--golden` 外部挂载，实现「通用引擎持续进化 + 多业务实战反哺」。

---

## 演进记录

### 2026-12-31 · V1.5.2（分层抽样预算硬守门 + 先推理后定罪裁判 + 测试流量中缀识别）
- **核心引擎局部修复（100% 业务无关、配置驱动）**：
  1. **修复 Layer 0 T2 分桶预算超支缺陷**：`sample_high_value_roots()` 中 T2 配额增加 `rem` 硬上限截断（`min(len(pool_t2), rem, max(4, rem // 2))`），杜绝 T0/T1 用满配额后仍多抽 4 条超出 `--limit` 预算的问题；
  2. **修复 Layer 2 裁判「先定罪后推理自打脸」缺陷**：将裁判输出 JSON Schema 升级为 **Reasoning-First**（先输出 `reasoning` 逐项核对证据，再输出 `has_issue` / 分类结论），并在 `merge_attribution()` 增加纯结构化的自矛盾守卫（仅当 `has_issue=true` 但 `remediation_target="none"` 且 `actionable_fix` 为空时过滤，并写入可观测字段 `judge_dropped_reason="self_contradictory"`，同时透传 `judge_reasoning` 供审计）；
  3. **增强测试/巡检流量隔离能力（含向后兼容行为变更说明）**：`classify_traffic_type()` 新增 `synthetic_substrings` 配置与 `list[str]` 类型校验。**行为变更**：当 Profile 未配置 `synthetic_substrings` 时，默认启用低误杀中缀集合（`-smoke`/`_smoke`/`-canary`/`_canary`/`smoketest`/`healthcheck`）；若需保留旧版纯精确/前缀行为，可在 Profile 中显式设置 `"synthetic_substrings": []` 覆盖默认值。同步更新 `profile.example.json`。
- **可复现验证**：新增 4 项单元测试（预算防超支、中缀识别与关闭/类型校验、结构化自矛盾过滤与审计字段、Reasoning-First 兼容与报告渲染），仓库内 `python3 -m unittest test_trace_rca.py -v` 全部 **12 项单元测试（0.004s）** 含离线 `--demo` 端到端与 `golden_cases.example.json`（2/2）校准门禁 100% 通过。

### 2026-12-30 · V1.5.1（零密钥 `--demo` 一键体验模式 + 高清报告视觉展示 + 双语高转化主页）
- **体验与传播升级**：
  1. 新增 `python3 trace_rca.py --demo` 离线一键演示模式与 `demo_traces.example.json`（42 条 100% 脱敏合成多桶轨迹，覆盖 T0 显性异常、T1 静默退款幻觉/跨月工具参数错、T2 逢迎矛盾、T3 常规基线去重与 T4 巡检流量隔离），无需任何 Langfuse/OpenAI Key 即可 3 秒跑通真实四层漏斗并输出交互式 HTML/JSON 报告；
  2. 新增 `docs/assets/demo-overview.png` 与 `docs/assets/demo-trace-replay.png` 两张真实渲染的高清报告效果图；
  3. 升级为英文主版 `README.md` + 中文版 `README.zh-CN.md` 双语门面，首屏即展示核心效果图、60 秒零密钥体验命令与「传统抽样 vs 四层防抽偏漏斗」对比表。
- **验证**：新增 `test_demo_mode_offline_end_to_end` 单测，全量 8 项单元测试、黄金考卷校准门禁、真实 `--demo` 运行与全仓隐私零泄露扫描均 100% 通过。

### 2026-12-30 · V1.5（通用内核与业务配置彻底解耦 + 五档高价值分层抽样 + 黄金校准门禁）
- **核心架构升级**：
  1. **Layer 0 翻页全量体检 + 五档高价值分层抽样（0 Token）**：
     - `LangfuseClient.fetch_all_root_observations()` 支持多根名与 cursor 翻页拉全时间窗口内全部根 Trace，解决硬截最新 N 条导致的“漏夜间对话、被单用户刷页/探活占坑”问题；
     - `sample_high_value_roots()` 先产出无偏全量大盘 `window_overview`，自动剥离 `T4` 巡检探活流量，按 `T0 显性出事(100%) → T1 真实主动对话(优先100%, 上限50%) → T2 复杂/特色路径 → T3 (用户,入口)去重+4时段均匀基线` 分配 AI 裁判预算。
  2. **配置驱动解耦（`--profile`）**：
     - 新增声明式业务 Profile 机制，支持零代码配置 `root_names`、`synthetic_users/prefixes`、`context_preview_prefixes`、`domain_rules`、`output_regex_rules`（将高频确定性检测零成本前移到 Layer 1）以及 `cluster_rules`；
     - 新增 `profile.example.json`、`golden_cases.example.json`（100% 合成脱敏示例）。
  3. **防重报去重与防抽偏可视化**：
     - Layer 2 裁判 Prompt 与 `merge_attribution` 双重禁止重复把 Layer 1 已捕获的高延迟/确定性硬规则再次上报为 `UNKNOWN_NEW_FAILURE` 或重复项；
     - HTML 报告新增「高价值分层抽样漏斗与各桶独立异常率」「巡检流量独立体检栏」「共性根因聚类表」「预加载上下文摘录」与按桶一键筛选。
  4. **通用黄金考卷校准门禁（`golden_eval.py`）**：
     - 支持 `--layer1-only`（0 Token 秒跑）与全链路真裁判离线重放，量化输出 **TPR（防漏报）** 与 **TNR（防误报）**，任何规则/Prompt 修改必须通过门禁。
- **验证**：`python3 -m unittest test_trace_rca.py -v` 全量通过；合成考卷与首个实战业务 Profile（10 题黄金考卷）全链路 100% 通过。

### 2026-12-24 · V1.0（初始开源版本 `8349d60`）
- 建立零依赖 Python 标准库三层漏斗初版（Langfuse v4 只读拉取 + Layer 1 确定性代码规则 + Layer 2 单 AI 轨迹裁判 + HTML/JSON 报告）。
