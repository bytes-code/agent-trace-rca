# agent-trace-rca 通用归因引擎演进日志

> 本日志记录通用 AI Agent Trace 自动化归因引擎（`github.com/bytes-code/agent-trace-rca`）自身的架构演进与核心能力迭代。  
> **核心原则**：本仓库保持 100% 业务无关、零外部依赖、零私有业务数据；具体业务项目的口径、脱敏考卷与日常报告通过 `--profile` / `--taxonomy` / `--golden` 外部挂载，实现「通用引擎持续进化 + 多业务实战反哺」。

---

## 演进记录

### 2027-01-01 · V2.1.1（大盘显性取消标签修正 + Profile 加载期提前校验）
- **核心引擎局部修复（100% 业务无关、零外部依赖）**：
  1. **修复全量大盘显性异常标签截断**：`sample_high_value_roots()` 聚合 `real_user_explicit_breakdown` 时，原逻辑对 `"等待 Xs 取消"` 简单按空格取首词导致报表输出 `"等待"`；现统一映射为语义清晰的 `"客户端取消"`，单条轨迹的详细原因文案保持不变；
  2. **Profile 加载期提前校验（Fail-Fast）**：新增 `validate_profile()` 并在 `load_profile()` 读入 JSON 时一次性校验顶层对象、`synthetic_*` / `root_names` / `domain_rules` 等字符串列表、`baseline_reserve_ratio` 合法区间（`[0.0, 0.8]`）以及 `output_regex_rules` 中每条正则表达式的可编译性，避免配置错误延迟到中途扫描才暴露；
  3. **修正文件头版本注释**：将 `trace_rca.py` 顶部 docstring 与 `SCRIPT_VERSION` 统一同步至 `V2.1.1`。
- **可复现验证**：新增 2 项单元测试（`test_explicit_breakdown_maps_cancel_label_cleanly`、`test_load_profile_validates_schema_eagerly`），全量 **29 项单元测试**（0.014s）含离线 `--demo` 端到端与示例黄金考卷（2/2）100% 通过。

### 2026-12-31 · V2.1.0（两级多标签问题簇 + 关键路径瓶颈归因 + 独立用户数排序 + 孤例隔离 + 可选轻量轴向归约）
- **核心架构升级（100% 业务无关、零外部依赖，对标 Transluce Docent / Anthropic Clio / Braintrust / Hamel Axial Coding）**：
  1. **高延迟归因关键路径自耗时下钻**：`build_trace_digest()` 保留节点 `parent_id` 拓扑（同步纳入草稿匿名映射），`run_layer1_rules()` 的 `_pick_critical_path_bottleneck()` 优先沿父子关键路径下钻，仅在最慢子节点耗时超过父节点自耗时（兼容串行与并发子节点）时继续下钻，彻底避免“慢工具下面挂 0 秒 EVENT / 短子请求被误归到无关快节点”的陷阱；无 `parent_id` 时仅跳过 `AGENT`/`CHAIN`/`WORKFLOW`/`GRAPH` 外壳，兼容旧版 Langfuse `SPAN` 工具与 OpenInference `LLM`；
  2. **多标签入簇 + 病根/症状分层 + 独立用户数排序**：`build_cluster_analysis()` 展开每条轨迹的全部独立问题项入簇（高延迟不再遮蔽叠加的软病根，同轨迹同簇自动去重），新增 `issue_role`（`root_cause` vs `symptom`）与 `unique_user_count`（受影响独立用户数），按「严重度 → 病根优先于症状 → 真实独立用户数 → 真实条数 → 总条数」排序，防止单用户刷屏高延迟制造假大头；注：`build_root_cause_clusters()` 已同步切换为多标签展开，各簇条数之和可大于异常轨迹数；
  3. **共性问题簇 vs 偶发孤例物理拆分**：命中 `>= --min-cluster-size`（默认 2，且校验 `>= 1`）或 `P0` 故障归入 `clusters`，单次非 P0 异常隔离至 `outliers` 并在 HTML 报告独立折叠区展示；
  4. **显式开启的 1 次轻量轴向归约（`--axial-cluster`，默认关闭）**：对未命中预设规则的残余病根问题项（≥2 项时），仅在显式传 `--axial-cluster` 且有可用裁判时发 1 次精简 LLM 调用（发送前先做正则脱敏再截断，不发送完整原始对话，但诊断摘要仍可能包含对话内容的自然语言转述）；当传了 `--axial-cluster` 但无可用裁判（`--skip-judge`/`--demo`/缺 Key）时显式记录 `status="skipped"` 与 `error` 原因并在 `stderr` 打 `WARN`；`remediation_target` 白名单动态合并 `taxonomy` 声明值且不静默篡改自定义落点；不原地修改条目、严格按 `item_id` 回绑、漏认领自动回退确定性兜底、失败优雅降级并显式告警；
  5. **裁判字段容错与枚举归一化**：`merge_attribution()` 通过 `_as_clean_str()`、`_normalize_severity()` 与 `_normalize_remediation_target()` 对非字符串、大小写及列表字段做归一化保护并保留自定义落点。
- **可复现验证**：新增 5 项高针对性单测（覆盖 `parent_id` 结构穿透、旧版 Langfuse `SPAN` 工具与 OpenInference `LLM` 穿透、多标签排序/孤例拆分、轴向归约防幻觉/能力检测/无裁判跳过告警/降级/HTML XSS 转义、跨截断边界先脱敏再截断、CLI 校验与自定义落点保留），仓库内 `python3 -m unittest test_trace_rca.py -v` 全量 **27 项单元测试** 含离线 `--demo` 端到端与 `golden_cases.example.json`（2/2）100% 通过。

### 2026-12-31 · V2.0.0（基线保护配额 + 双级盲审级联裁判 + 黄金草稿提名 + Rogan-Gladen 统计校准）
- **核心架构升级（`b268fc3` + `b3e01da`）**：新增 `--baseline-reserve-ratio` 常规基线保护配额、分层加权无偏大盘还原、双级跨家族盲审级联裁判（`CascadeJudge`）、脱敏黄金候选集自动导出（`build_golden_draft_pack`，含 `PENDING_HUMAN_REVIEW` 硬门禁）、以及基于金标 TPR/TNR 的 Rogan-Gladen 真实异常率去皮校准与漂移告警。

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
