# REVISION_TASKS.md — EACL 2027 SRW 论文修改任务清单

> 论文：**When Evolutionary Routing Fails: Action Complementarity and Utility Prediction in Structured Decision Models**
> 来源：EACL 2027 SRW Presubmission Mentorship（Submission 26），官方审稿意见 2026-12-04（Bruno Emanuel Martins）。
> 仓库基线：`9076e5d`（2026-11-03）。**当前稿尚未落实任何审稿修改**：摘要仍是黑话版，`14 of the 60 NOUL errors` 仍在，参考文献仍是 `\footnotesize`。
> 用法：按 `P0 → P1 → P2` 做；同一批次内先做不依赖新模型调用的离线任务。每完成一项，把状态改成 `完成`，并在 `STATUS.md` 追加一行日期记录。
> 约束与背景见 `AGENTS.md`；本文件只负责任务拆分。

**优先级图例**

- `P0`：审稿人直接点名、影响主结论、或属于 ACL 格式红线；必须做。
- `P1`：显著提升可信度/可读性；时间允许应做。
- `P2`：可选增强；需要新模型调用、API 预算或额外数据时才做。

**模型调用图例**

- `0`：只用现有缓存/JSON，不跑模型。
- `新缓存`：需要新的前向/缓存构建，先估 CPU 时间与内存。
- `API`：需要外部 API/预算，未拿到就写 `not_run`。

---

## 0. 总览

| 类别 | 任务数 | P0 | P1 | P2 | 主要产出 |
|---|---:|---:|---:|---:|---|
| 实验类（A） | 9 | 6 | 2 | 1 | 新基线、网格/穷举、预算、特征、统计 |
| 论文结构类（B） | 10 | 6 | 4 | 0 | 章节顺序、表图规划、格式、中文镜像 |
| 论文文字类（C） | 13 | 8 | 5 | 0 | 摘要、纠错、术语、novelty、回复信 |

**审稿人要点 → 任务映射**

| 审稿人要点 | 对应任务 |
|---|---|
| 摘要黑话、可读性差 | B2, C2, C3 |
| `14 of the 60 NOUL errors` 事实错误 | C1, C4 |
| 相对比例（23.3% / 25.0% / −1.7pp） | C4 |
| 创新性 vs classifier cascades / learning to defer | B8, C9 |
| GA/ES/NSGA-II 实现细节缺失 | B4, C5 |
| 24 次预算太小、需要更大预算 | A4, C7 |
| 低维空间应做 grid search | A2, A3, C7 |
| oracle / headroom 解释不直观 | C3 |
| 效用预测器特征全来自同一个概率 | A5, C8 |
| 缺 CHOICE-only 单调用基线 | A1, C6 |
| 参考文献字号偏小 | B7 |

**建议执行批次**

1. **第 1 批（先做，直接回应审稿人）**：A1 → A2 → A3 → A4 → C1 → C4 → B7。  
   这一批几乎全是离线计算，能同时解决“CHOICE-only 缺失”“grid search”“预算”“14/60 错误”“参考文献字号”五个最硬的问题。
2. **第 2 批（补证据 + 搭结构）**：A5 → A6 → B1 → B2 → B3 → B4 → B5 → C2 → C3 → C5 → C6。  
   先确认新特征/新基线结果，再决定摘要和 Results 怎么写；不要先写死结论。
3. **第 3 批（定位 + 收尾）**：B6 → B8 → B9 → B10 → C7 → C8 → C9 → C10 → C11 → C12 → C13。  
   最后做 novelty 重述、中文同步、全文一致性、回复信和编译验收。

**停止规则**

- 如果 A2/A3 的确定性搜索在 dev/confirm 上真的优于固定动作：**停止写作，先改写主结论和贡献**，不要只加一张表。
- 如果 A5 需要新缓存/新前向：先估算 CPU 时间和内存；没有预算就明确写 `not_run`，不要用文本特征冒充“模型表征”。
- 任何任务都不允许用 `results/v4_1/locked_test/` 选阈值、选特征或改策略；旧 locked test 只能做描述性对照。

---

## 1. 实验类（A）

> 目标：回答审稿人的三个实验质疑——成本口径不公平、搜索空间太简单、特征太单一；同时把预算和统计补扎实。  
> 所有 A 类任务默认在 `search_train` 上拟合/选择，在 `selection_dev` 上选一次，在 `confirm` 上冻结评估；不得用 test 调参。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 模型调用 | 状态 |
|---|---|---|---|---|---|---|---|
| **A0** | P0 | 冻结本轮补充实验协议 | 写清每个新实验的 pool、seed、metric、预算、选择规则；先备份当前 `paper/acl/main.pdf`、`main_camera.pdf` 和 `results/v4_1/`；后续只看 confirm 不改协议 | 协议先于结果；新增实验都能在 `results/v4_1/` 找到对应 JSON；没有 test 参与选择 | 无 | 0 | 未开始 |
| **A1** | P0 | 补 CHOICE-only 单调用基线 | 从 `results/v4/evolution/cache_{train_,confirm_}<cell>.json` 和 dev 的 `cache_<cell>.json` 读取 `switch_correct`/`switch_choice`/`gold`；算 4 个 cell × train/dev/confirm 的 accuracy、macro-F1、calls/row；成本按 **1 call/row**；输出 `results/v4_1/final/choice_only_baseline.json` | 四个 cell 三个 pool 都有数；与 NOUL-only、fixed switch-only（2 calls）、GA 同表；论文明确写 Choice 不依赖 NOUL 输出；旧 locked-test 缓存只做描述性对照 | A0 | 0 | 未开始 |
| **A2** | P0 | 22 点确定性网格 | `l,h ∈ {0,0.2,0.4,0.5,0.6,0.8,1.0}`，枚举 `l<h` 的 21 组 + never-switch = 22 次；在 `search_train` 选最优 band，冻结后跑 dev/confirm；输出 `results/v4_1/final/grid_22.json` | 每 cell 有 train/dev/confirm 的 accuracy、macro-F1、calls、switches；train 选择、dev/confirm 只报告；与 GA/random/fixed 对比 | A0 | 0 | 未开始 |
| **A3** | P0 | 穷举 breakpoint / 精确 band 最优 | 用所有观测到的 `noul_p` 作切点，枚举区间（n=60 时至多 1,830 个）；在 `search_train` 找精确最优 band，冻结后跑 dev/confirm；输出 `results/v4_1/final/exhaustive_band.json` | 明确这是 band policy 类在训练池上的精确最优；如果留出集有增益，必须触发“改写结论”停止规则；报告 train→dev→confirm 的方向是否翻转 | A0, A2（共用评估器） | 0 | 未开始 |
| **A4** | P1 | 预算 48/96/192 边界检验 | 沿用 GA/ES/NSGA-II + random 的同一协议；至少补 96 或 192；记录 realized uniques、best-so-far、早停代数；输出 `results/v4_1/evolution/budget_extension.json` | 已有 48 探测可复用（`evo_train_code_vela_b48.json`、`ga_b48_significance.json`）；新预算必须报 unique 使用率；若仍无优势，写成“预算不是 binding constraint” | A0 | 0 | 部分完成（48 已有） |
| **A5** | P0 | 效用预测器加非概率特征 | 先做离线特征：文本长度/词数/token 数、任务/模型 one-hot、类别先验、函数长度/项目元数据、claim/evidence 长度、ProcessBench step 数/margin；可选 TF-IDF + 正则化 LR；口径仍是 group-aware 3-fold OOF → dev 选阈值 → confirm；输出 `results/v4_1/final/utility_features.json` | 至少一类非概率、部署可见特征；没有 `switch_correct`/`switch_choice`/gold 泄漏；报告 OOF Spearman、repair AUROC、confirm raw/cost-adjusted net；与 probability-only 表 2 对照 | A0 | 0（文本特征）；新缓存（隐层） | 未开始 |
| **A6** | P0 | 新结果的统计与 CI | 对 A1–A5 的每个关键比较做 paired group bootstrap（5000 次，group 单位）；macro-F1 从逐样本预测重算；多比较按预注册或 Holm；输出 `results/v4_1/final/revision_stats.json` | 每个新表都有 95% CI；区间跨零不写“显著”；不把 accuracy CI 当 macro-F1 CI | A1–A5 | 0 | 未开始 |
| **A7** | P1 | locked test 描述性 CHOICE-only | 只用现有 `results/v4_1/locked_test/` 缓存补算 CHOICE-only 的 accuracy/macro-F1；明确标注 post-hoc descriptive；不据此改任何策略/阈值 | 结果单独存放；论文中不称其为“预注册比较”；不触发任何重新选择 | A1 | 0 | 未开始 |
| **A8** | P2 | 真实延迟 / Jev 外部复现 | 若做延迟：warm-up 后交错重复，报 mean/p50/p95、RSS、调用数；若做 Jev：固定版本、记录 API 成本；输出 `results/v4_1/final/latency.json` 或 `jev_external.json` | 缓存重放成本与真实延迟分开；Jev 未拿到预算就写 `not_run`；不把单次延迟外推到另一模型 | 预算/API | 新缓存/API | 未开始 |

**实验类完成定义**

- A1–A3 的结果能直接回答“不是搜索算法不够好，而是信号不存在/不可迁移”。
- A4 能回答“24 不是任意小预算，增大也不解决”。
- A5 能回答“不是所有特征都来自同一个概率；加了非概率特征后仍怎样”。
- A6 让所有新数字都有区间，不靠点估计讲故事。
- 所有新 JSON 都在 `results/v4_1/`，并在 `manifests/derived_provenance.json` / `protocol_metrics_index.json` 登记。

---

## 2. 论文结构类（B）

> 目标：让审稿人一眼看到“问题—方法—证据—结论”的链条；把新实验放到正确位置；不靠堆表掩盖负结果。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| **B1** | P0 | 建立 claim–evidence 矩阵 | 每行一个主张：`claim`、对应 JSON/表、所在 section、状态（支持/部分/不支持）；输出 `REVISION_MATRIX.md` | 论文里没有“无证据主张”；新实验能插到矩阵的明确位置；负结果也有证据 | A1–A5 | 未开始 |
| **B2** | P0 | 摘要结构重排 | 五段式：问题 → 关键区别（当前答案概率 ≠ 另一动作增量价值）→ 做法（2 模型 × 3 任务）→ 结果（互补性/可预测性/搜索/校准）→ 含义；200–230 词 | 不再出现未定义的 `gross repair`/`confirm cells`/`signed utility`/`locked test`；问题在前，方法在后；不提前堆数字 | B1 | 未开始 |
| **B3** | P0 | Results 结构重排 | 按 RQ1（互补性）→ RQ2（可预测性）→ RQ3（搜索）→ 边界检查（迁移/故障图/ProcessBench）组织；A1–A5 的新结果插到对应 RQ；每段一个中心句 | 每段第一句能概括本段；表格在对应分析附近；不把四个 cell 的数字堆成流水账 | A1–A6, B1 | 未开始 |
| **B4** | P0 | Method/Design 结构补齐 | 加算法细节表（population/初始化/选择/crossover/mutation/停止条件）；写清 seeds ≠ population；写清 GA 在 budget 24 下实际 2 代；写清 fixed switch 2 calls vs CHOICE-only 1 call | 审稿人列的每个超参数都有值；成本口径前后一致；表格与 `src/evolution` 默认值一致 | B1 | 未开始 |
| **B5** | P0 | 表/图规划与生成链 | 决定哪些新表进正文、哪些进 appendix；在 `scripts/make_paper_tables.py` 加生成函数；确保 `main.tex`/`sec_*.tex` 真的 `\input`；不要手改生成物 | 每个新表都能从 JSON 一键重生成；正文表数量与页数匹配；中文表同步策略明确 | A1–A6, B3 | 未开始 |
| **B6** | P1 | Appendix 取舍 | 二选一：① 不设 appendix，细节放 Method；② 在英文/中文 `main.tex` 都加 `\input{appendix}`，删除“locked test was not run”等过期句 | 不存在“改了 appendix 但 PDF 不变”的死文件；appendix 内容与正文一致 | B4, B5 | 未开始 |
| **B7** | P0 | 格式与页数合规 | 删除 `paper/acl/main.tex:80-81` 的 `\footnotesize`；重建 review + camera；对 camera 跑 `scripts/run_aclpubcheck.py`；核对 EACL 2027 SRW 当前页数规则 | 参考文献 11pt；camera PDF `All Clear!`；review 版行号不被误当 margin text；页数符合官网 | B3–B5 | 未开始 |
| **B8** | P1 | Related Work 结构重述 | 加一段“已知 vs 本文新增”：承认 Jitkrittum 2023、Mozannar & Sontag 2020、Chuang 2025、Damani 2025 已说明 confidence deferral 会失效；本文贡献是结构化决策模型上的三层分解 + calibration 不能补信号 | 不再把“confidence routing 会失效”写成新发现；贡献句具体、可检验 | B1 | 未开始 |
| **B9** | P1 | 中文版结构镜像 | 同步六节结构、摘要、表图、caption、结论；注意 `paper/acl_zh` 的表集与英文不同（有 `tab_search`、无 `tab_locked`） | 中英文主张/数字/术语一致；中文能 xelatex 编译 | B2–B8 | 未开始 |
| **B10** | P1 | 图/表可读性审计 | 检查 7–8pt 字号、矢量 PDF、colorblind 配色、caption 自含、panel 引用；`fig_pipeline.jpg` 检查分辨率/文字；必要时重画或更新 `ARCHITECTURE_PROMPT.md` | 没有 <7pt 字、没有裁切、caption 能独立读懂；中文 caption 同步 | B5 | 未开始 |

**论文结构类完成定义**

- 审稿人能按“摘要 → Intro → Related → Method → Design → Results → Conclusion”顺序找到每个审稿点的回应。
- 新实验不是“附加表”，而是嵌在 RQ1/RQ2/RQ3 的论证链里。
- 正文表/图都有明确来源；没有死 appendix、没有手改生成物。
- 英文 camera PDF 格式合规；中文版结构镜像。

---

## 3. 论文文字类（C）

> 目标：把“防御性、黑话、数字堆砌”改成审稿人能顺着读的论证；每个数字都能回到 JSON；不把负结果写成模糊的正面结果。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| **C1** | P0 | 修正 `14 of the 60 NOUL errors` | 英文 `sec_results.tex:8-12`、`sec_intro.tex:38-41`、中文对应句；改成“14/60 rows = 23.3% repaired；15/60 = 25.0% broken；net −1 row = −1.7pp；among 27 NOUL errors, 14 repaired = 51.9%” | 不再出现“60 NOUL errors”；27/33 的口径一致；英文/中文同步 | 无 | 未开始 |
| **C2** | P0 | 摘要逐句重写 | 按 B2 结构写；删 `gross repair opportunities`、`confirm cells`、`signed incremental utility`、`locked test`、`band policy class` 等黑话；首次出现的术语给人话定义 | 200–230 词；问题/动机在前；审稿人不用读全文就能懂；没有未定义缩写 | B2 | 未开始 |
| **C3** | P0 | 术语首次出现定义 | 在 Design/Results 首次出现处解释：oracle（上帝视角上界，不可部署）、headroom（oracle − 较好固定动作）、net repair（repair − harmful）、confirm cell（留出 task×model 报告单元）、locked test（冻结后只跑一次官方 test） | 摘要和正文都不出现“只有作者懂”的词；定义与表格 caption 一致 | B2, B3 | 未开始 |
| **C4** | P0 | 相对比例与数值措辞 | 所有 repair/harm 句优先给“行数 + 百分比 + 分母是什么”；区分“占全部行”与“占 NOUL 错误”；CI 写成区间，不写“显著趋势” | 14/60、15/60、14/27 三个口径不混；−1.7pp 与 −1 row 对得上；中文同步 | C1 | 未开始 |
| **C5** | P0 | 算法细节文字与表 caption | 把 B4 的表写成一段 Method 文字 + 一个自含 caption；明确 seeds 是独立重复、不是 population；明确 GA requested 3 gens / effective 2 gens；ES/NSGA-II 停止条件 | 与代码默认值一致；不出现“3 generations”这种与实际不符的写法；审稿人不用看代码就能复现 | B4 | 未开始 |
| **C6** | P0 | CHOICE-only 与成本措辞 | 写清 fixed switch 仍付 NOUL（2 calls）、CHOICE-only 只付 1 call、Choice 问题不读 NOUL 输出；所有成本句统一口径 | 论文中不再出现“fixed CHOICE 是 1 call”这类矛盾；表 1/成本表/结论一致 | A1, B4 | 未开始 |
| **C7** | P0 | 网格/穷举的叙事框架 | 把 A2/A3 写成“排除搜索失败”的诊断，而不是“再加一个 baseline”；如果穷举也失败，结论升级为“band 类没有可迁移信号”；如果成功，改写结论 | 审稿人能看出“EA 失败”与“信号缺失”被分开；不把 22 点网格写成玩具实验 | A2, A3 | 未开始 |
| **C8** | P1 | 特征扩展的叙事框架 | 先承认表 2 只证明 probability-only 的局限；再报新特征结果；若仍无提升，写成“部署可见特征仍不足”，不要写“增量效用不可预测” | 不把“概率特征”偷换成“所有特征”；不把文本特征说成“模型表征”；无泄漏 | A5 | 未开始 |
| **C9** | P1 | Related Work 的 novelty 文字 | 按 B8 写“已知 vs 新增”；补 Madras et al. 2018 等 deferral 文献；每篇引用都支撑具体句子 | 不写“first to show confidence routing fails”；贡献句具体到“结构化决策模型 + 三层分解 + calibration 对照” | B8 | 未开始 |
| **C10** | P1 | Conclusion / Limitations 重写 | 收束到：动作互补性稀疏、signed utility 难预测、搜索不是瓶颈、calibration 不补信号；限制写清 2 个开源模型、小 pool、无 Jev、locked test 一次 | 不引入新 claim；不把 oracle 上界写成可部署收益；限制与审稿人关切对应 | C7, C8 | 未开始 |
| **C11** | P1 | 文风与段落连贯性 | 每段第一句是中心句；删机械连接词（首先/其次/然后）；混合长短句；避免连续短句和整齐三段式；用问题/总结自然过渡 | 逐段检查第一句能概括段意；没有模板化排比；没有 empty hedging | B3 | 未开始 |
| **C12** | P0 | 全文一致性与 claim audit | grep 旧数字/旧术语；表格数字与 JSON 对账；英文/中文对照；检查 “confirm/confirmation”“switch-only/fixed switch” 等术语统一；核对每个数字的 CI | 没有旧 `14/60`；没有表文不一致；没有未定义术语；中英文数字一致 | 全部 A/B/C | 未开始 |
| **C13** | P1 | 审稿回复信 | 逐条列 reviewer point → 修改位置（section/table/line）→ 结果；对 14/60 和参考文献字号直接承认并致谢；不辩解、不扩大 | 每条审稿意见都有回应；修改位置可查；没有“we believe”式空话 | C1–C12 | 未开始 |

**论文文字类完成定义**

- 摘要和 Intro 不再用只有作者懂的词；审稿人能在第一段知道“为什么做、做了什么、发现了什么”。
- 所有数字有分母、有区间、有 JSON 来源；负结果不被包装成正结果。
- Related Work 明确承认前人，贡献句具体。
- 英文/中文一致；回复信逐条闭环。

---

## 4. 交付前总检查

- [ ] 所有 `P0` 完成；`P1` 完成或明确写“本轮不做 + 原因”；`P2` 未做就写 `not_run`。
- [ ] `pytest tests/ -q`：207 passed。
- [ ] `scripts/make_paper_tables.py` 与 `scripts/plot_paper_figures.py` 重跑无 diff，或 diff 与预期一致。
- [ ] 英文 review PDF + camera PDF 都能编译；camera 版 `aclpubcheck` 为 `All Clear!`。
- [ ] 参考文献不再 `\footnotesize`；正文 11pt。
- [ ] 中文版 `xelatex` 能编译；摘要、表、图、结论与英文一致。
- [ ] 没有 `14 of the 60 NOUL errors`；没有“locked test was not run”之类过期句。
- [ ] 没有用 `results/v4_1/locked_test/` 调参/选特征/选阈值。
- [ ] 新结果 JSON 已登记 provenance；论文表/图只读 JSON。
- [ ] `REVISION_MATRIX.md` 中每个 claim 都有证据；没有“无证据主张”。
- [ ] 回复信逐条覆盖审稿意见，并给出修改位置。
- [ ] `STATUS.md` 追加了本轮日期小节；commit 信息具体；推送后核对 SHA。
