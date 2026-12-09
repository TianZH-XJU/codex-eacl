# REVISION_TASKS.md — EACL 2027 SRW 论文修改任务清单

> **版本 v2（2026-12-07，按第一轮审核意见修订）**
> 论文：**When Evolutionary Routing Fails: Action Complementarity and Utility Prediction in Structured Decision Models**
> 来源：EACL 2027 SRW Presubmission Mentorship（Submission 26），导师反馈 2026-12-04（Bruno Emanuel Martins）。
> 仓库基线：送审稿 `9076e5d`（2026-11-03）；实验协议 `9c010898`；本轮修订已完成 A0–A6 与 B/C 主体（C11 为轻度润色，C3 已完成）。论文正文 8 页、camera `aclpubcheck` All Clear、中文 15 页；仅剩 D2 手动投稿。
> 用法：按 `P0 → P1 → P2` 做；同一批内先做不依赖新模型调用的离线任务。每完成一项，把状态改成 `完成`，并在 `STATUS.md` 追加一行日期记录。
> 约束与背景见 `AGENTS.md`；本文件负责“具体做什么、先做什么、做到什么算完成”。

---

## 0. 白话版：这轮审核到底在说什么

1. **方向对，但顺序错了。** A0 必须先做，B7 必须最后做；C1、C4 和 B4 不依赖新实验，可以提前并行。不要把“最终格式检查”放在第一批，否则后面还要重做。
2. **A5 不要做成大杂烩。** 现有缓存里没有原始文本；task/model one-hot 和类别先验在每个 task×model 单元里是常数；CodeXGLUE 的项目 ID 可能带项目级泄漏；ProcessBench 没有 NOUL→CHOICE 的 signed utility。首轮只做“长度类文本特征 + 低容量 LR/Ridge”，TF-IDF 和隐层都放可选。
3. **A2/A3 是主菜。** A2 是审稿人给的 22 点预算匹配网格；A3 是整个 band 策略类的精确枚举（最多 1,831 个候选）。两者必须和 GA/ES 用同一个目标函数 `J = macro-F1 − 0.05(calls/row − 1)`。A3 不是 budget-matched，论文里要区分。
4. **A1 不是加一行数据。** 加 CHOICE-only 后，“每个单元的最佳固定单动作”可能变；GA 相对最佳固定动作的差异要重算；原来“没有 GA 策略超过最佳固定动作”的表述要重新核对。macro-F1 直接用 `switch_choice + gold` 算，不要只用正确性标记反推。
5. **A4 现有 48 结果太窄。** 只有 CodeXGLUE/Vela、3 个 seed、只有 train、mutation=0.1（主配置是 0.2）。它不能证明“预算不是瓶颈”。先做 A3，再决定要不要补 96；不要一上来把 GA/ES/NSGA-II 全扩到 192。
6. **B4 要把 NSGA-II 的目标单独说清。** GA/ES 主要优化 macro-F1 + cost；NSGA-II 的二分类目标是 accuracy + negative cost。它们不是同一个标量目标，不能假装三种优化器在同口径下比搜索质量。
7. **A0 要老实承认 confirm 已经被人看过。** `sec_design.tex` 已经写明 confirm 在分析中 inspect 过。本轮只能把它当“冻结后的留出报告池”，不能再说成全新盲测；旧 locked test 更不能重新调参。
8. **几个小坑。** 协议里叫 `selection_dev`，实际 cache/API 叫 `search_dev`；`signed_utility.json` 里有 `Infinity`，不是标准 JSON；C13 改成导师反馈回应/修改记录，不要假定一定需要正式 rebuttal。
9. **时间只有 8 天。** 今天 2026-12-08，SRW 直接投稿 2026-12-15（AoE）；长论文 8 页正文 + 不限参考文献。导师反馈已于 12-05 截止，且不替代正式投稿。A7、A8 本轮不做；A4 条件执行。

---

## 1. 总览

| 类别 | 任务数 | P0 | P1 | P2 | 主要产出 |
|---|---:|---:|---:|---:|---|
| 实验类（A） | 9 | 6 | 1 | 2 | CHOICE-only、网格/穷举、轻量文本特征、统计 |
| 论文结构类（B） | 10 | 4 | 6 | 0 | 章节顺序、算法表、表图规划、格式、中文镜像 |
| 论文文字类（C） | 13 | 7 | 6 | 0 | 摘要、纠错、术语、novelty、导师反馈回应 |
| 投稿交付（D） | 3 | 2 | 0 | 1 | 官网核验、OpenReview 直接投稿、camera-ready |
| **合计** | **35** | **19** | **13** | **3** | A/B/C 32 项 + D 3 项 |

**审稿人要点 → 任务映射**

| 审稿人要点 | 对应任务 |
|---|---|
| 摘要黑话、可读性差 | B2, C2, C3 |
| `14 of the 60 NOUL errors` 事实错误 | C1, C4 |
| 相对比例（23.3% / 25.0% / −1.7pp） | C4 |
| 创新性 vs classifier cascades / learning to defer | B8, C9 |
| GA/ES/NSGA-II 实现细节缺失 | B4, C5 |
| 24 次预算太小、需要更大预算 | A4（条件执行） |
| 低维空间应做 grid search | A2, A3, C7 |
| oracle / headroom 解释不直观 | C3 |
| 效用预测器特征全来自同一个概率 | A5, C8 |
| 缺 CHOICE-only 单调用基线 | A1, C6 |
| 参考文献字号偏小 | B7 |
| confirm 已看过、不能当新盲测 | A0 |
| `selection_dev` / `search_dev` 命名不一致 | A0, A6 |
| JSON 里的 `Infinity` | A6 |
| 正式 SRW 投稿 | D1, D2 |

**三档取舍（按 12-15 截止）**

| 档位 | 任务 |
|---|---|
| **A/B/C 必须做（P0，17 项）** | A0, A1, A2, A3, A5, A6, B2, B3, B4, B7, C1, C2, C4, C5, C6, C7, C12 |
| **A/B/C 有时间再做（P1，13 项）** | A4（条件）, B1, B5, B6, B8, B9, B10, C3, C8, C9, C10, C11, C13 |
| **A/B/C 本轮不做（P2）** | A7, A8 |
| **交付（D，另见第 5 节）** | D1 已核验；D2 必须；D4 录用后；导师反馈回应在 C13 |

**四阶段执行顺序（按审核建议）**

1. **12-07 → 12-09：冻结 + 核心证据**
   `A0 → A1 → A2 → A3 → A5 → A6`；C1、C4 并行做；B4 也可在这一阶段并行起草。
   目标：先把公平性、确定性搜索、特征单一、统计可靠性解决掉。
2. **12-10 → 12-11：方法 + 论证**
   `B4 → C5 → B2 → C2 → B3 → C3 → C6 → C7`；B1 有时间再做。
   先对账证据，再写摘要和 Results；不要在新实验没跑完前把结论写死。
3. **12-12：定位 + 表格**
   `B8 → C9 → B5 → C8 → C10`。
   重点：Related Work 的 novelty、表格生成链、Conclusion。
4. **12-13 → 12-14：收尾 + 投稿**
   `B9 → B10 → C11 → C12 → B7 → C13 → D2`；12-15 前提交。
   B7 必须是最后一个论文任务，不要再提前。

**停止规则**

- A3 的 train-selected band 在 dev/confirm 失败，只能说明“训练池选出的 band 难以迁移”，**不能**直接证明“所有可能的路由策略都没有信号”。不要扩大结论。
- 如果 A3 在留出集真的更好：停止写作，先改写主结论和贡献，不要只加一张表。
- A5 需要新缓存/隐层时先估 CPU 时间和内存；没有预算就写 `not_run`，不要用文本特征冒充“模型表征”。
- 任何任务都不允许用 `results/v4_1/locked_test/` 选阈值、选特征或改策略；旧 locked test 只能做描述性对照。
- confirm 已经被人看过；不要根据新 confirm 结果改方法，然后还称它为“一次性确认实验”。

---

## 2. 实验类（A）

> 目标：回答审稿人的三个实验质疑——成本口径不公平、搜索空间太简单、特征太单一；同时把预算和统计补扎实。  
> 所有 A 类任务默认在 `search_train` 上拟合/选择，在 `selection_dev`（实际 cache/API 名 `search_dev`）上选一次，在 `confirm` 上冻结评估；不得用 test 调参。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 模型调用 | 状态 |
|---|---|---|---|---|---|---|---|
| **A0** | P0 | 冻结本轮补充实验协议 | 写清每个新实验的 pool、seed、metric、预算、特征集、搜索范围、模型选择规则；先备份 `paper/acl/main.pdf`、`main_camera.pdf` 和 `results/v4_1/`；明确 confirm 已被 inspect 过，本轮只作冻结后的留出报告池；明确 `selection_dev` = 实际 `search_dev`；后续只看 confirm 不改协议 | 协议先于结果；新增实验都能在 `results/v4_1/` 找到 JSON；confirm 的“已看过”写进论文；没有 test 参与选择 | 无 | 0 | 完成 |
| **A1** | P0 | 补 CHOICE-only 单调用基线 | 从 `results/v4/evolution/cache_{train_,confirm_}<cell>.json` 和 dev 的 `cache_<cell>.json` 读取 `switch_choice`/`gold`；用 label 映射直接算 CHOICE-only 的 accuracy 和 macro-F1；成本 **1 call/row**；重算每个单元的最佳固定单动作；重算 GA 相对最佳固定单动作的差异；输出 `results/v4_1/final/choice_only_baseline.json` | 4 个 cell × train/dev/confirm 都有数；最佳固定单动作已重算；GA 对比已更新；论文明确写 Choice 不依赖 NOUL 输出；旧 locked-test 缓存只做描述性对照 | A0 | 0 | 完成 |
| **A2** | P0 | 22 点确定性网格 | `l,h ∈ {0,0.2,0.4,0.5,0.6,0.8,1.0}`，枚举 `l<h` 的 21 组 + never-switch = 22 次；在 `search_train` 选最优 band，冻结后跑 dev/confirm；与 GA/ES 用同一个 `J = macro-F1 − 0.05(calls/row − 1)`；输出 `results/v4_1/final/grid_22.json` | 每 cell 有 train/dev/confirm 的 macro-F1、accuracy、calls/row、switch 数、cost-adjusted utility；目标函数与 EA 一致；不在 confirm 上选阈值 | A0 | 0 | 完成 |
| **A3** | P0 | 穷举 breakpoint / 精确 band 最优 | 对训练池所有不同 `noul_p` 排序，枚举连续区间 `[p_i,p_j], i≤j`；最多 `60×61/2 = 1,830` 个非空区间 + never-switch = **1,831 个候选**；必须包含单点区间，并处理重复概率；在 `search_train` 找精确最优 band，冻结后跑 dev/confirm；目标函数与 A2/EA 相同；输出 `results/v4_1/final/exhaustive_band.json` | 明确这是 band 类在训练池上的精确枚举；**不是 budget-matched**；报告 macro-F1/accuracy/calls/switches/cost-adjusted；如果留出失败，只说“train-selected band 难迁移”，不说“所有路由策略都没信号” | A0, A2（共用评估器） | 0 | 完成 |
| **A4** | P1（条件） | 预算 96 边界检验（48 已有） | 先完成 A2/A3，再决定是否补 96；现有 48 结果只有 CodeXGLUE/Vela、3 seeds、只有 train、mutation=0.1（主配置 0.2）、dev/confirm 为 null，不能支持“预算不是瓶颈”的广泛结论；若补，沿用相同超参数/目标函数，至少报 realized uniques、best-so-far、早停；输出 `results/v4_1/evolution/budget_extension.json` | 不把 48 的旧结果写成强结论；96 只在 A3 后按需做；不要求 GA/ES/NSGA-II 全单元扩到 192；报告 unique 使用率 | A2, A3 | 0 | not_run (decision recorded) |
| **A5** | P0 | 轻量文本特征效用预测 | 缓存没有文本：用 `src/tasks/code.py`、`src/tasks/findver.py` 的 loader 重建文本，按 `key` 连接，并核对 `group_id`/`gold`；不能按行号或数组顺序连接；首轮只用长度类特征：字符数、词数、代码行数、claim 长度、evidence 长度、claim/evidence 比例；低容量 Logistic Regression / Ridge；加一个 `prob+text` 联合臂测“概率之外”的增量；group-aware 3-fold OOF → dev 选阈值 → confirm；`prob` vs `prob+text` 用 paired group bootstrap；输出 `results/v4_1/final/utility_text_features.json` | 至少一类非概率、部署可见特征；**不要** task/model one-hot（单元内恒定）、类别先验（单元内恒定）、项目 ID（可能泄漏）；**ProcessBench 不并入** signed utility；无 `switch_correct`/`switch_choice`/gold 泄漏；报 OOF Spearman、repair AUROC、confirm raw/cost-adjusted net；与 probability-only 表 2 对照 | A0 | 0（文本）；新缓存（隐层可选） | 完成 |
| **A6** | P0 | 新结果的统计、命名与 JSON 清理 | 对 A1–A5 的每个关键比较做 paired group bootstrap（5000 次，group 单位）；macro-F1 从逐样本预测重算；多比较按预注册或 Holm；统一 `selection_dev`/`search_dev` 命名；把 never-switch 阈值的 `Infinity` 改成 `null` + `never_switch: true`，同步改 `scripts/analyze_signed_utility.py` 与 `results/v4_1/final/signed_utility.json`；输出 `results/v4_1/final/revision_stats.json` | 每个新表都有 95% CI；区间跨零不写“显著”；不把 accuracy CI 当 macro-F1 CI；新 JSON 标准可被跨语言读取；旧 `Infinity` 读取端兼容 | A1–A5 | 0 | 完成 |
| **A7** | P2 | locked-test 描述性 CHOICE-only | **本轮不做**；只在时间允许时，用现有 `results/v4_1/locked_test/` 缓存补算 CHOICE-only 的 accuracy/macro-F1，标注 post-hoc descriptive，不据此改任何策略/阈值 | 结果单独存放；论文中不称其为“预注册比较”；不触发任何重新选择 | A1 | 0 | 本轮不做 |
| **A8** | P2 | 真实延迟 / Jev 外部复现 | **本轮不做**；若以后做：warm-up 后交错重复，报 mean/p50/p95、RSS、调用数；Jev 固定版本、记录 API 成本；输出 `latency.json` 或 `jev_external.json` | 缓存重放成本与真实延迟分开；Jev 未拿到预算就写 `not_run`；不把单次延迟外推到另一模型 | 预算/API | 新缓存/API | 本轮不做 |

**实验类完成定义**

- A1–A3 能回答“不是搜索算法不够好，而是信号不存在/不可迁移”；A3 的结论只限定在 train-selected band。
- A4 只在 A3 后按需做，不把旧 48 结果写成强结论。
- A5 明确回答“简单、部署时可获得的输入文本信息，能否在概率之外预测第二个动作的净价值”。
- A6 让所有新数字有区间、命名一致、JSON 标准可读。

---

## 3. 论文结构类（B）

> 目标：让审稿人一眼看到“问题—方法—证据—结论”的链条；把新实验放到正确位置；不靠堆表掩盖负结果。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| **B1** | P1 | claim–evidence 矩阵 | 每行一个主张：`claim`、对应 JSON/表、所在 section、状态（支持/部分/不支持）；输出 `REVISION_MATRIX.md` | 论文里没有“无证据主张”；新实验能插到矩阵的明确位置；时间不够时由 C12 做最低限度对账 | A1–A6 | 未开始 |
| **B2** | P0 | 摘要结构重排 | 五段式：问题 → 关键区别（当前答案概率 ≠ 另一动作增量价值）→ 做法（2 模型 × 3 任务）→ 结果（互补性/可预测性/搜索/校准）→ 含义；200–230 词 | 不再出现未定义的 `gross repair`/`confirm cells`/`signed utility`/`locked test`；问题在前，方法在后；不提前堆数字 | A1–A6, C1, C4 | 完成 |
| **B3** | P0 | Results 结构重排 | 按 RQ1（互补性）→ RQ2（可预测性）→ RQ3（搜索）→ 边界检查（迁移/故障图/ProcessBench）组织；A1–A5 的新结果插到对应 RQ；每段一个中心句；新表最小更新在这里完成 | 每段第一句能概括本段；表格在对应分析附近；不把四个 cell 的数字堆成流水账；新表数字来自 JSON | A1–A6, C1, C4 | 完成 |
| **B4** | P0 | Method/Design 结构补齐 | 加算法细节表：GA population 8、tournament size 3、uniform crossover 0.8（逐基因随机选父代）、mutation 0.2（lo/hi Gaussian σ=0.1，`use_second` bit flip）、elitism 1；ES μ=4/λ=8/σ=0.15、固定 `use_second=1`、预算耗尽或 50 代停；NSGA-II pop 8/μ=4/λ=8/crossover 0.8/mutation 0.2，用 non-dominated sort + crowding distance，按 unique-eval 预算停并保留 Pareto front；写清 seeds ≠ population；在 budget 24 下 GA requested 3 / effective 2；写清 **NSGA-II 二分类目标是 accuracy + negative cost，不是 macro-F1 + cost** | 审稿人列的每个超参数都有值；成本口径前后一致；三种优化器目标差异写清；表格与 `src/evolution` 默认值一致 | 无（可与 A 并行） | 完成 |
| **B5** | P1 | 表格/图生成链加固 | 最小表更新已并入 B3/B4；本任务负责完整生成链：在 `scripts/make_paper_tables.py` 加函数、确保 `main.tex`/`sec_*.tex` 真的 `\input`、中文表同步；不要手改生成物 | 每个新表都能从 JSON 一键重生成；正文表数量与页数匹配；中文表同步策略明确 | A1–A6, B3, B4 | 完成 |
| **B6** | P1 | Appendix 取舍 | 二选一：① 不设 appendix，细节放 Method；② 在英文/中文 `main.tex` 都加 `\input{appendix}`，删除“locked test was not run”等过期句 | 不存在“改了 appendix 但 PDF 不变”的死文件；appendix 内容与正文一致 | B4, B5 | 完成 |
| **B7** | P0（最后） | 格式与页数合规 | 删除 `paper/acl/main.tex` 的 `\footnotesize`；重建 review + camera；对 camera 跑 `scripts/run_aclpubcheck.py`；按 EACL 2027 SRW 长论文 8 页正文 + 不限参考文献核对 | 参考文献遵循 ACL 模板默认 10pt（正文 11pt），无显式缩字号；camera PDF `All Clear!`；正文 8 页、References 从第 9 页开始 | B2–B6 | 完成 |
| **B8** | P1 | Related Work 结构重述 | 加一段“已知 vs 本文新增”：承认 Jitkrittum 2023、Mozannar & Sontag 2020、Chuang 2025、Damani 2025 已说明 confidence deferral 会失效；本文贡献是结构化决策模型上的三层分解 + calibration 不能补信号；可补 Madras et al. 2018 | 不再把“confidence routing 会失效”写成新发现；贡献句具体、可检验 | B2 | 完成 |
| **B9** | P1 | 中文版结构镜像 | 同步六节结构、摘要、表图、caption、结论；注意 `paper/acl_zh` 的表集与英文不同（有 `tab_search`、无 `tab_locked`） | 中英文主张/数字/术语一致；中文能 xelatex 编译 | B2–B8 | 完成 |
| **B10** | P1 | 图/表可读性审计 | 检查 7–8pt 字号、矢量 PDF、colorblind 配色、caption 自含、panel 引用；`fig_pipeline.jpg` 检查分辨率/文字；必要时重画或更新 `ARCHITECTURE_PROMPT.md` | 没有 <7pt 字、没有裁切、caption 能独立读懂；中文 caption 同步 | B5 | 完成 |

**论文结构类完成定义**

- 审稿人能按“摘要 → Intro → Related → Method → Design → Results → Conclusion”顺序找到每个审稿点的回应。
- 新实验不是“附加表”，而是嵌在 RQ1/RQ2/RQ3 的论证链里。
- 正文表/图都有明确来源；没有死 appendix、没有手改生成物。
- B7 最后做，不要在实验没跑完时提前“最终检查”。

---

## 4. 论文文字类（C）

> 目标：把“防御性、黑话、数字堆砌”改成审稿人能顺着读的论证；每个数字都能回到 JSON；不把负结果写成模糊的正面结果。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| **C1** | P0 | 修正 `14 of the 60 NOUL errors` | 英文 `sec_results.tex:8-12`、`sec_intro.tex:38-41`、中文对应句；改成“14/60 rows = 23.3% repaired；15/60 = 25.0% broken；net −1 row = −1.7pp；among 27 NOUL errors, 14 repaired = 51.9%” | 不再出现“60 NOUL errors”；27/33 的口径一致；英文/中文同步 | 无 | 完成 |
| **C2** | P0 | 摘要逐句重写 | 按 B2 结构写；删 `gross repair opportunities`、`confirm cells`、`signed incremental utility`、`locked test`、`band policy class` 等黑话；首次出现的术语给人话定义 | 200–230 词；问题/动机在前；审稿人不用读全文就能懂；没有未定义缩写 | B2 | 完成 |
| **C3** | P1 | 术语首次出现定义 | 在 Design/Results 首次出现处解释：oracle（上帝视角上界，不可部署）、headroom（oracle − 较好固定动作）、net repair（repair − harmful）、confirm cell（已被人看过的留出报告单元）、locked test（冻结后只跑一次官方 test） | 摘要和正文都不出现“只有作者懂”的词；定义与表格 caption 一致；时间不够时最低定义并入 C2 | B2, B3 | 完成 |
| **C4** | P0 | 相对比例与数值措辞 | 所有 repair/harm 句优先给“行数 + 百分比 + 分母是什么”；区分“占全部行”与“占 NOUL 错误”；CI 写成区间，不写“显著趋势” | 14/60、15/60、14/27 三个口径不混；−1.7pp 与 −1 row 对得上；中文同步 | C1 | 完成 |
| **C5** | P0 | 算法细节文字与表 caption | 把 B4 的表写成一段 Method 文字 + 一个自含 caption；明确 seeds 是独立重复、不是 population；明确 GA requested 3 gens / effective 2 gens；写清 ES 停止条件；写清 NSGA-II 的 accuracy+cost 与 GA/ES 的 macro-F1+cost 不同 | 与代码默认值一致；不出现“3 generations”这种与实际不符的写法；三种优化器目标差异清楚 | B4 | 完成 |
| **C6** | P0 | CHOICE-only 与成本措辞 | 写清 fixed switch 仍付 NOUL（2 calls）、CHOICE-only 只付 1 call、Choice 问题不读 NOUL 输出；所有成本句统一口径；重算后的最佳固定单动作写进 Results | 论文中不再出现“fixed CHOICE 是 1 call”这类矛盾；表 1/成本表/结论一致；GA 对比对象已更新 | A1, B4 | 完成 |
| **C7** | P0 | 网格/穷举的叙事框架 | 把 A2/A3 写成“排除搜索失败”的诊断，而不是“再加一个 baseline”；A2 是 22 点 budget-matched，A3 是 1,831 候选的精确枚举，两者要分开说；如果穷举也失败，结论只限定在 train-selected band | 审稿人能看出“EA 失败”“band 类没信号”“train-selected band 不可迁移”三者的区别；不把 22 点网格写成玩具实验 | A2, A3 | 完成 |
| **C8** | P1 | 特征扩展的叙事框架 | 先承认表 2 只证明 probability-only 的局限；再报轻量文本特征结果；若仍无提升，写成“简单部署可见文本特征仍不足”，不要写“增量效用不可预测” | 不把“概率特征”偷换成“所有特征”；不把文本特征说成“模型表征”；ProcessBench 不混入 | A5 | 完成 |
| **C9** | P1 | Related Work 的 novelty 文字 | 按 B8 写“已知 vs 新增”；补 Madras et al. 2018 等 deferral 文献；每篇引用都支撑具体句子 | 不写“first to show confidence routing fails”；贡献句具体到“结构化决策模型 + 三层分解 + calibration 对照” | B8 | 完成 |
| **C10** | P1 | Conclusion / Limitations 重写 | 收束到：动作互补性稀疏、signed utility 难预测、搜索不是瓶颈、calibration 不补信号；限制写清 2 个开源模型、小 pool、无 Jev、confirm 已 inspect、locked test 一次 | 不引入新 claim；不把 oracle 上界写成可部署收益；限制与审稿人关切对应 | C7, C8 | 完成 |
| **C11** | P1 | 文风与段落连贯性 | 每段第一句是中心句；删机械连接词（首先/其次/然后）；混合长短句；避免连续短句和整齐三段式；用问题/总结自然过渡 | 逐段检查第一句能概括段意；没有模板化排比；没有 empty hedging | B3 | 部分完成 |
| **C12** | P0 | 全文一致性与 claim audit | grep 旧数字/旧术语；表格数字与 JSON 对账；英文/中文对照；检查 `selection_dev`/`search_dev`、`confirm/confirmation`、`switch-only/fixed switch` 等术语统一；核对每个数字的 CI；检查 JSON 里没有 `Infinity` | 没有旧 `14/60`；没有表文不一致；没有未定义术语；中英文数字一致；新 JSON 可被标准解析器读取 | 全部 A/B/C | 完成 |
| **C13** | P1 | 导师反馈回应 / 修改记录 | 产物命名为 `MENTOR_FEEDBACK_RESPONSE.md`，不要假定是 OpenReview 正式 rebuttal；逐条列 mentor point → 修改位置（section/table/line）→ 结果；对 14/60 和参考文献字号直接承认并致谢 | 每条反馈都有回应；修改位置可查；没有“we believe”式空话；不冒充正式 ARR rebuttal | C1–C12 | 完成 |

**论文文字类完成定义**

- 摘要和 Intro 不再用只有作者懂的词；审稿人能在第一段知道“为什么做、做了什么、发现了什么”。
- 所有数字有分母、有区间、有 JSON 来源；负结果不被包装成正结果。
- Related Work 明确承认前人，贡献句具体。
- 英文/中文一致；导师反馈回应逐条闭环。

---

## 5. 投稿与交付（D）

> 这部分不属于论文三类写作任务，但审核明确要求写进计划；按 2026-12-07 的官网信息核验。

| ID | 优先级 | 任务 | 关键动作 / 产出 | 验收标准 | 依赖 | 状态 |
|---|---|---|---|---|---|---|
| **D1** | P0 | 核验 SRW 官方时间/页数 | 已核对 https://2027.eacl.org/calls/srw/：导师反馈 2026-12-05（已过）；直接投稿 2026-12-15（AoE）；ARR commitment 2026-12-22；通知 2027-01-05；camera-ready 2027-01-19；长论文 8 页正文 + 不限参考文献，短论文 4 页正文 + 不限参考文献 | 已记录到 `STATUS.md`；后续按长论文 8 页正文准备；不把 mentorship 当正式投稿 | 无 | 已核验 2026-12-07（STATUS 已补） |
| **D2** | P0 | OpenReview 直接投稿 | 在 https://openreview.net/group?id=eacl.org/EACL/2027/SRW 走 Direct Submission；匿名 PDF；长论文 8 页正文；camera 版跑 aclpubcheck；核对作者/学生身份/匿名仓库链接；12-15 AoE 前提交 | 投稿页面显示 submitted；PDF 页数/格式合规；匿名检查通过；提交回执保存 | D1, B7 | 未开始 |
| **D4** | P2 | Camera-ready 计划 | 录用后按 9 页正文准备（官网：录用后长论文给 9 页内容）；2027-01-19 前提交；补作者信息、致谢、最终格式 | 录用后再做；不影响本轮投稿 | D2 | 未开始 |

> 导师反馈回应/修改记录统一放在 C13（`MENTOR_FEEDBACK_RESPONSE.md`），这里不重复列任务。

**投稿完成定义**

- 12-15 前在 OpenReview 完成 Direct Submission；长论文 8 页正文 + 不限参考文献；匿名合规。
- 导师反馈回应单独存放，不冒充正式 rebuttal。
- 不把 mentorship 反馈当作正式审稿结果；正式投稿仍走 SRW 通道。

---

## 6. 交付前总检查

- [ ] 所有 `P0` 完成；`P1` 完成或明确写“本轮不做 + 原因”；`P2` 未做就写 `not_run`。
- [ ] `pytest tests/ -q`：207 passed。
- [ ] `scripts/make_paper_tables.py` 与 `scripts/plot_paper_figures.py` 重跑无 diff，或 diff 与预期一致。
- [ ] 英文 review PDF + camera PDF 都能编译；camera 版 `aclpubcheck` 为 `All Clear!`。
- [ ] 参考文献不再 `\footnotesize`；正文 11pt；长论文正文 ≤ 8 页，参考文献不限。
- [ ] 中文版 `xelatex` 能编译；摘要、表、图、结论与英文一致。
- [ ] 没有 `14 of the 60 NOUL errors`；没有“locked test was not run”之类过期句。
- [ ] 没有用 `results/v4_1/locked_test/` 调参/选特征/选阈值。
- [ ] 论文明确写 confirm 已被 inspect 过；没有把它说成全新盲测。
- [ ] `selection_dev` 与 `search_dev` 的对应关系写清；脚本参数没有传错。
- [ ] 新 JSON 没有 `Infinity`；never-switch 用 `null` + `never_switch: true`。
- [ ] 新结果 JSON 已登记 provenance；论文表/图只读 JSON。
- [ ] `REVISION_MATRIX.md`（若做）中每个 claim 都有证据；没有“无证据主张”。
- [ ] `MENTOR_FEEDBACK_RESPONSE.md` 逐条覆盖导师反馈，并给出修改位置。
- [ ] `STATUS.md` 追加了本轮日期小节；commit 信息具体；推送后核对 SHA。
- [ ] 12-15 前完成 OpenReview Direct Submission；长论文 8 页正文 + 不限参考文献。
