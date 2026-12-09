# REVISION_STATUS_2026-12-08.md — 当前阶段白话版

> 这是一份“给人看”的阶段说明，不是论文正文，也不是投稿回复。
> 当前仓库：`dbe62e3`（2026-12-08）。工作区干净，远端 `main` 与本地一致。
> 本轮只做文字整理；没有跑新实验，没有改论文源文件。
> 结论先说：**实验基本够用，论文还差最后一轮收尾，当前不能直接投稿。**

---

## 1. 一句话结论

- **实验 A0–A6 已完成**，不需要再为了“让进化算法赢一次”去补 96/192 次预算。
- **论文主体已经改到接近可投**：摘要、14/60 纠错、算法细节、CHOICE-only、A1–A6 结果、中文同步都做了。
- **但还有 4 个投稿级 blocker**：
  1. 正文约 8.27 页，超过 EACL SRW 长论文 8 页正文限制；
  2. NSGA-II 的“population 8”与代码实际“μ=4 个父代”不一致；
  3. 论文把 “132 comparisons / 120 policy comparisons” 写成了独立比较数量，实际只有 90 条不同记录、36 项真正统计检验；
  4. 中文 `fig_headroom` 图字号低于 7pt。
- 另外还有若干“会显得作者在夸大结果”的措辞要改（FinDVer +13.6、A5 −2.27、transfer 正负、A2/A3 0/8 等）。
- 正式投稿 D2 仍需作者本人在 OpenReview 完成，截止 **2026-12-15 AoE**。

---

## 2. 实验类：已经够用，不要再加实验

| 任务 | 白话状态 | 说明 |
|---|---|---|
| A0 协议冻结 | 完成 | `REVISION_PROTOCOL.md` + `protocol.json`；confirm 已说明是“看过的报告池” |
| A1 CHOICE-only | 完成 | 4 个 task×model，train/dev/confirm；CHOICE 只算 1 次调用 |
| A2 22 点网格 | 完成 | 21 个 `l<h` + never-switch；和 EA 用同一个 J |
| A3 精确枚举 | 完成 | 每个单元 1,830 个区间 + never = 1,831 个候选 |
| A5 文本特征 | 完成，但范围有限 | 只做了 5 个长度类特征、3 个低容量学习器；没做隐层表示 |
| A6 统计 | 完成 | 5,000 次分组 bootstrap + Holm；235 个测试 |

### A6 的真实数字（白话）

- JSON 里有 **132 条比较记录**，但：
  - **42 条是重复记录**（oracle 与 selected 相同、或同一条比较出现两次）；
  - **90 条是不同记录**；
  - **只有 36 条是真正进入统计推断的检验**；
  - 这 36 项集中在 **8 个 cell×split 区块**，不是 36 个独立实验。
- **所有 macro-F1 比较都没有通过 Holm**（0 个）。
- **只有 1 个负向 J 结果通过 Holm**：CodeXGLUE/Vela dev，GA seed 41，J = −0.0751 [−0.1521,−0.0358]；其中约 0.039 是“多调用一次”的成本，不是准确率下降。
- FinDVer 只有 **16 个 report group**，样本很小，区间会很宽。

### A4 为什么不再跑 96/192

不是因为“懒得跑”，而是因为 **A3 已经把 band policy 类在训练池上枚举完了**。再给 GA 96 次预算，只是在同一个类里多抽几个候选，不能超过已经找到的训练池精确最优；而 A3 已经说明这个训练池最优在留出池上不迁移。

论文里要补一句白话：

> “我们没有继续加 96 次 GA，因为 A3 已经穷举了这个 band 类的全部训练池候选；剩下的问题是所选 band 跨池不迁移，不是同一个类里还有没搜到的候选。”

同时要限定：

- A3 证明的是 **band 类**的训练池最优；
- **不能**说“所有路由策略都没有信号”；
- 只能说“train-selected band 的迁移能力有限”。

### A5 的范围要写死

- 现在只证明：**简单、部署时可获得的文本长度特征，没有显示稳定的增量效用。**
- **不能**写：所有非概率特征都没用、模型表征没用、utility 不可预测。
- hidden states / 模型内部表示 / 跨任务联合预测都没有做；这是范围限制，不是负结果。

### A7/A8

- A7（旧 locked test 的 CHOICE-only）：本轮不做；旧 locked test 是 2-call 成本口径，不适合直接拿来比 1-call。
- A8（真实延迟/Jev）：本轮不做；需要 API/预算，论文成本项是调用次数。
- 这两个不需要变成投稿 blocker。

### 一个小代码健壮性问题（不影响当前结果）

`scripts/analyze_signed_utility.py` 仍然直接 `float(noul_p)`；当前缓存没有 NaN/Inf/None，所以不影响已报告结果。建议以后统一走 `clean_p`/fail-closed，补一个测试，但**不是本轮投稿 blocker**。

---

## 3. 审稿人 10 条：到底解决没有

| # | 审稿人意见 | 白话判断 | 现在的情况 |
|---|---|---|---|
| 1 | 摘要太难懂、动机不清 | ✅ 解决 | 摘要 222 词重写，黑话删了 |
| 2 | `14 of the 60 NOUL errors` 错 | ✅ 解决 | 改成 14/27、15/33、14/60、15/60、−1/−1.7pp |
| 3 | 创新性不如 cascades / learning-to-defer | ✅ 解决 | Related Work 明确“前人已说明会失效”，贡献改成测量/分解 |
| 4 | GA/ES/NSGA-II 细节不足 | ✅ 解决 | 表 1 补齐 population/初始化/选择/交叉/变异/停止；seeds 与 population 分开 |
| 5 | 24 预算太小、应做简单确定性搜索 | ✅ 解决 | 22 点网格 + 1,831 精确枚举；24=22+2、exact 覆盖该类、48 探针已写明 |
| 6 | oracle/headroom 不直观 | ✅ 解决 | 表注 + 正文解释“上界、不可部署” |
| 7 | 特征只有单一概率 | ⚠️ 部分解决 | B1/B2/B3 + 双头已做；唯一正区间 exact p=0.125，B5 0/3，仍属探索性 |
| 8 | 缺 CHOICE-only 单调用基线 | ✅ 解决 | Method 说明 CHOICE 不依赖 NOUL；A1 是 1 call/row |
| 9 | 参考文献字号偏小 | ✅ 解决 | 显式 `\footnotesize` 删了；现在是 ACL 模板默认 10pt（不是正文 11pt） |
| 10 | confirm/命名/Infinity/NSGA 目标/A4-A7-A8 | ✅ 解决 | 都已写清；deadline 与 not_run 状态已同步 |

**总结：9 条解决，1 条部分解决（7），0 条未解决；第 7 条不要写成 SOLVED。**

---

## 4. 四个投稿级 blocker（白话）

### Blocker 1：正文超过 8 页

- 现在正文约 **8.27 页**；Conclusion/Limitations 延伸到第 9 页，References 从第 9 页开始。
- EACL SRW 长论文：**8 页正文 + 不限参考文献**；录用后才变 9 页。
- `aclpubcheck --paper_type long` 的内部标准是 9 页，所以它的 “All Clear” **不能证明**满足 8 页。
- 建议实际删 **0.4–0.5 页**，不要只删 0.27 页，留一点余量。

### Blocker 2：NSGA-II population 写错

- 论文和表写：`population 8; μ=4; λ=8`。
- 代码实际：初始化 **μ=4 个父代**，每代 **λ=8 个子代**，每代保留 4 个父代；传入的 `population=8` 在 `mu` 给定时没有真正用于初始化。
- 不需要重跑实验；改论文即可：
  - 英文/中文 Method：`NSGA-II uses μ=4 parents and λ=8 offspring`
  - 表：`μ=4 parents, λ=8 offspring`
  - 停止条件写：`24 unique evaluations, at most 3 generations; the budget may truncate the last generation`
- 同步 `scripts/make_paper_tables.py` 的算法表生成函数。

### Blocker 3：比较数量 overclaim

- 现在写：`132 comparisons (120 policy + 12 utility-feature)`。
- 实际：
  - 132 条记录；
  - 42 条重复；
  - 90 条不同记录；
  - 36 项真正 inferential tests。
- 应改成：
  > `132 comparison records: 90 unique, 42 duplicates; 36 inferential tests in eight cell–split blocks.`
- 摘要里 `120 policy comparisons` 也要改成 `120 policy rows (36 inferential)` 或类似说法。
- 不能把 132/120 说成 132/120 个独立实验。

### Blocker 4：中文 Headroom 图字号太小

- 源图 `fig_headroom.pdf` 的 tick 是 7pt、annotation 6.5pt；中文插入时又缩放，实际变成 **tick 6.06pt、annotation 5.63pt**。
- B10 要求 ≥7pt；现在没通过。
- 建议把源图字号提高到 8.5pt 以上，重新生成 `paper/acl/figures/fig_headroom.pdf`，再编译中文检查**实际 PDF**，不要只看 Matplotlib 源码。

---

## 5. 论文文字：C12 必须逐条改的地方

| 现在写的 | 应改成 | 为什么 |
|---|---|---|
| `Across 132 comparisons (120 policy plus 12 utility-feature)` | `132 comparison records: 90 unique, 42 duplicates; 36 inferential tests in 8 cell–split blocks` | 132 不是 132 个独立比较 |
| FinDVer/Laya `is a real accuracy-level repair signal` | `an unadjusted, single-pool accuracy estimate` | 它没有做多重比较校正，也只是一个池；macro-F1 区间跨零 |
| `The only raw interval that excludes zero` | `The only cost-adjusted interval that excludes zero` | −2.27 是 cost-adjusted；同一 net Δ、不同 switch 数，纯成本 |
| `No off-diagonal transfer is positive` | `7/24 off-diagonal point estimates are positive, but none is significantly positive; 4/24 are significantly negative` | 有 7 个正点估计，只是不显著 |
| `0/8 each` | 同时披露 `A2 4/8`、`A3 3/8` 的预测与固定策略完全相同 | 不能把这 16 个都当非退化证据 |
| `1,831 band policies` | `1,831 candidates per task–model cell` | 每个单元各 1,831 个 |
| 未提 A4 | 加一句：A3 已穷举 band 类，所以不再加 96 次 GA；剩下是迁移问题 | 把 `not_run` 变成有理由的决定 |
| Figure 1 没在正文引用 | 在 Method 加 `Figure~\ref{fig:pipeline}` | 图不能被“晾着” |
| Table 3 没有 fixed-switch 行 | 加一行 `Fixed switch (2 calls)`，或 caption 明确写 `Fixed switch = Choice with two calls` | 正文说比较了它，表里却没有 |
| `Headroom` 没说是 macro-F1 的更好固定动作 | 加 `the better fixed action by macro-F1` | F-V 按 accuracy 和按 macro-F1 的“更好动作”不同 |
| `seed`/`ga_seed`/5-seed/3-seed | 说明 5-seed 主报告、3-seed 是敏感性；唯一 code_laya 正向来自 seed 73 | 避免“seeds 混用”的误解 |

---

## 6. C13 导师反馈回应文件：要改的三处

`MENTOR_FEEDBACK_RESPONSE.md` 已经存在，但有三处说法不准确：

1. **“references now use body 11pt”**  
   实际：删除了 `\footnotesize`，参考文献按 ACL 模板是 **10pt**，正文 11pt。应写“没有显式缩小，遵循 ACL 模板默认字号”。

2. **“content ≤8 pages”**  
   当前实测正文约 **8.27 页**，还没压到 8 页。最终重编译确认后再写，或者先写“目标 ≤8 页，待最终压缩”。

3. **“Repository baseline af21077”**  
   要区分三个 SHA：
   - 送审稿基线：`9076e5d`
   - 实验协议基线：`9c010898`
   - 修订后 PDF 快照：当前 `dbe62e3`（或最终压缩后的 commit）  
   不要用一个 “repository baseline” 混过去。

---

## 7. 任务状态总表（建议按这个更新 tracker）

| 类别 | 任务 | 最新判断 |
|---|---|---|
| 实验 | A0–A3、A6 | 完成 |
| 实验 | A5 | 完成，但只限文本长度特征 |
| 实验 | A4 | not_run，理由可接受（A3 已穷举 band 类） |
| 实验 | A7、A8 | 本轮不做 |
| 结构 | B2、B3 | 完成 |
| 结构 | B4 | **要修 NSGA-II μ/λ** |
| 结构 | B5 | 生成链已做，表要补 fixed-switch 行/说明 |
| 结构 | B6 | 清理旧 appendix（英文仍有“locked test was not run”） |
| 结构 | B7 | **页数 blocker** |
| 结构 | B8 | 内容已完成，tracker 要更新 |
| 结构 | B9 | 中文主体已同步，等中文字号修完再终验 |
| 结构 | B10 | **中文图字号 blocker** |
| 文字 | C1–C8 | 基本完成 |
| 文字 | C9、C10 | 内容已更新，tracker 要同步 |
| 文字 | C11 | 最后一轮通篇润色，待做 |
| 文字 | C12 | **必须做：上面的数字/口径/transfer/比较数量** |
| 文字 | C13 | 文件已建，需修三处描述 |
| 投稿 | D1 | 已核验 |
| 投稿 | D2 | 作者手动 OpenReview 提交 |

---

## 8. 建议顺序（不要再开新实验）

### 第一优先：事实与统计口径

1. 修 NSGA-II μ/λ（英文/中文/表/生成器）。
2. 修 132/90/36、FinDVer +13.6、A5 −2.27、transfer、0/8、1,831/cell。
3. 修 C13 三处描述。

### 第二优先：结构与图表

4. 正文压缩 0.4–0.5 页，重新编译确认 ≤8 页。
5. 补 fixed-switch 行/说明。
6. 提高中文 Headroom 图字号，重生成并检查中文 PDF。
7. 引用 Figure 1；清理旧 appendix。

### 第三优先：状态与文字

8. 更新 `REVISION_TASKS.md`、`STATUS.md`（当前它们还写 paper phase next / B8/B9 未开始）。
9. C11 全文润色；C12 最终 claim audit。

### 第四优先：验收与提交

10. 重编译英文 review + camera；重编译中文。
11. 跑 `pytest` + `aclpubcheck`；核对 8 页正文；匿名检查。
12. D2：作者本人在 OpenReview 提交，截止 **2026-12-15 AoE**（巴黎时间约 12-16 12:59）。

---

## 9. 本轮边界

- 本轮**没有跑实验**。
- 本轮**没有改论文源文件**。
- 本轮只新增/更新这份阶段说明。
- 当前仓库仍是 `dbe62e3`，不是最终投稿版本。

---

## 10. 证据来源

- 四个子智能体审计：代码/可复现性、实验结果、审稿人覆盖、论文生产格式。
- `results/v4_1/final/revision_stats.json`
- `results/v4_1/final/choice_only_baseline.json`
- `results/v4_1/final/grid_22.json`
- `results/v4_1/final/exhaustive_band.json`
- `results/v4_1/final/utility_text_features.json`
- `paper/acl/main_camera.pdf`、`paper/acl_zh/main.pdf`
- `MENTOR_FEEDBACK_RESPONSE.md`、`REVISION_TASKS.md`、`STATUS.md`

---

## 11. 2026-12-08 后续修复（审计后）

上面第 4–6 节列的 blocker 已在本轮修完：

1. **正文页数**：删减并压缩正文后，英文正文恰好 8 页，References 从第 9 页开始；`main.pdf` 共 10 页。
2. **NSGA-II 描述**：英文/中文 Method、`tab_algorithms` 与生成器均改为“$\mu=4$ 个父代、$\lambda=8$ 个子代”，停止条件写“24 次唯一评估、最多 3 代、预算可截断”。
3. **比较数量**：改为“132 条记录 = 90 条不同 + 42 条重复；36 项可推断检验，分布在 8 个 cell–split 区块”。
4. **中文图字号**：`fig_headroom` 源字号提到 8.5pt；中文 PDF 实测 7.28pt，达到 ≥7pt。
5. **其他 claim**：FinDVer +13.6 改为“未校正、单池准确率估计”；A5 −2.27 改为“成本调整区间”；transfer 改为“7/24 点估计为正、0 显著正向、4/24 显著负向”；A2/A3 的 0/8 同时披露 4/8、3/8 预测与固定动作相同；1,831 改为“每单元”。
6. **表格与图**：Table 4 增加 `Fixed switch` 行，caption 写明两次调用、每单元 1,831 个候选；Method 引用 Figure 1；删除与正文重复的 ProcessBench 表（数字保留在正文）。
7. **C13 回应文件**：参考文献字号改为“ACL 模板默认 10pt，正文 11pt”；正文页数改为“已验证 8 页”；区分送审稿基线 `9076e5d`、实验协议基线 `9c010898` 与当前快照。
8. **状态文件**：`REVISION_TASKS.md`、`STATUS.md` 已同步；英文 appendix 的旧 locked-test 句子已改。
9. **A5-B 特征增量实验**：新增结构/词汇、16 维 LSA、两个模型的输入隐状态 PCA、精确组符号翻转、Laya 截断重拟合与 B5 双头；24 个事后比较中 17 个退化/仅切换，七个非退化（两个涉及全切换臂）中唯一准确率相关区间为描述性（FinDVer/Laya B2 LSA，3/16 组，精确 p=0.125）；Laya 去截断重拟合（37/37/32）仍跨零（p=0.34）；B5 在 CodeXGLUE/Vela 不可识别，其余无增量。第 7 条应记为 ADDRESSED/PARTIAL，而非 SOLVED。

仍剩余的唯一投稿动作：**D2，作者本人在 OpenReview 提交**（截止 2026-12-15 AoE）。第 7 条保持 **ADDRESSED / PARTIAL**，不要写成 SOLVED；原因是唯一准确率相关正区间 exact p=0.125、B5 0/3 通过验收、Laya 私有接口/截断。
