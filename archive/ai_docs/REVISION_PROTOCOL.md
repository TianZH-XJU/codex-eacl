# REVISION_PROTOCOL.md — A1–A6 补充实验冻结协议（v2）

> 创建：2026-12-07（UTC）
> 仓库基线：`9c010898c2537bc3429fe2185b614095b2042a1f`
> 适用范围：`REVISION_TASKS.md` 中 A1（CHOICE-only）、A2（22 点网格）、A3（穷举 band）、A5（轻量文本特征）、A6（统计）。
> 本协议先于结果冻结；在看到任何新 confirm 结果后，不修改池子、特征集、阈值选择规则或主指标。

## 1. 数据池

| 逻辑名 | 实际 cache/API 名 | 用途 |
|---|---|---|
| search_train | `search_train` | 拟合/搜索/选 band |
| selection_dev | `search_dev` | 选一次模型/阈值/策略 |
| confirm | `confirm` | 冻结后只报告 |

- `paper/acl/sec_design.tex` 已写明 confirm 在分析中 inspect 过；本轮只把它当冻结后的留出报告池，不再称其为全新盲测。
- `locked_test` 已消耗；本轮不读取、不调参、不选特征。
- 四个单元：`code_laya`、`code_vela`、`findver_laya`、`findver_vela`。
- 文件：
  - train：`results/v4/evolution/cache_train_<cell>.json`
  - dev：`results/v4/evolution/cache_<cell>.json`
  - confirm：`results/v4/evolution/cache_confirm_<cell>.json`

## 2. 标签映射

- CodeXGLUE：`gold=True` 表示 `vulnerable`；`switch_choice` 的 `vulnerable` → 1，`secure` → 0。
- FinDVer：`gold=True` 表示 `supported`；`switch_choice` 的 `supported` → 1，`not_supported` → 0。
- 所有映射都要和缓存里的 `switch_correct` 对账；若 `switch_choice` 缺失/未知，按错误计，并记录 `label_check`。
- 逐行 signed Δ：`Δ_i = 1[Choice_i correct] - 1[Noul_i correct] ∈ {-1, 0, +1}`。

## 3. 指标与目标函数

- 主指标：macro-F1；次指标：accuracy、balanced accuracy。
- 成本：`calls_per_row`；固定单动作（NOUL-only / CHOICE-only）= 1；固定 NOUL→CHOICE = 2。
- 搜索目标：`J = macro-F1 - 0.05 * (calls_per_row - 1)`。
- A2/A3 必须和 GA/ES 使用同一个 J；不能 EA 优化 macro-F1、网格只优化 accuracy。
- 报告每个候选/策略的 macro-F1、accuracy、calls/row、switch 数、J。

## 4. 选择规则

- A1：CHOICE-only 与 NOUL-only 都按 1 call/row 比较；同时报告每个池的“描述性最佳固定单动作”，并冻结 train 上选出的最佳固定单动作用于 dev/confirm 的 GA 对比。
- A2：22 个候选（21 个 `l<h` + never-switch），在 search_train 上按 `(J, macro-F1, accuracy, -calls, -switches)` 选一个，冻结后跑 dev/confirm。
- A3：对 search_train 所有不同 `noul_p` 排序，枚举 `[p_i,p_j], i≤j`，最多 1,830 个非空区间 + never-switch = 1,831 个候选；包含单点区间、处理重复概率；同样在 train 上选一个，冻结后跑 dev/confirm。A3 不是 budget-matched。
- A5：只在 search_train 上做 group-aware 3-fold OOF；在 selection_dev 上选阈值；在 confirm 上冻结评估。特征只用输入文本/任务可部署信息，不用 Choice 输出、`switch_correct`、`switch_choice` 或 gold。
- A6：所有关键比较用 paired group bootstrap（5000 次，group 单位：函数哈希/report）；区间跨零不写“显著”。

## 5. 本轮不做的实验

- A4（预算 96）暂不启动；先看 A2/A3 结果。现有 48 结果只有 CodeXGLUE/Vela、3 seeds、train、mutation=0.1，不能支持广泛结论。
- A7（locked-test CHOICE-only）本轮不做；旧 locked test 只允许描述性、事后分析。
- A8（真实延迟/Jev）本轮不做。

## 6. 输出路径

- A1：`results/v4_1/final/choice_only_baseline.json`
- A2：`results/v4_1/final/grid_22.json`
- A3：`results/v4_1/final/exhaustive_band.json`
- A5：`results/v4_1/final/utility_text_features.json`
- A6：`results/v4_1/final/revision_stats.json`
- 所有脚本的 smoke 输出写到 `results/v4_1/revision/smoke/`，不覆盖正式结果。

## 7. 失败与回退

- 如果 CHOICE 标签映射与 `switch_correct` 不一致：停止，先修正映射/缓存，不进入全量实验。
- 如果 A3 的 train-selected band 在 dev/confirm 失败：只能写“train-selected band 难迁移”，不扩大到“所有路由策略没信号”。
- 如果 A3 在留出集更好：停止写作，先改写主结论。
- 如果 A5 需要新缓存/隐层：先估算 CPU 时间与内存；没有预算就写 `not_run`，不要用文本特征冒充模型表征。

## 8. 当前状态

- A0：完成（本文件 + `results/v4_1/revision/protocol.json`）。
- A1–A6：未开始。
- 模型调用：0。

## 9. Addendum 2026-12-07（全量运行前冻结）

- A2/A3 的确定性 tie-break 顺序冻结为：先比 `J`，再比 macro-F1、accuracy、**更少 calls/row**、更少 switches/row、never-switch 优先、更窄的 band、较低的 hi、较低的 lo。
- 该规则只用于 train 上完全同分候选的规范化；不看 dev/confirm，不构成调参。
- A1 的 GA 对比同时报告 macro-F1 和 J；headline flag `any_ga_beats_best_fixed` 使用 J（`scalar`），macro-F1 版本单独命名。
- 该 addendum 在本次全量 A1–A3 运行之前写定；若之后修改，必须记录日期与理由。

## 10. Addendum 2026-12-07（A5 全量运行前冻结）

- A5 arms 冻结为三支：`prob`（p、|p−0.5|、熵，控制臂）、`text`（仅输入文本长度特征，描述性）、`both`（prob+text，主增量臂）。
- 主比较是 `both_minus_prob`：同一 model class（logreg3/tree3/ridge）下，confirm cost-adjusted net utility 的 paired group bootstrap；同一 group 重采样、两个 mask 同时评估；5000 次，seed 17。A6 若把它作为 family 使用，需要 Holm。
- `text` 臂只作描述，不用它单独宣称“文本有/无信号”。
- 文本特征只含长度类信息；不含 task/model one-hot、类别先验、项目 ID、Choice 输出、`switch_correct`、`switch_choice` 或 gold。
- 该 addendum 写于 A5 全量（四 cell）运行之前；此前只跑过单 cell smoke 验证代码，未根据 smoke 结果改特征或模型。
- confirm 已被 inspect；A5 仍只把它当冻结后的报告池。

## 11. Addendum 2026-12-08（seed 扩展与重跑说明）

- A1 的 GA 对比使用 5 个 seed：17/23/41/59/73。59/73 来自 2026-11-01 已冻结的 `ga5_*.json` GA 基因组，不是根据 confirm 选的。**5-seed 为主报告**；`summary_3seed_*` 同时给出 17/23/41 子集作为敏感性分析，避免“唯一 code_laya 正向来自 seed 73”被隐藏。
- A2/A3 是确定性的，不使用 seed。
- 此 addendum 写于 A0–A5 全量结果之后、A6 全量之前；不改变任何选择规则或 confirm 使用方式。
- A4 暂不启动：A3 已在 band 类内找到 train 精确最优且不迁移；96-budget GA 不能改进该类，故不把预算问题留成未解释项。
- A7/A8 本轮不做，状态记为 `not_run`。
