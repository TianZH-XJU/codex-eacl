# AGENTS.md — EACL 2027 SRW 论文修改与补充实验

> 接手任务：修改论文 **When Evolutionary Routing Fails: Action Complementarity and Utility Prediction in Structured Decision Models**（EACL 2027 SRW Presubmission Mentorship, Submission 26），并按 2026-12-04 官方审稿意见补充实验。
>
> 审稿意见晚于仓库最后一次提交（`9076e5d`，2026-11-03）；**目前稿子还没有任何审稿修改落地**：摘要仍是被点名的黑话版，`14 of the 60 NOUL errors` 仍在，参考文献仍是 `\footnotesize`。不要假设审稿意见已经被处理。
>
> 本文件是当前任务的约束与背景说明；**可执行任务清单（实验类 / 论文结构类 / 论文文字类）见 `REVISION_TASKS.md`**。`README.md`、`STATUS.md`、`docs/`、`final-plan.md` 里的旧计划/旧数字只作背景，不是当前 TODO。`STATUS.md` 是实验日志（最后更新 2026-11-02），不是待办列表。

## 0. 环境与入口

- 真实仓库根目录：`C:\Users\32085\Desktop\codex-eacl-main\codex-eacl-main`（外层只是壳）；所有命令在根目录执行。
- Windows + PowerShell。用 `.\.venv\Scripts\python.exe`，不要用系统 `python`（那是 miniconda）。README 里的 `source .venv/bin/activate` 是 Unix 写法，Windows 直接调 venv 里的解释器。
- Python 3.12.12；torch 2.14.1+cpu；CUDA 不可用；2 线程；峰值内存 < 3.5 GB；一次只驻留一个模型。
- 当前可收集 **207 个测试**，全量 `pytest` 约 17 秒通过。没有项目级 lint/typecheck 配置；测试就是门槛。
- 英文论文：`paper/acl/main.tex`；中文审阅版：`paper/acl_zh/main.tex`。正文 **6 个一级章节，没有二级标题**（作者明确要求，现有稿已遵守）；不要加 `\subsection`。
- `paper/acl/appendix.tex` 和 `paper/acl_zh/appendix.tex` **没有被 `main.tex` include**；改它们不会进 PDF。英文 appendix 里仍有 “The locked test was not run” 的过期句子，不要从 appendix 抄文字。
- 英文版当前实际进入 PDF 的表只有 4 个：`tab_complementarity`、`tab_predictability`、`tab_locked`、`tab_processbench`；中文版是 `tab_complementarity`、`tab_predictability`、`tab_search`、`tab_processbench`（没有 `tab_locked`）。`tab_models/native/calibration/boundary.tex` 只服务未 include 的 appendix。加表时必须改 `main.tex` 或对应 `sec_*.tex`，否则不会显示。
- 脚本大多用相对路径或 `ROOT`，并把 `src/`、`scripts/` 插进 `sys.path`；统一从仓库根目录跑，不要在别的目录直接跑 `python src/...`。
- 模型 pin 在 `configs/v4/models.yaml`：Laya source `b9fe351`、checkpoint `7b928d8`，Vela `d6f03aa`。不要换 revision 或重新下载。

## 1. 不可违反的约束

1. **模型冻结**：不微调 Laya/Vela；只改推理策略、特征和评估。
2. **CPU-only**：不调用 CUDA；记录线程数。
3. **不编造结果**：论文每个数字必须来自已提交的 JSON/缓存；没跑就写 `not_run`/`blocked`，不要用代理数字补洞。
4. **测试集已消耗**：`locked_test` 在 2026-11-02 一次性跑过。不要用 `results/v4_1/locked_test/` 调参、选特征、选阈值；也不要把新策略在旧 locked test 上的结果叫“预注册 locked test”。新方法只走 `search_train -> selection_dev -> confirm`；若确实要新的最终测试，先冻结新协议并明确标注为新的确认性运行。
5. **confirm 只报告**：`selection_dev` 选模型/阈值；`confirm` 冻结后只评估一次。反复看 confirm 再改，它就不是 confirm 了。`configs/v4/protocol_v4_1.yaml` 里 `locked_test: blocked_until_confirm_freeze` 也是过期状态，以 `STATUS.md` 和 `results/v4_1/locked_test/` 的实际记录为准。
6. **不泄露**：`switch_correct`、`switch_choice`、gold、Choice 输出都是事后信息，不能当路由特征。CodeXGLUE 按函数文本哈希分组，FinDVer 按 report，ProcessBench 按 problem；新数据池必须跑 `assert_disjoint_pool`。
7. **成本诚实**：缓存重放便宜 ≠ 部署延迟；调用次数、缓存构建、搜索成本分开记。`calls_per_row` 的基准是“总是先调用 NOUL”；加 CHOICE-only 时按 1 次调用记，不要沿用 2 次的旧口径。
8. **不提交大文件**：模型权重、原始数据、`.venv`、`external/`、大缓存不进 Git；只提交小 JSON、脚本、表和图。
9. **本地执行**：所有实验在本机 Windows 跑；不要重建 GitHub Actions/云端安装、下载或推理流程。GitHub 只做源码备份。
10. **aclpubcheck 不等于格式正确**：它没抓到参考文献字号，审稿人抓到了。

## 2. 审稿意见（2026-12-04）与修改优先级

审稿人 Bruno Emanuel Martins 明确肯定：多数据集/多模型、budget-matched random search、group-aware 划分、置信区间、独立测试、透明报告负面结果。修改时保留这些优点，不要为了“正面结果”改口径。补实验的目的是排除替代解释（搜索不够、特征不够、成本口径不公平），不是把负结果包装成正结果；如果新实验真的出现正向，再据实改写。

审稿人的具体点对应下面的条目：摘要/术语 3–4；`14/60` 纠错 1；参考文献字号 2；oracle/headroom 4；算法细节 5；CHOICE-only 6；预算/网格 7–8；特征 9；创新性定位 10。

建议顺序：1 → 2 → 6 → 7 → 8 → 9 → 5 → 4 → 3 → 10 → 编译/验收。先做不依赖新模型调用的，再决定是否要新缓存。

### P0-A 先修正确性与格式（不改结论）

1. **修正 `14 of the 60 NOUL errors`。**
   - 位置：`paper/acl/sec_results.tex:8-12`、`paper/acl/sec_intro.tex:38-41`，以及 `paper/acl_zh/sec_results.tex`、`sec_intro.tex` 对应句。
   - 事实：CodeXGLUE/Laya 训练池 n=60，NOUL 正确 33、错误 27；Choice 修复 14、破坏 15、净 −1。
   - 写法：`Choice repairs 14 of 60 rows (23.3%) and breaks 15 (25.0%), a net loss of 1 row (-1.7 pp); among the 27 NOUL errors it repairs 14 (51.9%).`
   - 不要写 “14 of the 60 NOUL errors”：60 是整个训练子集，不是 NOUL 错误数。审稿人说的 89–91 行对应 intro 的 14/15 句，454–455 行对应 results 的 60/14 句；当前文件已改版，**按句子找，不要按行号找**。
2. **参考文献字号（ACL 红线）。**
   - `paper/acl/main.tex:80-81` 仍是 `{\footnotesize \bibliography{references}}`。删掉 `\footnotesize`，让参考文献用正文 11pt。
   - 不要用缩字号、改页边距省页数；重建 `main.pdf` 和 `main_camera.pdf`，对 camera 版跑 aclpubcheck。参考文献变长可以接受，先核对 EACL 2027 SRW 当前页数规则（https://2027.eacl.org/calls/srw/）。
   - 潜台词：缩参考文献字号是 ACL 格式红线，严重时可能 desk reject；`aclpubcheck` 的 All Clear 不能替代人工检查。
3. **摘要重写（不要逐句修补，直接重写）。**
   - 当前摘要仍含 `gross repair opportunities`、`confirm cells`、`signed incremental utility`、`locked test`、`band policy class`；审稿人明确说 “particularly difficult to follow”。
   - 顺序：问题（结构化决策模型 + 路由直觉）→ 关键区别（当前答案的概率 ≠ 另一动作的增量价值）→ 做法（2 模型 × 3 任务；互补性、可预测性、搜索）→ 结果（有逐行修复，但净收益稀疏；预测弱；搜索无稳定优势；校准不创造信号）→ 含义（先测净互补性和动作价值可预测性，再建路由器）。
   - 术语首次出现给人话定义；不要在摘要用只有读完全文才懂的词。目标 200–230 词，避免破折号和机械排比。
4. **直观解释 oracle / headroom / net repair / confirm / locked test。**
   - oracle：假设能看到 gold、逐行挑正确动作的“上帝视角”上界，不可部署。
   - headroom：oracle 准确率减较好固定动作准确率；“完美路由器最多能拿多少”，不是“学到的路由器能拿多少”。
   - net repair：repair 数减 harmful switch 数（行数或百分点）。
   - confirm cell：一个 task×model 的留出报告单元，不是“已经确认过的单元”。
   - locked test：协议冻结后只跑一次官方 test 行，不是“锁住的训练集”。
   - 在 `sec_design.tex:42-53` 和 `sec_results.tex:6-32` 第一次出现时解释，不要只放附录。
5. **算法细节表（审稿人明确列出的可复现性缺口）。**
   - 要写：population、初始化、选择、交叉/变异概率与算子、停止条件，以及 “seeds 是不是 population”。
   - 当前默认值（优先写进 Method 的表；若用 appendix，必须把 `\input{appendix}` 加进 `main.tex`，否则不会显示。以 JSON 的 `gens_effective` 为准）：
     - GA：population 8，requested generations 3，elitism 1，tournament size 3，uniform crossover 0.8，per-gene mutation 0.2（`lo/hi` 用 Gaussian σ=0.1，`use_second` 位翻转），初始化 `lo,hi~U(0,1)`、`use_second~{0,1}`。预算 24 时 `gens_eff = min(3, (24-8)//(8-1)) = 2`，**实际只跑 2 代**。
     - ES：`(μ+λ)`，μ=4，λ=8，σ=0.15，`use_second=1` 固定，最多 50 代，按 unique-eval 预算停。
     - NSGA-II：population 8，generations 3，μ=4，λ=8，crossover 0.8，mutation 0.2；二分类目标 accuracy + negative call cost，ProcessBench 目标 selective accuracy + coverage。
     - seeds 17/23/41 是独立重复；5-seed 扩展加 59/73。**seeds ≠ population**，审稿人专门问了这一点。
   - 代码位置：`src/evolution/{ga,es,nsga2}.py`、`scripts/run_policy_evolution.py`、`scripts/run_nsga2.py`。改代码后同步表。

### P0-B 补实验（先做离线、零模型调用的）

6. **CHOICE-only 基线（审稿人专门要求）。**
   - 现在固定 CHOICE 仍先付一次 NOUL，成本 2 calls/row；审稿人要求“直接执行 CHOICE、只付 1 次调用”的基线，并说明 CHOICE 是否依赖 NOUL。
   - 不需要新模型调用：每个缓存行都有 `switch_correct`；`Choice-only accuracy = mean(switch_correct)`，binary macro-F1 可由 `switch_correct + gold` 重建（正确时 pred=gold，错误时 pred=1−gold），成本记 1 call/row。
   - 当前 adapter 的 Choice 问题是独立 typed question，不读取 NOUL 输出，所以 1-call 基线在接口上成立；论文要明确写这一点。若以后改模板，要重新确认依赖关系。
   - 报告四个 cell × train/dev/confirm 的 accuracy、macro-F1、calls/row；和 NOUL-only、fixed switch-only（2 calls）、GA 策略放同一张成本表。不要沿用旧成本口径把它算成 2 calls。已有 locked-test 缓存也可补算 CHOICE-only 作为描述性对照，但不能据此再选任何东西。
   - 潜台词：固定 CHOICE 付两次调用，成本比较不公平；如果 CHOICE 能独立跑，必须给单调用基线。
7. **确定性网格 / 穷举搜索（最尖锐的方法论质疑）。**
   - 审稿人算过：`l,h ∈ {0,0.2,0.4,0.5,0.6,0.8,1.0}`，满足 `l<h` 的组合 `C(7,2)=21`，加 never-switch = **22 次评估**，比 24 预算还小。
   - 必须补：22 点网格 + 细网格（步长 0.05/0.01）+ exhaustive breakpoint search（把所有观测到的 `noul_p` 当切点枚举区间；n=60 时至多 `60×61/2 = 1,830` 个区间，仍是秒级）。这是 band policy 类在训练池上的**精确最优**。
   - 目的不是“多一个 baseline”，而是消除“EA 没搜到”的混淆：如果确定性穷举在 train 上最优的 band 在 dev/confirm 也不优于固定动作，结论就从“EA 失败”升级为“band 类本身没有可迁移信号”。
   - 预算匹配，记录 unique evaluations；train 选出的 band 冻结后应用到 dev/confirm；不要用 confirm 选网格。若穷举在留出集上真的更好，必须改写结论，不能只加表。
   - 潜台词：策略空间只有两个阈值 + 一个开关，24 次评估的 EA 没有说服力；确定性方法可能直接找到最优。
8. **预算 24 的合理性 + 更大预算。**
   - 审稿人认为 24 次偏小且任意；缓存评估便宜，应加 48/96/192。
   - 现有 48 探测已显示 GA 实际只用 22/17/23 个 unique（`results/v4_1/evolution/evo_train_code_vela_b48.json`、`ga_b48_significance.json`）；继续加预算时同样记录 realized uniques、best-so-far、是否早停。
   - 旧 `configs/evolution.yaml` 把 96/192 移除了，理由是 48 没有持续增益；审稿人现在明确要求更大预算。把它定位为“审稿人要求的边界检验”，不是重新调参；若不做，要在 response 里解释 48 已是 ceiling，并给出 realized uniques 证据。
   - 如果更大预算仍无优势，写成“预算不是 binding constraint”的边界检验；不要只加预算不报 unique 使用率。
9. **效用预测器加特征（审稿人认为表 2 只证明了 probability-only 的局限）。**
   - 当前特征只有 `p`、`|p-0.5|`、熵，都是同一标量的函数；审稿人说得对：这只能说明“概率不够”，不能说明“效用不可预测”。
   - 加部署时可见、且不依赖 Choice 结果的特征：文本长度/词数/token 数、任务与模型 one-hot、类别先验、CodeXGLUE 函数长度/项目元数据、FinDVer claim/evidence 长度、ProcessBench step 数/margin；可选 TF-IDF + 正则化 LR。
   - 用隐层表示必须来自**第一次 NOUL 调用**，且不能含 Choice 输出/gold；当前缓存没有隐层，需要新前向/新缓存，先估 CPU 时间和内存，再决定是否做。
   - **绝对不能**把 `switch_correct`、`switch_choice`、gold 当特征；那是标签泄漏。也不要做完文本特征就宣称“测试了模型表征”。
   - 口径不变：group-aware 3-fold OOF on `search_train` → dev 选阈值 → confirm 冻结评估；报 OOF Spearman、repair AUROC、confirm raw/cost-adjusted net utility。若新特征仍无稳定提升，明确写“probability-only 瓶颈”，并把它作为贡献。
   - 潜台词：所有特征都来自同一个标量，表 2 只是 probability-only routing 的局限，不是“增量效用不可预测”的证明。

### P1 写作定位与可选实验

10. **创新性 / Related Work。**
    - 审稿人认为“confidence-based routing 会失效”在 classifier cascades 和 learning-to-defer 已有；不要把这当本文新发现。
    - 现有 `sec_related.tex` 已引 Jitkrittum 2023、Mozannar & Sontag 2020、Chuang 2025、Damani 2025；修订时要明确写：“前人已经说明 confidence deferral 何时失效；本文的贡献是在 Jev 类结构化决策模型上把失败拆成 action complementarity、signed-utility predictability、search efficacy 三层，并证明 calibration 不能补信号。”
    - 可补 Madras et al. 2018 (Learning to Defer to Human Experts) 等经典 deferral 文献；不要为凑 40 篇硬塞，确保每篇都真支撑句子。当前 `references.bib` 已有 47 条。
    - 潜台词：不要像发现新大陆一样写“confidence routing 会失效”； novelty 在测量/分解，不在现象本身。
11. **可选：真实延迟 / Jev 外部复现。**
    - 审稿人没有强制要求；`final-plan.md` 的 P1 有旧计划。若做，缓存重放成本和真实延迟分开报；Jev 需要 API/预算，没拿到就写 `not_run`。

## 3. 实验协议与常见坑

- **缓存优先**：先查 `results/v4/evolution/cache_*.json` 和 `results/v4_1/`；能离线重放的不重跑模型。CHOICE-only、grid search、预算探测、文本特征都可离线。
- **固定方向**：E1 的“较好固定动作”方向在 `search_train` 上定，之后在 dev/confirm 不再改；E2 统一研究 NOUL→CHOICE 的增量效用，不要混用 Choice→NOUL 的方向。
- **指标**：CodeXGLUE/FinDVer 主指标 macro-F1；ProcessBench 主指标 step accuracy（弃答另报 coverage/selective accuracy）。不要用 accuracy 代替 macro-F1 做主要显著性声明。
- **统计**：配对 group bootstrap 5000 次，重采样单位是 group（函数哈希/report/problem），不是行；区间跨零就说“无显著优势”，不要说“趋势显著”。多比较按预注册或 Holm 处理。
- **预算记账**：`BudgetTracker` 对重复 genome 也计费；`n_unique_evals` 是实际唯一评估数，可能小于 budget。报告时区分 budget cap、requested generations、`gens_effective`、realized uniques。
- **失败关闭**：`noul_p` 为 NaN/Inf/越界时按错误计，不能静默丢弃；缺字段的行留在分母里。
- **不要用 test 调任何东西**：模板、阈值、特征、预算、seed、网格范围都不行。
- **派生结果留 provenance**：新增分析写小 JSON 到 `results/v4_1/`，并在 `results/v4_1/manifests/derived_provenance.json` / `protocol_metrics_index.json` 登记来源；论文表/图只读这些 JSON。
- **每次 run 记录**：`created_utc`、`git_sha`、cache path、`n`、`seed`、`budget`、`metric`、`lam`、`status`；缺值写 null，不猜。

## 4. 仓库地图（会改到的）

- `src/evolution/genome.py`：`CascadeGenome(lo,hi,use_second)`；`fitness.py`：缓存重放、macro-F1、cost；`ga.py`/`es.py`/`nsga2.py`/`random_search.py`；`budget.py`。
- `src/tasks/code.py` / `findver.py` / `math.py`：`NOUL_Q`、`SWITCH_Q`、分组；改模板会影响所有缓存，必须重建并披露。
- `scripts/build_binary_cache.py`：生成 `noul_p`/`switch_correct` 缓存；`scripts/run_policy_evolution.py`：GA/ES + random；`scripts/run_nsga2.py`：NSGA-II；`scripts/analyze_*.py`：派生分析；`scripts/make_paper_tables.py` / `plot_paper_figures.py`：论文产物。
- `results/v4/evolution/`：缓存（train/dev/confirm）；`results/v4_1/evolution/`、`results/v4_1/final/`：当前结果；`results/v4_1/locked_test/`：只读。
- `paper/acl/`、`paper/acl_zh/`：英文/中文；`paper/acl/tables/`、`figures/`：生成物。不要手改生成的 `.tex`/`.pdf`，改 JSON 或生成脚本。
- 当前实际进 PDF 的图：`paper/acl/figures/fig_pipeline.jpg`（唯一位图），其余 `fig_*.pdf` 由 `plot_paper_figures.py` 生成。

## 5. 命令

```powershell
# 全量测试（当前 207 个）
.\.venv\Scripts\python.exe -m pytest tests\ -q

# 单个测试文件 / 单个测试
.\.venv\Scripts\python.exe -m pytest tests\test_evolution.py -q
.\.venv\Scripts\python.exe -m pytest tests\test_evolution.py -q -k "budget"

# 重新生成论文表/图（先确认 JSON 已更新）
.\.venv\Scripts\python.exe scripts\make_paper_tables.py
.\.venv\Scripts\python.exe scripts\plot_paper_figures.py

# 英文 review PDF
cd paper\acl
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# camera-ready（aclpubcheck 用这个）
pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}"
bibtex main_camera
pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}"
pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}"

# 格式检查（必须用 camera 版；脚本用 PyMuPDF 替代 ImageMagick）
cd ..\..
.\.venv\Scripts\python.exe scripts\run_aclpubcheck.py paper/acl/main_camera.pdf --paper_type long --output_dir paper/acl

# 中文版
cd paper\acl_zh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

- `aclpubcheck` 期望 `All Clear!`；它不检查参考文献字号，仍需人工确认。review 版带行号，会被当成 margin text；只用 camera 版。不要直接跑 raw CLI，ImageMagick 没装，用 `scripts/run_aclpubcheck.py`。
- 中文版不要用 `pdflatex`（ctex + xelatex）。
- `make_paper_tables.py` 只自动写两张中文表（`tab_processbench`、`tab_predictability`）；其余中文表要对照英文手动同步。

## 6. 写作、提交与验收

- 六个一级章节、无二级标题；新内容用段落承接，不要加 `\subsection`。
- 每段先给一句人话结论，再放数字；不要把多个 cell 的数字堆成流水账。
- 语气：承认负面结果；不把“没有显著差异”写成“证明无效”；不把 oracle 上界写成可部署收益；不把单 seed/单 pool 的正向点估计写成稳定发现。
- 每个数字来自 JSON；表格由图/表脚本生成；不要手抄。不要把 Laya 上游 README 的 MPS/历史数字当作本次 CPU 结果；本机结果只来自本仓库 JSON。
- 中文版与英文版同步改；至少同步摘要、表格数字、图表标题、结论。
- 回复审稿人时逐条引用修改位置；对 `14/60` 和参考文献字号直接承认并致谢，不要辩解。
- 完成后：跑测试 → 重生成表/图 → 编译英文 review + camera → aclpubcheck → 编译中文 → 更新 `STATUS.md`（追加新日期小节，不改旧历史）→ 提交。
- **`scripts/sync_checkpoint.ps1` 不会 stage `src/`、`paper/`、`results/v4_1/`**，只 stage 根文件、docs/configs/scripts/tests 和几个旧报告。论文修改不要用它；用显式 `git add paper src results/v4_1 STATUS.md`，检查 `git diff --cached --stat` 后再 commit。不要提交 `.venv`、`data/raw`、`external/`、模型权重、大缓存。
- 提交信息写具体（如 `revision: add choice-only and grid baselines`），不要 `update`。推送后核对 SHA；推送失败就说失败，不要声称已保存到 GitHub。

### 最小验收清单

- [ ] `14/60` 事实错误在英文和中文都改掉；百分比和 27 个 NOUL 错误的口径一致。
- [ ] 参考文献不再 `\footnotesize`；camera PDF 的 aclpubcheck 仍是 All Clear。
- [ ] 摘要不含未定义黑话；oracle/headroom/net repair/confirm/locked test 首次出现有定义。
- [ ] 算法表包含 GA/ES/NSGA-II 的 population、初始化、选择、交叉/变异、停止条件；澄清 seeds ≠ population；写明 GA 在 budget 24 下实际 2 代。
- [ ] CHOICE-only 基线（1 call/row）进入成本表；论文说明 Choice 是否依赖 NOUL。
- [ ] 22 点网格 + 细网格/穷举 breakpoint 搜索进入结果；train 选出的 band 在 dev/confirm 冻结评估。
- [ ] 预算 48/96/192 至少扩展一个；报告 realized uniques 和早停。
- [ ] 效用预测器至少加一类非概率、部署可见特征；没有标签泄漏；口径仍是 OOF→dev→confirm。
- [ ] Related Work 明确承认 Jitkrittum/learning-to-defer 的优先发现，并重述本文贡献。
- [ ] 英文/中文 PDF 都能编译；表格/图与 JSON 一致；测试通过。
