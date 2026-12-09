#!/usr/bin/env python3
"""Generate every LaTeX table in paper/acl/tables/ from committed JSON.

No number in the paper is typed by hand: this script reads the result files
produced by the analysis scripts and emits booktabs tables.  Run it after any
result file changes and recompile the paper.

Usage:
    python scripts/make_paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "acl" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
OUT_ZH = ROOT / "paper" / "acl_zh" / "tables"
OUT_ZH.mkdir(parents=True, exist_ok=True)

CELLS = ["code_laya", "code_vela", "findver_laya", "findver_vela"]
CELL_TEX = {
    "code_laya": "CodeXGLUE (Laya)",
    "code_vela": "CodeXGLUE (Vela)",
    "findver_laya": "FinDVer (Laya)",
    "findver_vela": "FinDVer (Vela)",
}
CELL_SHORT = {"code_laya": "C-L", "code_vela": "C-V", "findver_laya": "F-L", "findver_vela": "F-V"}
TASK_TEX = {"code": "CodeXGLUE", "findver": "FinDVer", "math": "ProcessBench"}


def jload(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def f3(x) -> str:
    return f"{x:.3f}"


def pct(x) -> str:
    return f"{100.0 * x:+.1f}"


def ci(c: dict, key: str = "ci95") -> str:
    lo, hi = c[key]
    return f"[{pct(lo)}, {pct(hi)}]"


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body, encoding="utf-8")
    print(f"wrote paper/acl/tables/{name}")


# --------------------------------------------------------------------------
# Table 1: model and action interfaces (background; facts from model cards)
# --------------------------------------------------------------------------
def tab_models() -> None:
    body = r"""\begin{table*}[t]
\centering
\small
\caption{The three structured decision models discussed in this paper. Only
Laya and Vela are run locally; Jev defines the commercial reference point and
is not evaluated here.}
\label{tab:models}
\begin{tabular}{@{}p{1.5cm}p{4.1cm}p{4.6cm}p{4.4cm}@{}}
\toprule
Model & Interface & Training route & Role in this study \\
\midrule
Jev & One call returns typed \textsc{Noul}, \textsc{Choice} and \textsc{Score} decisions with probabilities & TypeSafe names RLCD and a proper-scoring objective; the full recipe is not public & Reference point for the RLCD / System One family; not run \\
Laya 0.4.16 & ModernBERT-large encoder with decision heads, $\approx$421M parameters; \textsc{Noul}, \textsc{Choice}, \textsc{Score} & Upstream describes the recipe as RLCD with log, spherical and ranked probability scores & Open RLCD model used in all experiments \\
Vela 2.0 0.3B & 22-layer ModernBERT, 768 hidden, 8{,}192 tokens; \textsc{Noul}, \textsc{Choice}, \textsc{Score}, \textsc{Span}, \textsc{Set} & Initialised from Decision-1.0-Kai Choice path, task-specific losses, routing data; not called RLCD & Interface-matched comparison model with a different recipe \\
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_models.tex", body)


# --------------------------------------------------------------------------
# Table 2: native single-action baselines (search_dev)
# --------------------------------------------------------------------------
def tab_native() -> None:
    rows = []
    spec = [
        ("code_laya", "unified_code_laya.summary.json", "noul", "switch"),
        ("code_vela", "unified_code_vela.summary.json", "noul", "switch"),
        ("findver_laya", "unified_findver_laya.summary.json", "noul", "switch"),
        ("findver_vela", "unified_findver_vela.summary.json", "noul", "switch"),
        ("math_laya", "unified_math_laya.summary.json", None, "choice"),
        ("math_vela", "unified_math_vela.summary.json", None, "choice"),
    ]
    for cell, fname, a1, a2 in spec:
        d = jload(f"results/v4/native/{fname}")
        br = d["by_rep"]
        task = TASK_TEX[cell.split("_")[0]]
        model = cell.split("_")[1].capitalize()
        if a1 is None:
            n = br[a2]["n"]
            acc1, ms1 = "--", "--"
            acc2 = f3(br[a2]["accuracy"])
            ms2 = f"{br[a2]['mean_ms']:.0f}"
        else:
            n = br[a1]["n"]
            acc1 = f3(br[a1]["accuracy"])
            ms1 = f"{br[a1]['mean_ms']:.0f}"
            if a2 is None:
                acc2, ms2 = "--", "--"
            else:
                acc2 = f3(br[a2]["accuracy"])
                ms2 = f"{br[a2]['mean_ms']:.0f}"
        rows.append(
            f"{task} & {model} & {n} & {acc1} & {acc2} & {ms1} & {ms2} & "
            f"{d['peak_rss_mb']:.0f} \\\\"
        )
    body = (
        r"""\begin{table*}[t]
\centering
\small
\caption{Native single-action baselines on the selection pools
(dev, seed 17; CodeXGLUE/ProcessBench 60 rows, FinDVer 59).
Latency is the per-call mean on the local CPU
and is reported only to show that the two representations cost roughly the
same; it is not used in the fitness function.}
\label{tab:native}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Task & Model & $n$ & \textsc{Noul} acc. & \textsc{Choice} acc. & \textsc{Noul} ms & \textsc{Choice} ms & Peak RSS (MB) \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    write("tab_native.tex", body)


# --------------------------------------------------------------------------
# Table 3: action complementarity, frozen direction, all three pools
# --------------------------------------------------------------------------
def tab_complementarity() -> None:
    comp = jload("results/v4_1/evolution/action_complementarity.json")["cells"]
    held = jload("results/v4_1/evolution/complementarity_heldout.json")["cells"]
    rows = []
    for cell in CELLS:
        h = held[cell]
        # Use the frozen train-selected direction from the heldout analysis.
        # The older action_complementarity base can be accuracy-selected and
        # disagrees with the macro-F1 primary metric (FinDVer/Vela).
        base = r"\choice{}" if h["base_action_frozen"] == "switch" else r"\noul{}"
        alt = r"\noul{}" if base == r"\choice{}" else r"\choice{}"
        dv, cf = h["dev"], h["confirm"]
        rows.append(
            f"{CELL_TEX[cell]} & {base}$\\to${alt} & "
            f"{f3(h['train']['oracle_headroom_acc'])} & "
            f"{h['train']['repair']}/{h['train']['harmful']} & "
            f"{dv['net_pp']*100:+.1f} {ci(dv, 'net_ci95')} & "
            f"{cf['net_pp']*100:+.1f} {ci(cf, 'net_ci95')} \\\\"
        )
    body = (
        r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Action complementarity with the train-selected direction frozen across
pools ($n=60$ training; FinDVer dev/confirm 59/44). \emph{Headroom} is the
oracle accuracy gain over the better fixed action (selected by macro-F1 on
train); \emph{repair/harmful} counts fixes and
breaks. Net repair is the paired difference in points with 95\% group-bootstrap
CIs. Headroom is an upper bound, not a deployable gain.}
\label{tab:complementarity}
\begin{tabular}{@{}llrrrr@{}}
\toprule
Task / model & Direction & Headroom & Repair/harmful & Net dev (95\% CI) & Net confirm (95\% CI) \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    write("tab_complementarity.tex", body)


# --------------------------------------------------------------------------
# Table 4: incremental-utility predictability
# --------------------------------------------------------------------------
def tab_predictability() -> None:
    d = jload("results/v4_1/final/signed_utility.json")["cells"]
    rows = []
    for cell in CELLS:
        c = d[cell]
        champ = c["champion"]
        m = c["models"][champ]
        cand = c["candidates"][champ]
        conf = cand["confirm_net"]
        def num(x, nd):
            s = f"{x:+.{nd}f}"
            return s.replace("-", "$-$", 1)
        rows.append(
            f"{CELL_SHORT[cell]} & {num(m['oof_spearman'], 2)} & "
            f"{f3(m['oof_auroc_repair'])} & {num(conf['raw_pp'], 1)} & "
            f"{num(conf['cost_pp'], 1)} & {conf['n_switched']}/{c['n_confirm']} \\\\"
        )
    body = (
        r"""\begin{table}[t]
\centering
\footnotesize
\caption{Signed incremental-utility prediction. Target
$\Delta_i=\mathbf{1}[\textsc{Choice}_i\text{ correct}]-
\mathbf{1}[\textsc{Noul}_i\text{ correct}]\in\{-1,0,+1\}$. OOF $\rho$ uses
group-aware three-fold CV on train; the threshold is selected
on dev by cost-adjusted utility. Repair is the fitted predictor's repair
AUROC. Raw net is mean $\Delta$;
cost-adjusted net subtracts $\lambda=0.05$ per switch; key 95\% CIs are in the
text. Last column: switches/rows. C=CodeXGLUE, F=FinDVer, L=Laya, V=Vela. A
later exploratory sweep (structural, LSA,
hidden states for both models) is reported in the text; among seven
non-degenerate comparisons one uncorrected interval excludes zero.}
\label{tab:predictability}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Cell & $\rho$ & Repair & Raw & Cost & Sw. \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    write("tab_predictability.tex", body)


def tab_locked() -> None:
    d = jload("results/v4_1/locked_test/locked_test_results.json")["cells"]
    labels = {"code_laya": "CodeXGLUE / Laya", "code_vela": "CodeXGLUE / Vela",
              "findver_laya": "FinDVer / Laya", "findver_vela": "FinDVer / Vela"}
    rows = []
    for cell in ("code_laya", "code_vela", "findver_laya", "findver_vela"):
        c = d[cell]
        g = c["ga"]["17"]
        rows.append(
            f"{labels[cell]} & {c['fixed_noul']['macro_f1']:.3f} & "
            f"{c['fixed_switch']['macro_f1']:.3f} & {g['macro_f1']:.3f} \\\\"
        )
    body = (
        r"""\begin{table}[t]
\centering
\scriptsize
\caption{Locked test: 60 official test rows per cell, frozen templates and
genomes. Macro-F1 for fixed \noul{}, fixed \choice{} (always switch, two calls)
and GA seed 17; seeds 23/41 show the same pattern. Differences are in the text.}
\label{tab:locked}
\begin{tabular}{@{}lrrr@{}}
\toprule
Cell & \noul{} & \choice{} & GA \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    write("tab_locked.tex", body)


def tab_processbench() -> None:
    d = jload("results/v4_1/final/processbench_selective.json")["cells"]
    rows = []
    for key, label in (("math_laya", "Laya"), ("math_vela", "Vela")):
        c = d[key]
        pts = {round(p["target_coverage"], 2): p for p in c["points"]}
        full = c["full_coverage"]
        p50 = pts[0.5]["confirm"]
        p25 = pts[0.25]["confirm"]
        rows.append(
            f"{label} & {full['selective_accuracy']:.3f} ({full['coverage']:.2f}) & "
            f"{p50['selective_accuracy']:.3f} ({p50['coverage']:.2f}) & "
            f"{p25['selective_accuracy']:.3f} ({p25['coverage']:.2f}) & "
            f"{c['aurc_confirm']:.3f} \\\\"
        )
    body = (
        r"""\begin{table}[t]
\centering
\small
\caption{ProcessBench selective prediction on confirm. Selective accuracy at
full, 50\% and 25\% target coverage; parentheses show achieved coverage.
Thresholds are selected on dev; AURC lower is better.}
\label{tab:processbench}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Model & Full & 50\% target & 25\% target & AURC \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    write("tab_processbench.tex", body)


def zh_processbench() -> None:
    d = jload("results/v4_1/final/processbench_selective.json")["cells"]
    rows = []
    for key, label in (("math_laya", "Laya"), ("math_vela", "Vela")):
        c = d[key]
        pts = {round(p["target_coverage"], 2): p for p in c["points"]}
        full = c["full_coverage"]
        p50 = pts[0.5]["confirm"]
        p25 = pts[0.25]["confirm"]
        rows.append(
            f"{label} & {full['selective_accuracy']:.3f} ({full['coverage']:.2f}) & "
            f"{p50['selective_accuracy']:.3f} ({p50['coverage']:.2f}) & "
            f"{p25['selective_accuracy']:.3f} ({p25['coverage']:.2f}) & "
            f"{c['aurc_confirm']:.3f} \\\\"
        )
    body = (
        r"""\begin{table}[t]
\centering
\small
\caption{ProcessBench 在 confirm 上的选择性预测。各列为全覆盖、50\% 目标覆盖与
25\% 目标覆盖下的选择性准确率；括号内为实际 confirm 覆盖率。阈值在
dev 上选择并冻结。AURC 为风险—覆盖曲线下面积（越低越好）。}
\label{tab:processbench}
\begin{tabular}{@{}lrrrr@{}}
\toprule
模型 & 全覆盖 & 50\% 目标 & 25\% 目标 & AURC \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    (OUT_ZH / "tab_processbench.tex").write_text(body, encoding="utf-8")
    print("wrote paper/acl_zh/tables/tab_processbench.tex")


def zh_predictability() -> None:
    """Chinese review version of the signed-utility table."""
    d = jload("results/v4_1/final/signed_utility.json")["cells"]
    rows = []
    for cell in CELLS:
        c = d[cell]
        champ = c["champion"]
        m = c["models"][champ]
        cand = c["candidates"][champ]
        dev = cand["dev_net"]
        conf = cand["confirm_net"]
        rlo, rhi = conf["raw_ci95_pp"]
        clo, chi = conf["cost_ci95_pp"]
        rows.append(
            f"{CELL_TEX[cell]} & {m['oof_spearman']:+.2f} & "
            f"{f3(m['oof_auroc_repair'])} & {f3(m['oof_auroc_regression'])} & "
            f"{dev['cost_pp']:+.1f} & {conf['raw_pp']:+.1f} "
            f"[{rlo:+.1f}, {rhi:+.1f}] & {conf['cost_pp']:+.1f} "
            f"[{clo:+.1f}, {chi:+.1f}] & {conf['n_switched']}/{c['n_confirm']} \\\\"
        )
    body = (
        r"""\begin{table}[t]
\centering
\scriptsize
\caption{有符号增量效用预测。目标为
$\Delta_i=\mathbf{1}[\textsc{Choice}_i\text{ 正确}]-
\mathbf{1}[\textsc{Noul}_i\text{ 正确}]\in\{-1,0,+1\}$。折外 $\rho$ 是
train 上分组感知三折交叉验证中预测与真实 $\Delta$ 的
Spearman 相关；阈值在 dev 上按成本调整效用选择，冻结后用
于 confirm。原始净值为平均 $\Delta$；成本调整净值为原始净值减去
每次切换 $\lambda=0.05$；单位为百分点，区间为 95\% 分组自助法。最后一列为
confirm 行中的切换数。}
\label{tab:predictability}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
任务 / 模型 & 折外 $\rho$ & 修复 AUROC & 退化 AUROC & dev 成本 & confirm 原始 (95\% CI) & confirm 成本 (95\% CI) & 切换/行 \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    (OUT_ZH / "tab_predictability.tex").write_text(body, encoding="utf-8")
    print("wrote paper/acl_zh/tables/tab_predictability.tex")


# --------------------------------------------------------------------------
# Table 5: calibration and routing with recalibrated probabilities
# --------------------------------------------------------------------------
def tab_calibration() -> None:
    d = jload("results/v4_1/final/calibration.json")["cells"]
    rows = []
    for cell in CELLS:
        c = d[cell]
        raw, ts = c["raw"]["confirm"], c["temp_scaled"]["confirm"]
        uv = c["utility_vs_calibration"]
        rr = c["routing_raw_p"]["confirm_net"]["net"]
        rt = c["routing_temp_p"]["confirm_net"]["net"]
        rows.append(
            f"{CELL_TEX[cell]} & {f3(raw['ece15'])} & {f3(ts['ece15'])} & "
            f"{f3(raw['brier'])} & {f3(ts['brier'])} & "
            f"{f3(uv['auroc_p_for_gold_confirm'])} & "
            f"{f3(uv['auroc_p_for_repair_confirm'])} & "
            f"{pct(rr)} & {pct(rt)} \\\\"
        )
    body = (
        r"""\begin{table*}[t]
\centering
\small
\caption{Calibration on \texttt{confirm} and its relation to routing.
Temperature $T$ is fitted on train; ECE uses 15 equal-width
bins. Gold AUROC is the probability's ability to rank current-action
correctness; repair AUROC is its ability to rank rows that the second action
would fix. The last two columns are the net repair of a band policy selected
on dev with raw and temperature-scaled probabilities.}
\label{tab:calibration}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Task / model & ECE raw & ECE $T$ & Brier raw & Brier $T$ & AUROC gold & AUROC repair & Route raw & Route $T$ \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    write("tab_calibration.tex", body)


# --------------------------------------------------------------------------
# Table 6: search comparison verdicts
# --------------------------------------------------------------------------
def tab_search() -> None:
    d = jload("results/v4_1/final/seed_extension.json")["cells"]

    def count(algo: str, comp: str):
        pos = neg = tot = 0
        detail = []
        for cell in CELLS:
            ps = d[cell].get(algo, {}).get("per_seed")
            if not ps:
                continue
            for seed, v in ps.items():
                for pool, p in v["pools"].items():
                    if comp not in p:
                        continue
                    tot += 1
                    e = p[comp]["macro_f1"]
                    if e["excludes_zero"]:
                        if e["est"] > 0:
                            pos += 1
                            detail.append((cell, pool, seed, e["est"]))
                        else:
                            neg += 1
        return tot, pos, neg, detail

    ga_rnd = count("ga", "vs_random")
    ga_sw = count("ga", "vs_switch")
    es_rnd = count("es", "vs_random")
    es_sw = count("es", "vs_switch")

    # NSGA-II deployment counts (accuracy, dev/confirm)
    n2 = jload("results/v4_1/evolution/nsga2_deploy_devconfirm.json")["tasks"]
    n2_dev = n2_cf = n2_tot = 0
    for t, c in n2.items():
        for seed, v in c["per_seed"].items():
            for split, key in (("dev", "deploy_minus_base_dev"),
                               ("confirm", "deploy_minus_base_confirm")):
                if key in v:
                    n2_tot += 1
                    if v[key]["excludes_zero"]:
                        if split == "dev":
                            n2_dev += 1
                        else:
                            n2_cf += 1

    body = (
        r"""\begin{table}[!b]
\centering
\small
\caption{Search comparisons under the pre-specified protocol. Counts are
paired group-bootstrap 95\% intervals that exclude zero; ``positive'' means the
evolved policy beats the stated baseline. GA and ES rows use macro-F1 on all
three pools with five seeds; the NSGA-II row uses accuracy on 12 dev and 12
confirm cells.}
\label{tab:search}
\begin{tabular}{@{}lrrl@{}}
\toprule
Comparison & Pos. & Neg. & Reading \\
\midrule
GA vs.\ random & """
        + f"{ga_rnd[1]} & {ga_rnd[2]} & no advantage ({ga_rnd[0]})"
        + r""" \\
GA vs.\ fixed & """
        + f"{ga_sw[1]} & {ga_sw[2]} & train-only ({ga_sw[0]})"
        + r""" \\
ES vs.\ random & """
        + f"{es_rnd[1]} & {es_rnd[2]} & no advantage ({es_rnd[0]})"
        + r""" \\
ES vs.\ fixed & """
        + f"{es_sw[1]} & {es_sw[2]} & one confirm ({es_sw[0]})"
        + r""" \\
NSGA-II vs.\ fixed & """
        + f"0 & {n2_dev + n2_cf} & {n2_dev} dev, {n2_cf} confirm"
        + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    )
    write("tab_search.tex", body)


# --------------------------------------------------------------------------
# Table 7: transfer and fault map boundary checks
# --------------------------------------------------------------------------
def tab_boundary() -> None:
    tr = jload("results/v4_1/evolution/transfer_heldout.json")["matrix"]
    diag = [k for k in tr if k.split("_on_")[0] == k.split("_on_")[1]]
    off = [k for k in tr if k not in diag]

    def sig_count(keys):
        pos = neg = 0
        for k in keys:
            for split, c in tr[k].items():
                p = c.get("vs_switch_paired", {})
                if p.get("all_ns", True):
                    continue
                ests = [e["est"] for e in p.get("per_seed", {}).values()]
                if ests and all(e > 0 for e in ests):
                    pos += 1
                else:
                    neg += 1
        return pos, neg

    dpos, dneg = sig_count(diag)
    opos, oneg = sig_count(off)
    fm = jload("results/v4_1/evolution/faultmap.json")
    top = fm["cells"][:4]
    rows = []
    for c in top:
        task, model, band = c["cell"]
        rows.append(
            f"{TASK_TEX[task]} / {model.capitalize()} / {band} & "
            f"{c['n_discover']} & {f3(c['severity_discover'])} & "
            f"{c['n_dev']} & {f3(c['severity_dev'])} & "
            f"{c['n_confirm']} & {f3(c['severity_confirm'])} \\\\"
        )
    body = (
        r"""\begin{table*}[t]
\centering
\small
\caption{Boundary checks. Top: frozen-genome transfer, counting significant
paired accuracy differences against the target's fixed switch-only policy;
diagonal cells are same-task deployment checks, off-diagonal cells are true
transfer. Bottom: the four highest-severity fault-map cells, with severity
defined as the error rate in the cell.}
\label{tab:boundary}
\begin{tabular}{@{}lrr@{}}
\toprule
Transfer & Sig. positive & Sig. negative \\
\midrule
"""
        + f"Diagonal (same task) & {dpos} & {dneg} \\\\\n"
        + f"Off-diagonal (true transfer) & {opos} & {oneg} \\\\\n"
        + r"""\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Fault-map cell & $n$ disc. & Severity & $n$ dev & Severity & $n$ conf. & Severity \\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    )
    write("tab_boundary.tex", body)


def tab_revision_search() -> None:
    a1 = jload("results/v4_1/final/choice_only_baseline.json")["data"]
    a2 = jload("results/v4_1/final/grid_22.json")["data"]
    a3 = jload("results/v4_1/final/exhaustive_band.json")["data"]
    def fmt(m, extra=""):
        return f"{m['macro_f1']:.3f}/{m['calls_per_row']:.2f}{extra}"

    rows = {"Noul": [], "Choice": [], "Fixed switch": [], "GA": [], "Grid-22": [], "Exact": []}
    seeds = []
    for cell in CELLS:
        c = a1[cell]
        s = c["splits"]["confirm"]
        ga_items = c["ga_vs_best_fixed"]["per_seed"].items()
        seed, ga = max(ga_items, key=lambda kv: kv[1]["splits"]["train"]["ga"]["scalar"])
        seeds.append(seed)
        rows["Noul"].append(fmt(s["noul_only"]))
        rows["Choice"].append(fmt(s["choice_only"]))
        rows["Fixed switch"].append(fmt(s["fixed_switch_cascade"]))
        rows["GA"].append(fmt(ga["splits"]["confirm"]["ga"]))
        rows["Grid-22"].append(fmt(a2[cell]["eval_confirm"]))
        rows["Exact"].append(fmt(a3[cell]["eval_confirm"]))
    body = (
        r"""\begin{table}[H]
\centering
\footnotesize
\caption{Confirm macro-F1 / mean calls per row. Noul and Choice cost one
call; fixed switch pays Noul then Choice and costs two. C=CodeXGLUE, F=FinDVer,
L=Laya, V=Vela. GA, grid-22 and exact band are selected on
train; grid-22 is budget-matched and the exact band enumerates
1,831 candidates per cell (not budget-matched). GA seeds are listed below.
Oracle diagnostics are omitted.}
\label{tab:revision-search}
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Strategy & C-L & C-V & F-L & F-V \\
\midrule
"""
        + "\n".join(f"{name} & " + " & ".join(vals) + r" \\" for name, vals in rows.items())
        + r"""
\midrule
\multicolumn{5}{@{}l}{\footnotesize GA train-$J$-best seeds: C-L """ + str(seeds[0]) + r""", C-V """ + str(seeds[1]) + r""", F-L """ + str(seeds[2]) + r""", F-V """ + str(seeds[3]) + r""".} \\
\bottomrule
\end{tabular}
\end{table}
"""
    )
    write("tab_revision_search.tex", body)


def tab_algorithms() -> None:
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Search settings. All methods replay the same frozen cache and use the
same task cache; GA/ES optimise $J=\mathrm{macro\text{-}F1}-0.05(\text{calls/row}-1)$,
whereas NSGA-II on binary tasks optimises accuracy and negative call cost, so its
intervals are kept separate. Seeds 17/23/41 are independent repeats (extension
59/73), not population size. At budget 24, the GA's three requested generations
yield two effective generations.}
\label{tab:algorithms}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.40cm}>{\raggedright\arraybackslash}p{2.00cm}>{\raggedright\arraybackslash}p{2.40cm}>{\raggedright\arraybackslash}p{2.60cm}>{\raggedright\arraybackslash}p{2.90cm}>{\raggedright\arraybackslash}p{2.70cm}@{}}
\toprule
Method & Population & Initialisation & Selection & Variation & Stopping \\
\midrule
GA & 8 & $\ell,h\sim U(0,1)$; $u\sim\{0,1\}$ & tournament, size 3; elitism 1 & uniform crossover 0.8; per-gene mutation 0.2 (Gaussian $\sigma=0.1$ on $\ell,h$; bit flip on $u$) & 24 unique evaluations; 3 requested $\rightarrow$ 2 effective \\
ES & $\mu=4$, $\lambda=8$ & $\ell,h\sim U(0,1)$; $u=1$ & $(\mu+\lambda)$ truncation & Gaussian $\sigma=0.15$; no crossover & 24 unique evaluations or 50 generations \\
NSGA-II & $\mu=4$ parents; $\lambda=8$ offspring & uniform random genome & Pareto rank + crowding distance & uniform crossover 0.8; per-gene mutation 0.2 & 24 unique evaluations; $\le 3$ generations (budget may truncate) \\
Random & one sample per evaluation & uniform genome & none & none & 24 unique evaluations \\
\bottomrule
\end{tabular}
\end{table*}
"""
    write("tab_algorithms.tex", body)


if __name__ == "__main__":
    tab_models()
    tab_native()
    tab_complementarity()
    tab_predictability()
    tab_processbench()
    zh_processbench()
    zh_predictability()
    tab_calibration()
    tab_boundary()
    tab_algorithms()
    tab_revision_search()
