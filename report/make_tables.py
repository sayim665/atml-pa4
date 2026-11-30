"""Generate the report's LaTeX table bodies directly from the committed result files.

python report/make_tables.py   (writes report/tables/*.tex)
"""
import gzip
import json
import pathlib

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "report" / "tables"


def j(path):
    return json.load(open(RES / path))


def ppl(x):
    if x >= 1e4:
        m, e = f"{x:.1e}".split("e+")
        return f"${m}{{\\times}}10^{{{int(e)}}}$"
    return f"{x:.2f}" if x < 100 else f"{x:.1f}"


def sgn(x, d=1):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$")


def ci(r, scale=100, d=1):
    return f"{sgn(r['point'] * scale, d)} [{sgn(r['lo'] * scale, d)}, {sgn(r['hi'] * scale, d)}]"


# ---------------------------------------------------------------- Task 1
def task1():
    rows = {r["condition"]: r for r in j("task1/analysis/summary_table.json")}
    names = [("fp16", "FP16"), None,
             ("p1_s25", "P1 magnitude 25\\%"), ("p1_s50", "P1 magnitude 50\\%"), ("p1_s75", "P1 magnitude 75\\%"),
             ("p2_s25", "P2 Wanda 25\\%"), ("p2_s50", "P2 Wanda 50\\%"), ("p2_s75", "P2 Wanda 75\\%"),
             ("p3_s50", "P3 nonuniform 50\\% (BI)"), ("p3_s75", "P3 nonuniform 75\\% (OWL)"),
             ("p2_24", "Wanda 2:4 (50\\%)"), None,
             ("q1_b8", "Q1 uniform INT8"), ("q1_b4", "Q1 uniform INT4"), ("q1_b3", "Q1 uniform INT3"),
             ("q2_b8", "Q2 AWQ-style INT8"), ("q2_b4", "Q2 AWQ-style INT4"), ("q2_b3", "Q2 AWQ-style INT3"),
             ("q3f_int4", "Q3 Fisher, INT4 budget"), ("q3f_int3", "Q3 Fisher, INT3 budget")]
    lines = []
    for item in names:
        if item is None:
            lines.append("\\midrule")
            continue
        c, n = item
        r = rows[c]
        store = f"{r['total_bytes'] / 1e6:,.0f}"
        hs = f"{100 * r['acc_norm']:.1f}"
        mark = "" if r["hellaswag_n"] == 2000 else "$^\\dagger$"
        d = "" if c == "fp16" else f" {{\\scriptsize({sgn(r['d_acc_norm_pp'])})}}"
        err = r["calib_output_error_mean"]
        err = "--" if err is None else ("$<$0.001" if err < 0.001 else f"{err:.3f}")
        lines.append(f"{n} & {store} & {ppl(r['wikitext2_ppl'])} & {ppl(r['c4_ppl'])} & {hs}{mark}{d} & {err} \\\\")
    (OUT / "t1_main.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Task 2 Part A
def task2a():
    t = pd.DataFrame(j("task2/analysis/part_a.json")["table"])
    impls = [("dense", "Dense"), ("tiled", "Tiled (Python)"), ("sdpa", "SDPA (mem-efficient)"), ("sdpa_forced_math", "SDPA math")]
    lines = []
    for im, name in impls:
        for dt in ("float32", "float16"):
            a = t[(t.impl == im) & (t.dtype == dt) & (t.L == 4096)].iloc[0]
            b = t[(t.impl == im) & (t.dtype == dt) & (t.L == 8192)].iloc[0]
            f8b = "OOM" if pd.isna(b.fwdbwd_ms) else f"{b.fwdbwd_ms:,.0f}"
            m8 = "OOM" if pd.isna(b.fwdbwd_peak_mib) else f"{b.fwdbwd_peak_mib:,.0f}"
            err = "ref." if (im == "dense" and dt == "float32") else f"{a.out_err:.0e} / {a.dq_err:.0e}"
            lines.append(f"{name} & {dt[5:]} & {a.fwd_ms:,.1f} & {a.fwdbwd_ms:,.1f} & {a.fwdbwd_peak_mib:,.0f} & "
                         f"{b.fwd_ms:,.1f} & {f8b} & {m8} & {err} \\\\")
    (OUT / "t2a.tex").write_text("\n".join(lines).replace("e-0", "e-") + "\n")


# ---------------------------------------------------------------- Task 2 Part B
def task2b():
    """One row per model: mixed-regime accuracy at K=4 and K=8, then near/far/mixed at K=16 (mean over seeds)."""
    B = j("task2/analysis/part_b.json")
    allk = pd.DataFrame(B["all_test_K"])

    def cell(label, k, reg):
        r = allk[(allk.label == label) & (allk.test_K == k) & (allk.test_regime == reg)]
        if r.empty:
            return "--"
        r = r.iloc[0]
        spread = (f" {{\\scriptsize[{r['min']:.2f}--{r['max']:.2f}]}}"
                  if reg == "mixed" and r["max"] - r["min"] > 0.02 else "")
        return f"{r['mean']:.3f}{spread}"

    rows = [("Dense", "mixed", {4: "dense_K4_mixed", 8: "dense_K8_mixed", 16: "dense_K16_mixed"}),
            ("Dense", "near", {16: "dense_K16_near"}),
            ("Dense + test-time $W{=}64$", "mixed", {4: "dense_K4_mixed [test-time W=64]", 8: "dense_K8_mixed [test-time W=64]",
                                                    16: "dense_K16_mixed [test-time W=64]"}),
            ("Window $W{=}64$", "near", {4: "window_K4_near", 8: "window_K8_near", 16: "window_K16_near"}),
            ("Window $W{=}64$", "mixed", {16: "window_K16_mixed"}),
            ("Linear (ELU+1)", "mixed", {4: "linear_K4_mixed", 8: "linear_K8_mixed", 16: "linear_K16_mixed"}),
            ("Local + dilated", "mixed", {4: "dilated_K4_mixed", 16: "dilated_K16_mixed"}),
            ("B3 hybrid (local + linear)", "mixed", {16: "hybrid_K16_mixed"})]
    lines = []
    for name, reg, runs in rows:
        c4 = cell(runs[4], 4, "mixed") if 4 in runs else "--"
        c8 = cell(runs[8], 8, "mixed") if 8 in runs else "--"
        c16 = " & ".join(cell(runs[16], 16, r) for r in ("near", "far", "mixed"))
        lines.append(f"{name} & {reg} & {c4} & {c8} & {c16} \\\\")
    lines.append("\\midrule")
    lines.append("Guess among present values ($1/K$) & & 0.250 & 0.125 & 0.062 & 0.062 & 0.062 \\\\")
    (OUT / "t2b.tex").write_text("\n".join(lines) + "\n")


def task2b_long():
    B = j("task2/analysis/part_b.json")
    own = pd.DataFrame(B["own_K_summary"])
    order = [("dense_K4_mixed", "Dense", "4, mixed"), ("dense_K8_mixed", "Dense", "8, mixed"),
             ("dense_K16_mixed", "Dense", "16, mixed"), ("dense_K16_near", "Dense", "16, near"),
             ("dense_K16_mixed [test-time W=64]", "Dense + test-time $W{=}64$", "16, mixed"),
             ("window_K4_near", "Window $W{=}64$", "4, near"), ("window_K8_near", "Window $W{=}64$", "8, near"),
             ("window_K16_near", "Window $W{=}64$", "16, near"), ("window_K16_mixed", "Window $W{=}64$", "16, mixed"),
             ("linear_K4_mixed", "Linear (ELU+1)", "4, mixed"), ("linear_K8_mixed", "Linear (ELU+1)", "8, mixed"),
             ("linear_K16_mixed", "Linear (ELU+1)", "16, mixed"),
             ("dilated_K4_mixed", "Local + dilated", "4, mixed"), ("dilated_K16_mixed", "Local + dilated", "16, mixed"),
             ("hybrid_K16_mixed", "B3 hybrid (local + linear)", "16, mixed")]
    lines = []
    for lab, name, tr in order:
        cells = []
        for reg in ("near", "far", "mixed"):
            r = own[(own.label == lab) & (own.test_regime == reg)].iloc[0]
            spread = f" {{\\scriptsize[{r['min']:.2f}--{r['max']:.2f}]}}" if r["max"] - r["min"] > 0.02 else ""
            cells.append(f"{r['mean']:.3f}{spread}")
        k = int(tr.split(",")[0])
        lines.append(f"{name} & {tr} & " + " & ".join(cells) + f" & {1 / k:.3f} \\\\")
        if lab in ("dense_K16_mixed [test-time W=64]", "window_K16_mixed", "linear_K16_mixed", "dilated_K16_mixed"):
            lines.append("\\midrule")
    (OUT / "t2b.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Task 2 Part C
def task2c():
    C = j("task2/analysis/part_c.json")
    m = {r["policy"]: r for r in C["main"]}
    d = {r["a"]: r for r in C["paired"] if r["b"] == "full"}
    names = [("full", "FP16 reference"), ("sink_recent", "FP16 evict: sink + recent"),
             ("question_aware", "FP16 evict: question-aware"), ("int4_token", "INT4 token-wise K/V"),
             ("int4_kivi", "INT4 channel-K / token-V"), ("hybrid", "Hybrid FP16 select + INT2")]
    lines = []
    for p, n in names:
        r = m[p]
        frac = f"{100 * r['fraction_of_fp16_mean']:.1f}"
        acc = f"{100 * r['accuracy']:.1f}"
        dacc = "--" if p == "full" else ci(d[p]["accuracy"])
        nll = f"{r['answer_nll_median']:.3f}" if r["answer_nll_median"] < 1 else f"{r['answer_nll_median']:.1f}"
        kl = "--" if r["kl_from_fp16_median"] is None else (f"{r['kl_from_fp16_median']:.1e}" if r["kl_from_fp16_median"] < 0.01
                                                           else f"{r['kl_from_fp16_median']:.2f}")
        top1 = "--" if r["top1_agrees_fp16"] is None else f"{100 * r['top1_agrees_fp16']:.0f}"
        ev = "--" if r["evidence_retained"] is None else f"{100 * r['evidence_retained']:.0f}"
        prep = f"{r['compress_ms'] + r['scoring_ms']:.0f}"
        lines.append(f"{n} & {frac} & {acc} & {dacc} & {nll} & {kl} & {top1} & {ev} & {prep} & {r['decode_ms_per_token']:.1f} \\\\")
    (OUT / "t2c.tex").write_text("\n".join(lines).replace("e-0", "e-") + "\n")


# ---------------------------------------------------------------- Task 3 distillation / alignment / accuracy
def task3_distill():
    D = {r["draft"]: r for r in j("task3/analysis/distillation.json")["runs"]}
    A = j("task3/analysis/alignment.json")
    ea = pd.DataFrame(A["by_bank_workload"])
    ea = ea[ea.bank == "teacher"].pivot_table(index="draft", columns="workload", values="expected_accept")
    own = {r["draft"]: r["expected_accept"] for r in A["overall_by_bank"] if r["bank"] == f"student_{r['draft']}"}
    acc = pd.DataFrame(j("task3/analysis/accuracy.json")["summary"]).set_index(["model", "workload"]).accuracy
    lines = []
    for d, n in [("original", "Original 0.5B"), ("off_s6304", "Off-policy, s6304"), ("off_s6305", "Off-policy, s6305"),
                 ("on_s6304", "On-policy, s6304"), ("on_s6305", "On-policy, s6305")]:
        cost = "--" if d == "original" else f"{D[d]['total_cost_seconds']:,.0f}"
        upd = "--" if d == "original" else f"{D[d]['updates']} ({D[d]['skipped_updates']})"
        o = "--" if d not in own else f"{100 * own[d]:.1f}"
        cells = " & ".join(f"{100 * ea.loc[d, w]:.1f}" for w in ("math", "short_familiar", "short_shifted"))
        accs = " & ".join(f"{100 * acc[(d, w)]:.1f}" for w in ("math", "short_familiar", "short_shifted"))
        lines.append(f"{n} & {cost} & {upd} & {cells} & {o} & {accs} \\\\")
    t = " & ".join(f"{100 * acc[('target', w)]:.1f}" for w in ("math", "short_familiar", "short_shifted"))
    lines.append(f"\\midrule\nTarget 1.5B & -- & -- & -- & -- & -- & -- & {t} \\\\")
    (OUT / "t3_distill.tex").write_text("\n".join(lines) + "\n")


def task3_spec():
    S = j("task3/analysis/speculative.json")
    summ = pd.DataFrame(S["summary"])
    boots = {(r["draft"], r["gamma"]): r for r in S["bootstrap"]}
    cm = pd.DataFrame(S["cost_model"])
    cm = cm[cm.n_ctx == 128].set_index(["draft", "gamma"])
    lines = []
    for g in (2, 4):
        for d, n in [("original", "Original"), ("off_s6304", "Off s6304"), ("off_s6305", "Off s6305"),
                     ("on_s6304", "On s6304"), ("on_s6305", "On s6305")]:
            r = summ[(summ.draft == d) & (summ.gamma == g) & (summ.workload == "all")].iloc[0]
            b = boots[(d, g)]["throughput_ratio"]
            c = cm.loc[(d, g)]
            lines.append(f"{n} & {g} & {r.accepted_per_examined:.3f} & {r.accepted_per_proposed:.3f} & "
                         f"{r.tokens_per_round:.2f} & {r.target_passes_per_token:.3f} & {r.draft_forwards_per_token:.2f} & "
                         f"{r.ms_per_token_spec:.1f} / {r.ms_per_token_target:.1f} & "
                         f"{c.S_hat_empirical_alpha:.3f} & {r.speedup_ratio_of_sums:.3f} & "
                         f"{b['point']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] \\\\")
        if g == 2:
            lines.append("\\midrule")
    (OUT / "t3_spec.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    task1(); task2a(); task2b(); task2c(); task3_distill(); task3_spec()
    for p in sorted(OUT.glob("*.tex")):
        print("==", p.name); print(p.read_text())
