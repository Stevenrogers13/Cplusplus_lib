#!/usr/bin/env python3
"""Reads the CSV files written by transeq_benchmark and produces the comparison plots, tables and report.

usage:  python3 python/analyze.py [--results results] [--out results/plots] [--deriv-weight 1.0]

Outputs (in --out):  fig1..fig8 PNG files, scorecard.csv, per_problem_table.csv
         and (in --results):  report.txt
--deriv-weight  cost of one derivative evaluation relative to one function evaluation (default 1).
                Newton's "cost" = f_evals + deriv_weight * df_evals.  Use 0.5 if f' is cheap, 2 if it is expensive.
"""
import argparse
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ------------------------------------------------------------------ style
METHODS = ["Bisection", "FalsePosition", "Illinois", "Brent", "Secant", "Newton", "Steffensen", "FixedPoint"]
LABEL = {"Bisection": "Bisection", "FalsePosition": "False position", "Illinois": "Illinois", "Brent": "Brent",
         "Secant": "Secant", "Newton": "Newton", "Steffensen": "Steffensen", "FixedPoint": "Fixed point"}
BRACKET = {"Bisection", "FalsePosition", "Illinois", "Brent"}
# fixed categorical slots (validated default palette, light surface); colour follows the method, never its rank
COLOR = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
MARKER = dict(zip(METHODS, ["o", "s", "^", "D", "v", "P", "X", "*"]))
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
THEORY_ORDER = {"FalsePosition": 1.0, "Illinois": 1.44, "Brent": 1.84, "Secant": 1.618, "Newton": 2.0,
                "Steffensen": 2.0, "FixedPoint": 1.0}
FLOOR = 1e-17  # errors of exactly 0 are drawn here on log axes

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#eaf2fc", "#9cc4f0", "#257de0", "#0d3f7f"])


def short(name, n=22):
    return name if len(name) <= n else name[: n - 1] + "…"


def method_legend(fig, methods=METHODS, ncol=8, y=0.0):
    handles = [Line2D([0], [0], color=COLOR[m], marker=MARKER[m], ms=6, lw=1.6, ls="-" if m in BRACKET else "--",
                      label=LABEL[m]) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=9,
               handlelength=2.6, columnspacing=1.4)


def save(fig, out, name, dpi):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)


# ------------------------------------------------------------------ loading
def load(results):
    need = ["summary.csv", "history.csv", "tolsweep.csv", "basin.csv", "problems.csv", "meta.csv"]
    for f in need:
        if not os.path.exists(os.path.join(results, f)):
            sys.exit(f"missing {f} in {results}/ - run ./build/transeq_benchmark --out {results} first")
    d = {f.split(".")[0]: pd.read_csv(os.path.join(results, f)) for f in need}
    d["meta"] = dict(zip(d["meta"].key, d["meta"].value))
    return d


# ------------------------------------------------------------------ figures
def fig_convergence(d, out, dpi):
    probs, hist = d["problems"], d["history"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5))
    for ax, (_, p) in zip(axes.flat, probs.iterrows()):
        h = hist[hist.problem_id == p.problem_id]
        for m in METHODS:
            hm = h[h.method == m]
            if hm.empty:
                continue
            err = np.clip(hm.abs_error.to_numpy(), FLOOR, None)
            ax.plot(hm.iter, err, color=COLOR[m], marker=MARKER[m], ms=4.5, lw=1.4, ls="-" if m in BRACKET else "--",
                    markeredgecolor=SURFACE, markeredgewidth=0.6)
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 1e2)
        ax.set_title(f"{p.problem_id}. {p.problem}", loc="left")
        ax.set_xlabel("iteration")
        ax.set_ylabel("|x - root|")
        ax.axhline(float(d["meta"]["xtol"]), color=INK2, lw=0.8, ls=":")
        ax.set_xlim(left=0)
    fig.suptitle("Convergence: error of each iterate (dotted line = requested tolerance; errors of 0 are drawn at 1e-17)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    method_legend(fig, y=0.005)
    save(fig, out, "fig1_convergence.png", dpi)


def heatmap(ax, df, ok, title, fmt, unit_note, status_df):
    """df: rows = methods, cols = problem ids (float, NaN = not applicable); ok: bool frame (reached intended root)."""
    vals = df.to_numpy(dtype=float)
    shown = np.where(ok.to_numpy(), vals, np.nan)
    norm = LogNorm(vmin=np.nanmin(vals[ok.to_numpy()]), vmax=np.nanmax(vals[ok.to_numpy()]))
    ax.imshow(np.ma.masked_invalid(shown), cmap=SEQ, norm=norm, aspect="auto")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels([str(c) for c in df.columns])
    ax.set_yticks(range(df.shape[0]))
    ax.set_yticklabels([LABEL[m] for m in df.index])
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, df.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, df.shape[0], 1), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, m in enumerate(df.index):
        for j, c in enumerate(df.columns):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", color=INK2, fontsize=8)
            elif not ok.iloc[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#bdbdbd", lw=0))
                st = status_df.iloc[i, j]
                ax.text(j, i, "FAIL\n" + st, ha="center", va="center", color=INK, fontsize=6.8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.9))
            else:
                dark = norm(v) > 0.55
                ax.text(j, i, fmt(v), ha="center", va="center", color="#ffffff" if dark else INK, fontsize=8.5)
    ax.set_title(title, loc="left")
    ax.set_xlabel("problem number (see problems.csv)   -   " + unit_note, color=INK2)


def pivot(summary, col):
    return summary.pivot(index="method", columns="problem_id", values=col).reindex(METHODS)


def fig_heatmaps(d, out, dpi, w):
    s = d["summary"].copy()
    s["cost"] = s.f_evals + w * s.df_evals
    ok = pivot(s, "on_target").fillna(0).astype(bool)
    stat = pivot(s, "status").fillna("")
    stat = stat.apply(lambda col: col.map(lambda x: {"MaxIterations": "max iter", "Diverged": "diverged",
                                                      "Stagnation": "stagnated", "DerivativeZero": "f'=0",
                                                      "Converged": "wrong root", "NonFinite": "NaN/inf",
                                                      "InvalidBracket": "no bracket"}.get(x, x)))
    leg = [Patch(facecolor="#ffffff", edgecolor="#bdbdbd", hatch="////", label="did not reach the intended root"),
           Patch(facecolor="#eaf2fc", label="low"), Patch(facecolor="#0d3f7f", label="high")]
    for name, col, fmt, title, note, fn in [
        ("fig2_cost.png", "cost", lambda v: f"{v:.0f}" if v == int(v) else f"{v:.1f}",
         "Cost to reach the tolerance: function evaluations" + ("" if w == 1 else f" (+{w:g} x derivative evals)"),
         "darker = more evaluations", "cost"),
        ("fig3_time.png", "time_ns_median", lambda v: f"{v:.0f}" if v < 1000 else f"{v/1000:.1f}µ",
         "Wall-clock time per solve (nanoseconds, µ = microseconds; median of 31 batches)", "darker = slower", "time")]:
        fig, ax = plt.subplots(figsize=(11.5, 4.6))
        heatmap(ax, pivot(s, col), ok, title, fmt, note, stat)
        ax.legend(handles=[leg[0]], loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8.5)
        save(fig, out, name, dpi)


def fig_accuracy(d, out, dpi):
    s, probs = d["summary"], d["problems"]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    n = len(probs)
    off = np.linspace(-0.32, 0.32, len(METHODS))
    for _, p in probs.iterrows():
        y0 = n - p.problem_id
        for k, m in enumerate(METHODS):
            r = s[(s.problem_id == p.problem_id) & (s.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            e = max(r.abs_error, FLOOR)
            off_scale = e > 10
            e = min(e, 10)
            ok = bool(r.on_target)
            ax.plot(e, y0 + off[k], marker=MARKER[m], ms=7, color=COLOR[m] if ok else SURFACE, markeredgecolor=COLOR[m],
                    markeredgewidth=1.4, ls="none")
            if off_scale:
                ax.annotate("off scale", (e, y0 + off[k]), xytext=(-6, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=6.5, color=INK2)
    ax.axvline(float(d["meta"]["xtol"]), color=INK2, ls=":", lw=1)
    ax.text(float(d["meta"]["xtol"]) * 1.4, n + 0.45, "requested tolerance", fontsize=8, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(3e-18, 30)
    ax.set_ylim(0.35, n + 0.7)
    ax.set_yticks([n - i for i in probs.problem_id])
    ax.set_yticklabels([f"{i}. {short(nm)}" for i, nm in zip(probs.problem_id, probs.problem)])
    ax.set_xlabel("final error |x - root|   (leftmost column = exactly 0, i.e. as accurate as double precision allows)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy actually achieved (filled = reached the intended root, hollow = failed)", loc="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    method_legend(fig, y=0.0)
    save(fig, out, "fig4_accuracy.png", dpi)


def fig_tolsweep(d, out, dpi, w):
    t = d["tolsweep"].copy()
    t["cost"] = t.f_evals + w * t.df_evals
    # intended root: error below 1e-6, or (for loose tolerances) within 100x the requested tolerance
    t["ok"] = (t.converged == 1) & (t.abs_error < np.maximum(1e-6, 100 * 10.0 ** (-t.tol_exp)))
    t = t[t.ok]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for m in METHODS:
        g = t[t.method == m].groupby("tol_exp")
        med_cost, med_err = g.cost.median(), g.abs_error.median().clip(lower=FLOOR)
        kw = dict(color=COLOR[m], marker=MARKER[m], ms=5, lw=1.5, ls="-" if m in BRACKET else "--",
                  markeredgecolor=SURFACE, markeredgewidth=0.6)
        axes[0].plot(med_cost.index, med_cost.values, **kw)
        axes[1].plot(med_err.index, med_err.values, **kw)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("requested accuracy: tolerance = 10^-n")
    axes[0].set_ylabel("evaluations needed (median over problems)")
    axes[0].set_title("Cost of each extra digit", loc="left")
    axes[1].set_yscale("log")
    axes[1].plot(range(1, 15), [10.0 ** -k for k in range(1, 15)], color=INK2, lw=0.9, ls=":")
    axes[1].text(1.2, 10.0 ** -13.2, "error = tolerance", color=INK2, fontsize=8)
    axes[1].set_xlabel("requested accuracy: tolerance = 10^-n")
    axes[1].set_ylabel("error actually obtained (median)")
    axes[1].set_title("Obtained accuracy vs requested", loc="left")
    for ax in axes:
        ax.set_xticks(range(1, 15))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    method_legend(fig, y=0.0)
    save(fig, out, "fig5_tolerance_sweep.png", dpi)


def fig_basin(d, out, dpi):
    b, probs = d["basin"], d["problems"]
    order = ["Newton", "Secant", "Steffensen", "FixedPoint"]
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#f2a600", "#257de0"])  # failed / converged elsewhere / intended root
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.5))
    for ax, (_, p) in zip(axes.flat, probs.iterrows()):
        g = b[b.problem_id == p.problem_id]
        rows, ytl = [], []
        for m in order:
            gm = g[g.method == m]
            if gm.empty:
                continue
            code = np.where(gm.on_target == 1, 2, np.where(gm.converged == 1, 1, 0))
            rows.append(code)
            ytl.append(LABEL[m])
        x = g[g.method == "Newton"].x0.to_numpy()
        ax.imshow(np.array(rows), cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest",
                  extent=(x[0], x[-1], len(rows) - 0.5, -0.5))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(ytl, fontsize=8)
        ax.set_title(f"{p.problem_id}. {p.problem}", loc="left")
        ax.set_xlabel("starting point x0")
        ax.grid(False)
        ax.axvline(p.ref_root, color=INK, lw=0.9, ls=":")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Where can you start? (601 starting points per problem; dotted line = the intended root)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.legend(handles=[Patch(color="#257de0", label="converged to the intended root"),
                        Patch(color="#f2a600", label="converged, but to a different root"),
                        Patch(color="#d9d9d9", label="failed (diverged / stagnated / iteration limit)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    save(fig, out, "fig6_basin.png", dpi)


def observed_orders(d):
    """Estimate the order p from consecutive errors: p ~ log(e[k+1]/e[k]) / log(e[k]/e[k-1])."""
    h = d["history"]
    rows = []
    for (pid, m), g in h.groupby(["problem_id", "method"]):
        e = g.abs_error.to_numpy()
        ps = []
        for k in range(1, len(e) - 1):
            e0, e1, e2 = e[k - 1], e[k], e[k + 1]
            if min(e0, e1, e2) < 1e-13 or not (e0 > e1 > e2) or e0 > 0.3:
                continue
            p = np.log(e2 / e1) / np.log(e1 / e0)
            if 0.5 < p < 4:
                ps.append(p)
        if len(ps) >= 1:
            rows.append((pid, m, float(np.median(ps)), len(ps)))
    return pd.DataFrame(rows, columns=["problem_id", "method", "order", "n"])


def fig_order(d, out, dpi):
    o = observed_orders(d)
    o = o[o.method != "Bisection"]  # bisection's error is not monotone; it is first order by construction
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ms = [m for m in METHODS if m != "Bisection"]
    rng = np.random.default_rng(1)
    for i, m in enumerate(ms):
        v = o[o.method == m].order.to_numpy()
        ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, ls="none", marker=MARKER[m], ms=7, color=COLOR[m],
                markeredgecolor=SURFACE, markeredgewidth=0.6, alpha=0.9)
        if len(v):
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=2)
        ax.plot(i, THEORY_ORDER[m], marker="_", ms=26, mew=2, color=INK2)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([LABEL[m] for m in ms])
    ax.set_ylabel("observed order of convergence p")
    ax.set_ylim(0.5, 3.4)
    ax.grid(axis="x", visible=False)
    ax.set_title("Observed order of convergence per problem (dots), median (black bar), textbook value (grey dash)", loc="left")
    ax.text(0.99, 0.02, "Newton on the triple root and similar multiple-root cases fall to p = 1;\n"
                        "the few points before double precision is reached make single estimates noisy.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig7_order.png", dpi)
    return o


def scorecard(d, w):
    s = d["summary"].copy()
    s["cost"] = s.f_evals + w * s.df_evals
    # problems that every applicable method solved at the intended root -> fair head-to-head set
    solved_by_all = s.groupby("problem_id").on_target.min()
    common = list(solved_by_all[solved_by_all == 1].index)
    b = d["basin"]
    o = observed_orders(d)
    rows = []
    for m in METHODS:
        sm = s[s.method == m]
        c = sm[sm.problem_id.isin(common)]
        basin = b[b.method == m]
        rows.append({
            "method": m,
            "type": "bracketing" if m in BRACKET else "open",
            "problems_solved": int(sm.on_target.sum()),
            "problems_attempted": len(sm),
            "geomean_cost_common": float(np.exp(np.log(c.cost).mean())) if len(c) else np.nan,
            "geomean_time_ns_common": float(np.exp(np.log(c.time_ns_median).mean())) if len(c) else np.nan,
            "worst_cost_solved": float(sm[sm.on_target == 1].cost.max()) if sm.on_target.any() else np.nan,
            "basin_success_pct": 100 * basin.on_target.mean() if len(basin) else np.nan,
            "median_observed_order": float(o[o.method == m].order.median()) if m != "Bisection" and (o.method == m).any() else np.nan,
        })
    sc = pd.DataFrame(rows)
    ref = sc.loc[sc.method == "Bisection"]
    sc["cost_vs_bisection_x"] = ref.geomean_cost_common.iloc[0] / sc.geomean_cost_common
    sc["time_vs_bisection_x"] = ref.geomean_time_ns_common.iloc[0] / sc.geomean_time_ns_common
    return sc, common


def fig_overall(d, out, dpi, sc, common):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1, 1, 1]})
    y = np.arange(len(METHODS))[::-1]
    labels = [f"{LABEL[m]}  ({int(r.problems_solved)}/{int(r.problems_attempted)})" for m, (_, r) in zip(METHODS, sc.iterrows())]
    for ax, col, ttl, fmt in [(axes[0], "geomean_cost_common", f"Evaluations (geometric mean, {len(common)} problems all methods solve)", "{:.1f}"),
                              (axes[1], "geomean_time_ns_common", "Time per solve in ns (same problems)", "{:.0f}")]:
        v = sc[col].to_numpy()
        ax.barh(y, v, height=0.5, color=[COLOR[m] for m in METHODS], edgecolor="none")
        for yi, vi in zip(y, v):
            ax.text(vi, yi, "  " + fmt.format(vi), va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(y))
        ax.set_title(ttl, loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, np.nanmax(v) * 1.18)
    axes[0].set_xlabel("lower is better        label: (problems solved / attempted)")
    axes[1].set_xlabel("lower is better")
    v = sc.basin_success_pct.to_numpy()
    ax = axes[2]
    for yi, vi, m in zip(y, v, METHODS):
        if np.isnan(vi):
            ax.barh(yi, 100, height=0.5, color=COLOR[m], alpha=0.25)
            ax.text(100, yi, "  100% (bracket)", va="center", fontsize=8.5, color=INK2)
        else:
            ax.barh(yi, vi, height=0.5, color=COLOR[m])
            ax.text(vi, yi, f"  {vi:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(y))
    ax.set_xlim(0, 135)
    ax.set_title("Starting points reaching the intended root (%)", loc="left", fontsize=9.5)
    ax.set_xlabel("higher is better")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig8_overall.png", dpi)


# ------------------------------------------------------------------ text outputs
def write_report(d, results, sc, common, w, o):
    s, probs, meta = d["summary"], d["problems"], d["meta"]
    s = s.copy()
    s["cost"] = s.f_evals + w * s.df_evals
    L = []
    P = L.append
    P("TRANSEQ - COMPARISON REPORT (generated by python/analyze.py)")
    P("=" * 78)
    P(f"tolerance xtol = {meta['xtol']}   max iterations = {meta['max_iter']}   timing repeats = {meta['repeats']}")
    P(f"compiler: {meta['compiler']}")
    P(f"cost = function evaluations + {w:g} x derivative evaluations")
    P("A method 'solves' a problem only if it converged AND ended at the intended root (|error| < 1e-6).")
    P("Timings are from one machine/run and vary a few % (more on a busy machine); evaluation counts are exact.")
    P("")
    P("PROBLEMS")
    P("-" * 78)
    for _, p in probs.iterrows():
        P(f"{p.problem_id}. {p.problem:<24} root = {p.ref_root:.15g}   bracket [{p.a:g}, {p.b:g}]  x0 = {p.x0:g}")
        P(f"   {p.note}")
    P("")
    P("PER-PROBLEM RESULTS  (iterations / total evaluations / time ns / final error)")
    P("-" * 78)
    for _, p in probs.iterrows():
        g = s[s.problem_id == p.problem_id]
        P(f"\n{p.problem_id}. {p.problem}")
        P(f"   {'method':<15}{'result':<18}{'iters':>6}{'evals':>7}{'time ns':>9}{'error':>12}")
        for m in METHODS:
            r = g[g.method == m]
            if r.empty:
                continue
            r = r.iloc[0]
            res = "ok" if r.on_target else ("WRONG ROOT" if r.converged else r.status)
            P(f"   {LABEL[m]:<15}{res:<18}{int(r.iterations):>6}{r.cost:>7.4g}{r.time_ns_median:>9.0f}{r.abs_error:>12.2e}")
        okg = g[g.on_target == 1]
        if len(okg):
            P(f"   -> fewest evaluations: {LABEL[okg.loc[okg.cost.idxmin()].method]} ({okg.cost.min():.4g});  "
              f"fastest: {LABEL[okg.loc[okg.time_ns_median.idxmin()].method]} ({okg.time_ns_median.min():.0f} ns)")
    P("")
    P("OVERALL SCORECARD")
    P("-" * 78)
    P(f"Head-to-head set = problems every applicable method solved: {common}")
    P(f"{'method':<15}{'solved':>8}{'evals(gm)':>11}{'time ns(gm)':>13}{'vs bisect':>11}{'basin %':>9}{'order p':>9}")
    for _, r in sc.iterrows():
        basin = "bracket" if np.isnan(r.basin_success_pct) else f"{r.basin_success_pct:.0f}"
        order = "-" if np.isnan(r.median_observed_order) else f"{r.median_observed_order:.2f}"
        P(f"{LABEL[r.method]:<15}{int(r.problems_solved):>4}/{int(r.problems_attempted):<3}{r.geomean_cost_common:>11.1f}"
          f"{r.geomean_time_ns_common:>13.0f}{r.cost_vs_bisection_x:>10.1f}x{basin:>9}{order:>9}")
    P("  (gm = geometric mean; 'vs bisect' = how many times fewer evaluations than bisection)")
    P("")
    P("FAILURES AND WRONG ROOTS")
    P("-" * 78)
    bad = s[s.on_target == 0]
    if bad.empty:
        P("none")
    for _, r in bad.iterrows():
        P(f"  problem {r.problem_id} ({r.problem}), {LABEL[r.method]}: {r.status}, ended at x = {r.root:.6g} "
          f"(error {r.abs_error:.2e}) after {int(r.iterations)} iterations")
    P("")
    P("STARTING-POINT ROBUSTNESS (open methods; % of 601 starting points reaching the intended root)")
    P("-" * 78)
    b = d["basin"]
    tab = b.groupby(["problem_id", "method"]).on_target.mean().unstack().reindex(columns=["Newton", "Secant", "Steffensen", "FixedPoint"]) * 100
    P(f"{'problem':<28}" + "".join(f"{LABEL[m]:>14}" for m in tab.columns))
    for pid, row in tab.iterrows():
        nm = probs.set_index("problem_id").problem[pid]
        P(f"{pid}. {short(nm, 24):<25}" + "".join(f"{'-' if np.isnan(v) else f'{v:.0f}':>14}" for v in row))
    with open(os.path.join(results, "report.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("  wrote", os.path.join(results, "report.txt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--deriv-weight", type=float, default=1.0)
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "plots")
    os.makedirs(out, exist_ok=True)
    d = load(a.results)
    print("plots:")
    fig_convergence(d, out, a.dpi)
    fig_heatmaps(d, out, a.dpi, a.deriv_weight)
    fig_accuracy(d, out, a.dpi)
    fig_tolsweep(d, out, a.dpi, a.deriv_weight)
    fig_basin(d, out, a.dpi)
    o = fig_order(d, out, a.dpi)
    sc, common = scorecard(d, a.deriv_weight)
    fig_overall(d, out, a.dpi, sc, common)
    sc.to_csv(os.path.join(out, "scorecard.csv"), index=False)
    s = d["summary"].copy()
    s["cost"] = s.f_evals + a.deriv_weight * s.df_evals
    s.to_csv(os.path.join(out, "per_problem_table.csv"), index=False)
    write_report(d, a.results, sc, common, a.deriv_weight, o)


if __name__ == "__main__":
    main()
