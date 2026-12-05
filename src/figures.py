"""Report figures (300 dpi PNG, written to data/results/figures/). Run from the repository root:
    python -m src.figures            all figures whose inputs exist
    python -m src.figures gantt arrivals gain frontier

gantt     gantt_real_instance.png   P100_n50_rho1.0 under FCFS and the MILP (lam = 0), shared time axis
gain      gain_vs_load.png          MILP % gain vs best heuristic and vs FCFS_BF, by rho (robustness_summary.csv)
arrivals  arrivals_window.png       submission times in the main window, all candidates vs the n=100 sample
frontier  fairness_frontier_ci.png  lambda frontier over 5 seeds (fairness_lambda_seeds.csv)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

from src.heuristics import run_rule  # noqa: E402
from src.make_instance import INST_DIR, ROOT, _candidates, load_instance  # noqa: E402
from src.metrics import check_schedule, evaluate  # noqa: E402

RESULTS = ROOT / "data" / "results"
FIG = RESULTS / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (validated all-pairs)
MARKERS = ["o", "s", "^"]
DURATION_CMAP = LinearSegmentedColormap.from_list("dur", plt.cm.Blues(np.linspace(0.25, 1.0, 256)))

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- (a) Gantt
def assign_rows(inst, G, S):
    """GPU rows for each job: at its start, prefer the lowest block of g free consecutive rows, else the
    lowest g free rows. Returns a list of row lists. Asserts no row runs two jobs at once."""
    p, g = inst["p"].to_numpy(), inst["g"].to_numpy()
    free_at = np.zeros(G, dtype=int)                 # slot from which each row is free
    rows = [None] * len(S)
    for j in sorted(range(len(S)), key=lambda j: (S[j], -g[j], j)):
        free = np.where(free_at <= S[j])[0]
        assert len(free) >= g[j], "capacity exceeded"
        block = next((list(range(k, k + g[j])) for k in range(G - g[j] + 1)
                      if all(free_at[k:k + g[j]] <= S[j])), None)
        rows[j] = block if block is not None else free[:g[j]].tolist()
        free_at[rows[j]] = S[j] + p[j]
    # independent check: per row, intervals do not overlap
    for row in range(G):
        iv = sorted((S[j], S[j] + p[j]) for j in range(len(S)) if row in rows[j])
        assert all(a[1] <= b[0] for a, b in zip(iv, iv[1:])), f"overlap on GPU row {row}"
    return rows


def _gantt_panel(ax, inst, G, S, title, norm, slot_h):
    p = inst["p"].to_numpy()
    rows = assign_rows(inst, G, S)
    for j, rr in enumerate(rows):
        color = DURATION_CMAP(norm(p[j] * slot_h * 60))
        rr = sorted(rr)
        runs, start = [], rr[0]                        # contiguous runs of rows
        for a, b in zip(rr, rr[1:] + [None]):
            if b != a + 1:
                runs.append((start, a))
                start = b
        for lo, hi in runs:
            ax.add_patch(plt.Rectangle((S[j] * slot_h, lo + 0.06), p[j] * slot_h, hi - lo + 0.88,
                                       facecolor=color, edgecolor="white", lw=0.8))
    ax.set_ylim(0, G)
    ax.set_yticks(np.arange(G) + 0.5, [str(k + 1) for k in range(G)])
    ax.set_ylabel("GPU")
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left")


def fig_gantt():
    from src.milp import solve_milp
    name = "P100_n50_rho1.0"
    inst, meta = load_instance(INST_DIR / f"{name}.csv")
    G, delta = meta["G"], meta["delta_min"]
    slot_h = delta / 60
    S_fcfs = run_rule(inst, G, "FCFS")
    res = solve_milp(inst, G, lam=0, time_limit=300, grb_params={"Seed": 0})
    S_milp = res["S"]
    saved = pd.read_csv(RESULTS / "milp.csv").set_index("instance").loc[name]
    panels = []
    for label, S in (("FCFS", S_fcfs), ("MILP (min. total flow)", S_milp)):
        check_schedule(inst, G, S)
        m = evaluate(inst, G, S)
        panels.append((label, S, m))
    assert panels[1][2]["total_flow"] == saved.total_flow, "MILP optimum differs from milp.csv"

    durations = inst["p"].to_numpy() * delta
    norm = Normalize(durations.min(), durations.max())
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    for ax, (label, S, m) in zip(axes, panels):
        title = (f"{label}: total flow {m['total_flow']} slots, "
                 f"avg flow {m['avg_flow']:.2f} slots ({m['avg_flow'] * delta:.0f} min)")
        _gantt_panel(ax, inst, G, S, title, norm, slot_h)
    end = max((S + inst["p"].to_numpy()).max() for _, S, _ in panels) * slot_h
    axes[1].set_xlim(0, np.ceil(end))
    axes[1].set_xlabel("Time since first arrival (hours)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DURATION_CMAP)
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Job duration (min)")
    cb.outline.set_visible(False)
    fig.suptitle(f"{name}: {meta['n']} jobs on G = {G} GPUs (5-min slots); bar height = GPUs used",
                 x=0.07, ha="left", fontsize=10)
    fig.savefig(FIG / "gantt_real_instance.png")
    plt.close(fig)
    print("gantt:", {lab: m["total_flow"] for lab, _, m in panels})


# ---------------------------------------------------------------- (b) gain vs load
def fig_gain():
    s = pd.read_csv(RESULTS / "robustness_summary.csv")
    s = s[s.grouping == "rho_n"]
    panels = [("gain_vs_best_heur_pct", "vs best of FCFS / SJF / EDF"),
              ("gain_vs_fcfs_bf_pct", "vs FCFS with backfilling")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ns = sorted(s.n.unique())
    for ax, (col, title) in zip(axes, panels):
        for k, n in enumerate(ns):
            d = s[s.n == n].sort_values("rho_target")
            x = d.rho_target + (k - (len(ns) - 1) / 2) * 0.025
            y = d[f"{col}_mean"]
            err = [y - d[f"{col}_ci_lo"], d[f"{col}_ci_hi"] - y]
            ax.errorbar(x, y, yerr=err, color=SERIES[k], marker=MARKERS[k], ms=5, lw=1.6, capsize=2.5,
                        elinewidth=1, mec="white", mew=0.8, label=f"n = {int(n)}")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(sorted(s.rho_target.unique()))
        ax.set_xlabel("Target load ρ")
        ax.set_title(f"MILP gain {title}", loc="left")
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        _grid(ax)
    axes[0].set_ylabel("Reduction in average flow time (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(ns), loc="upper center", bbox_to_anchor=(0.5, 1.07))
    lo, hi = int(s.n_reps.min()), int(s.n_reps.max())
    reps = f"{lo}" if lo == hi else f"{lo}–{hi}"
    fig.text(0.0, -0.04, f"Mean over 3 windows × 10 seeds ({reps} instances per point; points offset "
             "horizontally for legibility); error bars: 95% t-interval.", color=INK2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "gain_vs_load.png")
    plt.close(fig)


# ---------------------------------------------------------------- (c) arrivals
def fig_arrivals(t0=5385600, window_hours=4, n=100, seed=0):
    from src.make_instance import load_jobs
    jobs = load_jobs()
    cand = _candidates(jobs, "P100", 2, 8)
    cand = cand[(cand.submit_time >= t0) & (cand.submit_time < t0 + window_hours * 3600)]
    sample = cand.sample(n, random_state=seed)            # same draw as make_instance(n=100, seed=0)
    bins = np.arange(0, window_hours * 60 + 10, 10)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.hist((cand.submit_time - t0) / 60, bins=bins, color="#a9cbf2", edgecolor="white", lw=0.8,
            label=f"all candidate jobs (N = {len(cand)})")
    ax.hist((sample.submit_time - t0) / 60, bins=bins, color=SERIES[0], edgecolor="white", lw=0.8,
            label=f"n = {n} sampled instance (seed {seed})")
    ax.set_xlim(0, window_hours * 60)
    ax.set_xticks(np.arange(0, window_hours * 60 + 1, 30))
    ax.set_xlabel("Submission time since window start (min; 10-min bins)")
    ax.set_ylabel("Jobs submitted")
    first_half = ((cand.submit_time - t0) < window_hours * 1800).mean()
    ax.set_title(f"Arrivals in the main window (T0 = {t0}): {first_half:.0%} of candidates arrive "
                 f"in the first {window_hours // 2} h", loc="left")
    ax.legend(frameon=False)
    _grid(ax)
    fig.tight_layout()
    fig.savefig(FIG / "arrivals_window.png")
    plt.close(fig)


# ---------------------------------------------------------------- (d) frontier over seeds
def fig_frontier():
    d = pd.read_csv(RESULTS / "fairness_lambda_seeds.csv")
    milp = d[d.method == "MILP"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for seed, ds in milp.groupby("seed"):
        ds = ds.sort_values("lambda")
        ax.plot(ds.max_user_wait, ds.avg_flow, color=SERIES[0], alpha=0.25, lw=1, marker="o", ms=3,
                label="MILP frontier, one per seed" if seed == milp.seed.min() else None)
    mean = milp.groupby("lambda")[["max_user_wait", "avg_flow"]].mean().sort_index()
    ax.plot(mean.max_user_wait, mean.avg_flow, color=SERIES[0], lw=2, marker="o", ms=6, mec="white",
            mew=1, label="MILP, mean over seeds", zorder=3)
    for lam in (0, 10, 100):
        if lam in mean.index:
            ax.annotate(f"λ={lam}", mean.loc[lam], textcoords="offset points", xytext=(5, 4),
                        color=INK2, fontsize=7.5)
    heur = d[d.method != "MILP"].groupby("method")[["max_user_wait", "avg_flow"]].mean()
    for mk, rule in zip(("^", "D", "v", "P"), ["FCFS", "FCFS_BF", "SJF", "EDF"]):
        if rule in heur.index:
            h = heur.loc[rule]
            ax.scatter(h.max_user_wait, h.avg_flow, marker=mk, s=36, color=INK2, zorder=3)
            ax.annotate(rule, (h.max_user_wait, h.avg_flow), textcoords="offset points", xytext=(5, -3),
                        fontsize=8, color=INK)
    ax.set_xlabel("Worst user's average wait (slots of 5 min)")
    ax.set_ylabel("Average flow time (slots of 5 min)")
    ax.set_xlim(0, max(milp.max_user_wait.max(), heur.max_user_wait.max()) * 1.18)
    ax.set_ylim(0, heur.avg_flow.max() * 1.1)
    ax.set_title(f"Fairness frontier, n = 50, ρ = 1.0, seeds 0–{milp.seed.max()} (main window)", loc="left")
    ax.legend(frameon=False, loc="lower left")
    _grid(ax, "both")
    fig.text(0.0, -0.02, "Heuristic markers: mean over the same seeds.", color=INK2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fairness_frontier_ci.png")
    plt.close(fig)


FIGS = dict(gantt=fig_gantt, gain=fig_gain, arrivals=fig_arrivals, frontier=fig_frontier)

if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
        print("wrote", name)
