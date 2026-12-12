"""Make the paper's figures as vector PDFs sized for the IEEE two-column layout.

Reads results/synthetic/*.csv and the exported histories in data/*.json from this
repository and writes paper/figures/*.pdf (README.md, "Reproduce the paper figures"). All numbers use the shared reference
(diversity of items 0-19) and the 10% false-alarm target unless a figure says otherwise.
Seeds: calibration 0-4, evaluation 5-9 (cases from seed 5), MF seed 123.

Usage: python paper/make_figures.py [--repo PATH]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
DEFAULT_REPO = Path(__file__).resolve().parents[1]  # the repository root
COL, FULL = 3.5, 7.16  # IEEE column and page widths in inches

# One color per detector, the same as in the tool; line styles add a second cue.
DET = ("cumulative", "rolling10", "rolling20")
NAME = {"cumulative": "Cumulative", "rolling10": "Rolling-10", "rolling20": "Rolling-20"}
COLOR = {"cumulative": "#eb6834", "rolling10": "#2a78d6", "rolling20": "#1d9e75", "recent_vs_early": "#7f77dd"}
STYLE = {"cumulative": "-", "rolling10": "-.", "rolling20": "--", "recent_vs_early": ":"}
INK, MUTED, GRID, CHANGE = "#1f2328", "#6e7781", "#e6e6e6", "#d6336c"

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8c959f",
    "axes.titlelocation": "left", "pdf.fonttype": 42, "lines.linewidth": 1.2, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def series(record, name):
    """A detector series as floats, with NaN where the series is undefined."""
    return np.array([np.nan if v is None else v for v in record["series"][name]])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def fig_scenarios(syn):
    """Figure 1: one synthetic user's three histories, identical until the change point."""
    user = {r["scenario"]: r for r in syn if r["user"] == 0}
    fig, axes = plt.subplots(3, 1, figsize=(COL, 2.9), sharex=True, sharey=True)
    for ax, sc in zip(axes, ("stationary", "abrupt", "gradual")):
        r = user[sc]
        for d in DET:
            ax.plot(series(r, d), STYLE[d], color=COLOR[d], label=NAME[d])
        if r["t_star"] is not None:
            ax.axvline(r["t_star"], color=CHANGE, lw=1)
            ax.text(r["t_star"] + 1.5, 0.9, f"change at {r['t_star']}", color=CHANGE, fontsize=6.3, va="top",
                    transform=ax.get_xaxis_transform())
        ax.axvspan(0, 19, color="#f2f2f2", zorder=0)
        ax.set_title(sc.capitalize(), pad=2)
        ax.set_ylim(0.15, 0.75)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[2].text(9.5, 0.18, "items\n0–19", ha="center", va="bottom", fontsize=5.8, color=MUTED)
    axes[1].set_ylabel("Diversity (mean pairwise cosine distance)")
    axes[2].set_xlabel("Step (0-based)")
    axes[2].set_xlim(0, 119)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.99), handlelength=2.2)
    fig.subplots_adjust(hspace=0.45)
    save(fig, "fig_scenarios")


def fig_pipeline():
    """Figure 2: the method pipeline, boxes and arrows only."""
    fill = {"syn": "#e8f0fb", "mf": "#f3ecfb", "shared": "#f6f8fa", "tool": "#e9f6ef"}
    fig, ax = plt.subplots(figsize=(FULL, 1.75))
    ax.set_xlim(0, 14.3)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, kind):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fill[kind], ec="#8c959f", lw=0.8))
        ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="top", fontsize=6.8, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=5.8, color=MUTED, linespacing=1.3)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=MUTED, shrinkA=1, shrinkB=1))

    # Step 1: two sources; step 2: shared measure and rule; step 3: score or describe; step 4: the tool.
    box(0.05, 2.0, 2.75, 1.5, "Synthetic histories", "stationary, abrupt, gradual\nknown change point t*\n10 seeds × 500 users", "syn")
    box(0.05, 0.1, 2.75, 1.5, "MF simulation", "T-RECS: 20 random\n+ 100 MF steps\nseed 123, no t*", "mf")
    box(3.3, 1.05, 2.8, 1.5, "Diversity series", "mean pairwise cosine\ndistance of items, three\nwindows: cum., 10, 20", "shared")
    box(6.6, 1.05, 2.8, 1.5, "Alarm rule", "reference: items 0–19\n3 steps in a row below\n(1 − θ) × reference", "shared")
    box(9.9, 2.0, 2.5, 1.5, "Calibrate & score", "θ on seeds 0–4\nscore on seeds 5–9\nhit in [t*, t*+39]", "syn")
    box(9.9, 0.1, 2.5, 1.5, "Describe", "alarm timing vs\nnarrowing episodes", "mf")
    box(12.8, 0.75, 1.45, 2.1, "Linked tool", "overview\n↓\nmatrix\n↓\nhistory", "tool")
    for a, b in [((2.8, 2.75), (3.3, 2.1)), ((2.8, 0.85), (3.3, 1.5)), ((6.1, 1.8), (6.6, 1.8)), ((9.4, 2.1), (9.9, 2.7)),
                 ((9.4, 1.5), (9.9, 0.9)), ((12.4, 2.75), (12.8, 2.4)), ((12.4, 0.85), (12.8, 1.2))]:
        arrow(a, b)
    ax.text(11.15, 1.8, "θ reused for MF", ha="center", va="center", fontsize=6.2, color=MUTED, style="italic")
    save(fig, "fig_pipeline")


def fig_tradeoff(main):
    """Figure 4: detection rate and delay against the false-alarm target, per scenario and detector."""
    targets = ("0.05", "0.1", "0.2")
    # Step 1: put the realized false-alarm range of the three detectors under each target's tick.
    ticks = []
    for a in targets:
        fa = sorted({float(r["evaluation_false_alarm_rate"]) * 100 for r in main if r["target_false_alarm_rate"] == a})
        ticks.append(f"{float(a):.0%}\n{fa[0]:.1f}\u2013{fa[-1]:.1f}")
    # Step 2: columns are scenarios, rows are measures, one line per detector.
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.55), sharex=True, sharey="row")
    for j, sc in enumerate(("abrupt", "gradual")):
        for d in DET:
            sel = {r["target_false_alarm_rate"]: r for r in main if r["detector"] == d and r["scenario"] == sc}
            det = [int(sel[a]["hits"]) / int(sel[a]["users"]) * 100 for a in targets]
            delay = [float(sel[a]["mean_delay_steps_among_hits"]) for a in targets]
            for i, v in enumerate((det, delay)):
                axes[i, j].plot(range(3), v, STYLE[d], marker="o", ms=3, lw=1.1, color=COLOR[d],
                                label=NAME[d] if (i, j) == (0, 0) else None)
        axes[0, j].set_title(f"{sc.capitalize()} narrowing", pad=2)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xticks(range(3), ticks, fontsize=5.8)
        ax.set_xlim(-0.3, 2.3)
    axes[0, 0].set_ylim(20, 100)
    axes[1, 0].set_ylim(5, 30)
    axes[0, 0].set_ylabel("Detected (%)")
    axes[1, 0].set_ylabel("Delay (steps)")
    fig.supxlabel("False-alarm target (realized rates below, %)", fontsize=7, y=0.02)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.04), handlelength=2.2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=0.6)
    save(fig, "fig_tradeoff")


def fig_sweep(sweep):
    """Figure 5: Rolling-W detection rate and delay against W at the 10% target."""
    fig, axes = plt.subplots(2, 1, figsize=(COL, 2.7), sharex=True)
    style = {"abrupt": ("-", "o", "#24292f"), "gradual": ("--", "s", "#8c959f")}
    for ax, field, label in zip(axes, ("detection", "mean_delay"), ("Detection rate (%)", "Mean delay (steps)")):
        # Shade W = 20-30: gradual detection is within 0.4 points of its peak and abrupt within 1.6.
        ax.axvspan(19, 31, color="#f2f2f2", zorder=0)
        for sc, (ls, mk, c) in style.items():
            rows = [r for r in sweep if r["scenario"] == sc]
            w = [int(r["window"]) for r in rows]
            v = [float(r[field]) * (100 if field == "detection" else 1) for r in rows]
            ax.plot(w, v, ls, marker=mk, ms=3, color=c, label=f"{sc.capitalize()}")
        for w0, d in ((10, "rolling10"), (20, "rolling20")):
            ax.axvline(w0, color=COLOR[d], lw=0.8, ls=STYLE[d], zorder=1)
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylim(58, 98)
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("Rolling window size W (items)")
    axes[1].set_xticks(range(5, 61, 5))
    fas = [float(r["evaluation_fa"]) * 100 for r in sweep]
    axes[0].set_title(f"Each W calibrated to a 10% target (realized false alarms {min(fas):.1f}–{max(fas):.1f}%)", pad=2)
    save(fig, "fig_sweep")


def fig_diagnostics(alt, eq):
    """Figure 6: (a) detection under the known change point vs the pilot label; (b) equal-sample spread."""
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.2), gridspec_kw={"height_ratios": [1, 1.05], "hspace": 0.6})
    # Panel (a): grouped bars at the 10% target, abrupt and gradual together.
    ax = axes[0]
    rows = {(r["label"], r["detector"]): r for r in alt
            if r["seed"] == "all" and r["target_false_alarm_rate"] == "0.1" and r["true_scenario"] == "both"}
    for i, d in enumerate(DET):
        for j, (lab, hatch, alpha) in enumerate((("known_change", None, 1.0), ("pilot_label", "/////", 0.35))):
            r = rows[(lab, d)]
            v = float(r["detection_rate"]) * 100
            ax.bar(i + (j - 0.5) * 0.38, v, 0.36, color=COLOR[d], alpha=alpha, hatch=hatch, edgecolor=COLOR[d], lw=0.6)
            ax.text(i + (j - 0.5) * 0.38, v + 2, f"{v:.0f}%\nFA {float(r['false_alarm_rate']) * 100:.1f}%",
                    ha="center", va="bottom", fontsize=5.4, color=INK, linespacing=1.0)
    ax.set_xticks(range(3), [NAME[d] for d in DET])
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Detection rate (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.bar(0, 0, color="#8c959f", label="Known change point")
    ax.bar(0, 0, color="#8c959f", alpha=0.35, hatch="/////", edgecolor="#8c959f", label="Pilot label")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6)
    ax.set_title("(a) H1: scoring the same histories with the pilot label (10% target)", pad=2)
    # Panel (b): spread across stationary users over time.
    ax = axes[1]
    labels = {"cumulative": "Cumulative / reference", "rolling10": "Rolling-10 / reference",
              "rolling20": "Rolling-20 / reference", "recent_vs_early": "Recent 10 / earlier 10"}
    for m, lab in labels.items():
        pts = [(int(r["index"]), float(r["spread_p90_minus_p10"])) for r in eq if r["measure"] == m and int(r["index"]) >= 20]
        ax.plot(*zip(*pts), STYLE[m], color=COLOR[m], label=lab)
    ax.set_xlim(20, 119)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("Step (0-based)")
    ax.set_ylabel("Spread (p90 − p10)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=5.8, handlelength=2.2)
    ax.set_title("(b) Spread across 2,500 stationary users", pad=2)
    save(fig, "fig_diagnostics")


def history_panel(ax, strip, r, theta, title, episode=False):
    """One redrawn history view: series / reference, thresholds, first alarms, change point, topic strip."""
    ref = r["reference"]["startup"]["cumulative"]
    ax.axvspan(0, 19, color="#f2f2f2", zorder=0)
    if episode and r.get("episode"):
        e = r["episode"]
        ax.axvspan(e["start"], e["end"], color="#ece8f7", zorder=0)
        ax.text(e["start"] + 1, 1.36, "episode", fontsize=5.6, color="#6f5bb5", va="top")
    for d in DET:
        ax.plot(series(r, d) / ref, STYLE[d], color=COLOR[d], lw=0.9)
        ax.axhline(1 - theta[d], color=COLOR[d], lw=0.6, ls=(0, (2, 2)))
        a = r["alarms"]["startup"][d]["0.10"]
        if a is not None:
            ax.plot(a, series(r, d)[a] / ref, "o", ms=3.2, color=COLOR[d], mec="white", mew=0.5, zorder=4)
    if r["t_star"] is not None:
        ax.axvline(r["t_star"], color=CHANGE, lw=1)
    ax.set_xlim(0, 119)
    ax.set_ylim(0, 1.4)
    ax.set_title(title, pad=2, fontsize=6.8)
    ax.tick_params(labelbottom=False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    # The topic strip: one cell per step, colored by the consumed item's main topic.
    strip.imshow(np.array(r["topics"])[None, :], aspect="auto", cmap="tab20", vmin=0, vmax=19,
                 extent=(-0.5, 119.5, 0, 1), interpolation="nearest")
    strip.set_yticks([])
    strip.set_xlim(0, 119)
    for side in ("left", "top", "right"):
        strip.spines[side].set_visible(False)


def fig_cases(syn, mf, mfr, theta):
    """Figure 7: the four demonstration cases, redrawn from the tool's history view."""
    pick = {r["id"]: r for r in syn + mf + mfr}
    cases = [("s5-u0000-abrupt", "(A) abrupt, user 0", False),
             ("s5-u0022-stationary", "(B) stationary, user 22", False),
             ("s5-u0039-gradual", "(C) gradual, user 39", False),
             ("mf123-u0001", "(D) MF, user 1", True),
             ("mfr123-u0001", "(D′) MF with repeats, user 1", True)]
    fig = plt.figure(figsize=(FULL, 3.3))
    grid = fig.add_gridspec(4, 3, height_ratios=[5, 0.6, 5, 0.6], hspace=0.7, wspace=0.12)
    for k, (rid, title, ep) in enumerate(cases):
        row, colm = divmod(k, 3)
        ax = fig.add_subplot(grid[row * 2, colm])
        strip = fig.add_subplot(grid[row * 2 + 1, colm], sharex=ax)
        history_panel(ax, strip, pick[rid], theta, title, episode=ep)
        if colm:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Series / reference")
        strip.set_xticks([0, 20, 40, 60, 80, 100, 119])
    # The sixth cell holds the legend.
    leg = fig.add_subplot(grid[2:, 2])
    leg.axis("off")
    handles = [plt.Line2D([], [], ls=STYLE[d], color=COLOR[d], label=NAME[d]) for d in DET]
    handles += [plt.Line2D([], [], ls=(0, (2, 2)), color=MUTED, lw=0.8, label="threshold (1 − θ), 10% target"),
                plt.Line2D([], [], marker="o", ls="", color=MUTED, ms=3.5, label="first alarm"),
                plt.Line2D([], [], color=CHANGE, label="known change point t*"),
                plt.Rectangle((0, 0), 1, 1, color="#f2f2f2", label="reference period (items 0–19)"),
                plt.Rectangle((0, 0), 1, 1, color="#ece8f7", label="MF narrowing episode")]
    leg.legend(handles=handles, loc="center left", frameon=False, fontsize=6.3, handlelength=2.4)
    save(fig, "fig_cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    args = parser.parse_args()
    res = args.repo / "results" / "synthetic"
    OUT.mkdir(exist_ok=True)

    # Step 1: load results tables and the exported histories once.
    main_rows = read_csv(res / "synthetic_alarm_results.csv")
    theta = {r["detector"]: float(r["theta"]) for r in main_rows if r["target_false_alarm_rate"] == "0.1"}
    syn = json.loads((args.repo / "data" / "synthetic.json").read_text())
    mf = json.loads((args.repo / "data" / "mf.json").read_text())
    mfr = json.loads((args.repo / "data" / "mf_repeats.json").read_text())

    # Step 2: check the case users against the selection rule before drawing them.
    assert theta == {"cumulative": 0.065, "rolling10": 0.212, "rolling20": 0.146}, theta
    a = {r["id"]: r["alarms"]["startup"] for r in syn}
    assert [a["s5-u0000-abrupt"][d]["0.10"] for d in DET] == [81, 53, 59]
    assert [a["s5-u0022-stationary"][d]["0.10"] for d in DET] == [None, 64, None]
    assert [a["s5-u0039-gradual"][d]["0.10"] for d in DET] == [None, None, 98]

    # Step 3: draw every figure.
    fig_scenarios(syn)
    fig_pipeline()
    fig_tradeoff(main_rows)
    fig_sweep(read_csv(res / "window_sweep.csv"))
    fig_diagnostics(read_csv(res / "alternate_label_results.csv"), read_csv(res / "equal_sample_diagnostic.csv"))
    fig_cases(syn, mf, mfr, theta)


if __name__ == "__main__":
    main()
