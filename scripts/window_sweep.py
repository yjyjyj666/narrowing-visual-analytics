"""Window sweep: Rolling-W detectors for W = 5..60 at the 10% target false-alarm rate.

Same histories and rules as the main synthetic results (docs/spec.md §3-§5): k = 2, t* in 40-80,
500 users per seed; seeds 0-4 calibrate on stationary histories, seeds 5-9 evaluate. Every W uses the
shared reference of spec §4, the cumulative value at index 19 (the diversity of items 0-19), so the window
is the only thing that changes. Alarm = strictly below (1 - theta) * reference for three consecutive
indices from index 20; theta = smallest value on a 0.001 grid whose calibration false-alarm rate is at
most 10%. Hit = first alarm in [t*, t* + 39]. Misses are split into early (before t*), late (after
t* + 39) and never. A Rolling-W series is undefined until index W - 1, so for W > 20 no alarm can fire
before index W + 1.

Check: W = 10 and W = 20 are the main table's Rolling-10 and Rolling-20, so their theta, false-alarm
rate, hits and early alarms must match results/synthetic/synthetic_alarm_results.csv exactly.

Usage, from the repository root: python scripts/window_sweep.py [--plot-only]
Writes results/synthetic/window_sweep.csv and window_sweep.png.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from generate_synthetic_batch import generate_batch  # noqa: E402
from metrics import diversity_series, first_alarms  # noqa: E402

RESULTS = REPO_ROOT / "results" / "synthetic"
WINDOWS = tuple(range(5, 61, 5))
ALPHA, REFERENCE_INDEX, START, SPAN = 0.10, 19, 20, 40
CAL_SEEDS, EVAL_SEEDS = range(0, 5), range(5, 10)
GRID = np.round(np.arange(0, 1000) / 1000, 3)
PLOT_ONLY = "--plot-only" in sys.argv


def stack(data, seeds, scenario, key):
    """One series for all users of the given seeds, stacked along the user axis."""
    return np.concatenate([data[s][0][scenario][key] for s in seeds])


def sweep():
    """Calibrate every W on seeds 0-4 and score it on seeds 5-9; one row per W and scenario."""
    # Step 1: generate every seed once; calibration seeds need stationary histories only.
    data = {}
    for seed in list(CAL_SEEDS) + list(EVAL_SEEDS):
        items, histories, changes, _ = generate_batch(seed, 500, 2, 40, 80)
        names = ("stationary",) if seed in CAL_SEEDS else ("stationary", "abrupt", "gradual")
        data[seed] = ({n: diversity_series(items, histories[:, i, :], windows=WINDOWS)
                       for i, n in enumerate(("stationary", "abrupt", "gradual")) if n in names}, changes)
        print(f"seed {seed} done", flush=True)

    # Step 2: per W, calibrate theta against the shared reference, then score with the spec's hit rule.
    t_star = np.concatenate([data[s][1] for s in EVAL_SEEDS])
    reference = lambda seeds, sc: stack(data, seeds, sc, "cumulative")[:, REFERENCE_INDEX]  # noqa: E731
    rows = []
    for w in WINDOWS:
        key = f"rolling{w}"
        cal = stack(data, CAL_SEEDS, "stationary", key)
        theta = next(float(th) for th in GRID
                     if np.mean(first_alarms(cal, reference(CAL_SEEDS, "stationary"), th, START) >= 0) <= ALPHA)
        stat = stack(data, EVAL_SEEDS, "stationary", key)
        fa = float(np.mean(first_alarms(stat, reference(EVAL_SEEDS, "stationary"), theta, START) >= 0))
        for sc in ("abrupt", "gradual"):
            a = first_alarms(stack(data, EVAL_SEEDS, sc, key), reference(EVAL_SEEDS, sc), theta, START)
            hit = (a >= t_star) & (a <= t_star + SPAN - 1)
            rows.append(dict(window=w, theta=theta, evaluation_fa=round(fa, 4), scenario=sc, users=len(a),
                             hits=int(hit.sum()), detection=round(float(hit.mean()), 4),
                             early=int(((a >= 0) & (a < t_star)).sum()), late=int((a > t_star + SPAN - 1).sum()),
                             never=int((a < 0).sum()), mean_delay=round(float((a - t_star)[hit].mean()), 2)))
        print(f"W={w} done", flush=True)
    return rows


def check(rows):
    """W = 10 and W = 20 must reproduce the main table's Rolling-10 and Rolling-20 rows at the 10% target."""
    with (RESULTS / "synthetic_alarm_results.csv").open(newline="") as file:
        main = {(r["detector"], r["scenario"]): r for r in csv.DictReader(file)
                if float(r["target_false_alarm_rate"]) == ALPHA}
    for r in rows:
        if r["window"] not in (10, 20):
            continue
        m = main[(f"rolling{r['window']}", r["scenario"])]
        assert float(m["theta"]) == r["theta"], (r, m)
        assert abs(float(m["evaluation_false_alarm_rate"]) - r["evaluation_fa"]) < 1e-4, (r, m)
        assert int(m["hits"]) == r["hits"] and int(m["early_alarms"]) == r["early"], (r, m)
    print("check passed: W = 10 and W = 20 match the main table's Rolling-10 and Rolling-20")


def plot(rows):
    """Two small multiples sharing the W axis (no dual axis); realized false alarms in the caption."""
    color = {"abrupt": "#d43d3d", "gradual": "#2a78d6"}
    style = {"abrupt": ("o", "-"), "gradual": ("s", "--")}
    ink, muted, grid = "#0b0b0b", "#6f6e69", "#e1e0d9"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (field, label, scale, title) in zip(axes, [("detection", "Detection rate (%)", 100, "Detection rate"),
                                                       ("mean_delay", "Mean delay among timely hits (steps)", 1, "Delay")]):
        ax.axvspan(18.5, 31.5, color="#f0efe9", zorder=0)
        ax.axvline(40, color=muted, lw=1, ls=":", zorder=1)
        for sc in ("abrupt", "gradual"):
            pts = [(r["window"], r[field] * scale) for r in rows if r["scenario"] == sc]
            m, ls = style[sc]
            ax.plot(*zip(*pts), ls, color=color[sc], marker=m, ms=6, lw=2, mec="white", mew=1.2,
                    label=f"{sc.capitalize()} narrowing")
        ax.set_title(title, fontsize=12, color=ink, loc="left")
        ax.set_xlabel("Rolling window size W (items)", color=ink)
        ax.set_ylabel(label, color=ink)
        ax.set_xticks(WINDOWS)
        ax.grid(axis="y", color=grid, lw=1)
        ax.tick_params(colors=muted)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
    axes[0].text(25, 97.6, "W = 20–30", ha="center", va="top", fontsize=9, color=muted)
    axes[0].text(61, 97.5, "dotted line at W = 40:\nthe scoring span\nis 40 steps long", ha="right", va="top",
                 fontsize=9, color=muted)
    axes[1].text(40.8, 11.0, "Past W = 40 the average is capped:\nlate alarms (after t*+39) are misses,\n"
                 "so they drop out of it", ha="left", va="bottom", fontsize=9, color=muted)
    axes[0].set_ylim(57, 98)
    axes[0].legend(frameon=False, fontsize=10, loc="lower left")
    fas = [r["evaluation_fa"] * 100 for r in rows if r["scenario"] == "abrupt"]
    fig.suptitle("Rolling-W detectors on synthetic histories, each calibrated to a 10% false-alarm target, "
                 "reference = diversity of items 0–19\n"
                 "Calibration seeds 0–4, evaluation seeds 5–9, 2,500 histories per scenario; "
                 "hit = first alarm in [t*, t*+39]\n"
                 f"Realized false-alarm rate on evaluation seeds: {min(fas):.1f}–{max(fas):.1f}% for every W",
                 fontsize=10.5, x=0.01, ha="left", color=ink)
    # Fixed margins: room on top for the three-line caption and on the right for the delay note.
    fig.subplots_adjust(left=0.06, right=0.9, top=0.76, bottom=0.12, wspace=0.22)
    fig.savefig(RESULTS / "window_sweep.png", dpi=200)
    print("saved", RESULTS / "window_sweep.png")


def main():
    # Step 1: run the sweep, or reread the saved table to redraw the figure only.
    if PLOT_ONLY:
        numeric = {"theta", "evaluation_fa", "detection", "mean_delay"}
        rows = [{k: (v if k == "scenario" else float(v) if k in numeric else int(v)) for k, v in r.items()}
                for r in csv.DictReader((RESULTS / "window_sweep.csv").open(newline=""))]
    else:
        rows = sweep()
    # Step 2: check against the main table, save the table, draw the figure.
    check(rows)
    if not PLOT_ONLY:
        with (RESULTS / "window_sweep.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("saved", RESULTS / "window_sweep.csv")
    plot(rows)


if __name__ == "__main__":
    main()
