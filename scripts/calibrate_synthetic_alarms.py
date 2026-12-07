"""Calibrate and evaluate k=2 synthetic histories on separate seed groups."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.distance import pdist

from generate_synthetic_batch import SCENARIOS, STEPS, check_batch, generate_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "synthetic"

DETECTORS = ("cumulative", "rolling10", "rolling20")
TARGETS = (0.05, 0.10, 0.20)
REFERENCE_INDEX = 19
DETECTION_START = 20
USERS_PER_SEED = 500
CALIBRATION_SEEDS = range(5)
EVALUATION_SEEDS = range(5, 10)
SUMMARY_COLUMNS = (
    "detector", "target_false_alarm_rate", "theta", "calibration_false_alarm_rate",
    "evaluation_false_alarm_rate", "scenario", "users", "hits", "early_alarms",
    "misses", "mean_delay_steps_among_hits",
)


def load_seed(seed, diversity_series, *, stationary_only=False):
    items, histories, changes, favorites = generate_batch(seed, USERS_PER_SEED, 2, 40, 80)
    assert histories.shape == (USERS_PER_SEED, len(SCENARIOS), STEPS)
    assert np.all((40 <= changes) & (changes <= 80))
    check_batch(items, histories, changes, favorites)
    selected = histories[:, :1] if stationary_only else histories
    flat_scores = diversity_series(items, selected.reshape(-1, STEPS))
    scores = {name: flat_scores[name].reshape(selected.shape) for name in DETECTORS}

    # Independently check the reference and change boundaries on one history
    # from each scored scenario in every seed.
    for scenario, history in enumerate(selected[0]):
        change = changes[0]
        for step in (REFERENCE_INDEX, change - 1, change, change + 39, STEPS - 1):
            for name, window in zip(DETECTORS, (STEPS, 10, 20)):
                window_items = items[history[max(0, step - window + 1):step + 1]]
                expected = pdist(window_items, "cosine").mean()
                np.testing.assert_allclose(scores[name][0, scenario, step], expected, atol=1e-12)
    return scores, changes


def reference_values(scores, name, reference):
    """Per-history reference for one detector, keeping all leading axes.

    "common" (spec §4, main results): the cumulative value at index 19, i.e. the
    diversity of items 0-19, shared by every detector.
    "own" (spec §4, superseded rule kept for comparison): the detector's own value
    at index 19, which for Rolling-10 covers items 10-19 only.
    """
    source = scores["cumulative"] if reference == "common" else scores[name]
    return source[..., REFERENCE_INDEX]


def checked_alarms(values, reference, theta, first_alarms):
    alarms = first_alarms(values, reference, theta, DETECTION_START)
    below = values[:, DETECTION_START:] < ((1 - theta) * reference[:, None])
    runs = sliding_window_view(below, 3, axis=1).all(axis=-1)
    expected = np.where(runs.any(axis=1), runs.argmax(axis=1) + DETECTION_START + 2, -1)
    np.testing.assert_array_equal(alarms, expected)
    return alarms


def calibrate(stable, reference, target, first_alarms):
    low, high = 0, 1000
    while low < high:
        middle = (low + high) // 2
        alarms = first_alarms(stable, reference, middle / 1000, DETECTION_START)
        if np.mean(alarms >= 0) <= target:
            high = middle
        else:
            low = middle + 1

    theta = low / 1000
    rate = np.mean(checked_alarms(stable, reference, theta, first_alarms) >= 0)
    assert rate <= target
    if low:
        previous_rate = np.mean(checked_alarms(stable, reference, (low - 1) / 1000, first_alarms) >= 0)
        assert previous_rate > target
    return theta, rate


def make_rows(evaluation, thresholds, first_alarms, reference):
    summary_rows = []
    seed_rows = []
    for (name, target), (theta, calibration_rate) in thresholds.items():
        seed_scores = np.stack([scores[name] for _, scores, _ in evaluation])
        seed_reference = np.stack([reference_values(scores, name, reference) for _, scores, _ in evaluation])
        changes = np.stack([change for _, _, change in evaluation])
        alarms = checked_alarms(seed_scores.reshape(-1, STEPS), seed_reference.reshape(-1), theta, first_alarms)
        alarms = alarms.reshape(seed_scores.shape[:-1])
        false_alarms = (alarms[:, :, 0] >= 0).sum(axis=1)

        for index, scenario in enumerate(SCENARIOS[1:], start=1):
            first = alarms[:, :, index]
            hit = (first >= changes) & (first <= changes + 39)
            early = (first >= 0) & (first < changes)
            late = first > changes + 39
            never = first < 0
            assert np.all(hit.astype(int) + early + late + never == 1)
            delay = first - changes
            prefix = (name, target, theta, calibration_rate)
            hits = int(hit.sum())
            summary_rows.append((
                *prefix, false_alarms.sum() / changes.size, scenario, changes.size,
                hits, int(early.sum()), changes.size - hits,
                float(delay[hit].mean()) if hits else None,
            ))
            for row, (seed, _, _) in enumerate(evaluation):
                seed_hits = int(hit[row].sum())
                seed_rows.append((
                    seed, *prefix, false_alarms[row] / USERS_PER_SEED, scenario,
                    USERS_PER_SEED, seed_hits, int(early[row].sum()), USERS_PER_SEED - seed_hits,
                    float(delay[row][hit[row]].mean()) if seed_hits else None,
                ))
    return summary_rows, seed_rows


def write_table(filename, header, rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = RESULTS_DIR / filename
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(destination)
    print(f"Saved {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_file", nargs="?", type=Path,
                        default=REPO_ROOT / "src" / "metrics.py")
    parser.add_argument("--reference", choices=("common", "own"), default="common",
                        help="common: diversity of items 0-19 for every detector (main results); "
                             "own: each detector's value at index 19 (superseded rule, comparison table)")
    args = parser.parse_args()
    metrics_file = args.metrics_file.resolve(strict=True)
    if metrics_file.name != "metrics.py":
        parser.error("metrics_file must point to metrics.py")
    sys.path.insert(0, str(metrics_file.parent))
    from metrics import diversity_series, first_alarms

    # Step 1: score the stationary calibration histories and their references.
    calibration = {name: [] for name in DETECTORS}
    calibration_reference = {name: [] for name in DETECTORS}
    for seed in CALIBRATION_SEEDS:
        scores, _ = load_seed(seed, diversity_series, stationary_only=True)
        for name in DETECTORS:
            calibration[name].append(scores[name][:, 0])
            calibration_reference[name].append(reference_values(scores, name, args.reference)[:, 0])
        print(f"Calibration seed {seed}: verified 500 users × 3 histories; scored stationary", flush=True)

    # Step 2: choose theta per detector and target on the calibration seeds.
    thresholds = {
        (name, target): calibrate(np.concatenate(calibration[name]),
                                  np.concatenate(calibration_reference[name]), target, first_alarms)
        for name in DETECTORS for target in TARGETS
    }

    evaluation = []
    for seed in EVALUATION_SEEDS:
        scores, changes = load_seed(seed, diversity_series)
        evaluation.append((seed, scores, changes))
        print(f"Evaluation seed {seed}: verified and scored 500 users × 3 histories", flush=True)

    # Step 3: score the evaluation seeds with the same reference choice.
    summary, per_seed = make_rows(evaluation, thresholds, first_alarms, args.reference)

    # Step 4: Cumulative and Rolling-20 use items 0-19 under both rules, so the
    # superseded own-reference table must reproduce their main-table rows exactly.
    if args.reference == "own":
        with (RESULTS_DIR / "synthetic_alarm_results.csv").open() as published_file:
            published = {(row["detector"], float(row["target_false_alarm_rate"]), row["scenario"]): row
                         for row in csv.DictReader(published_file)}
        for row in summary:
            if row[0] == "rolling10":
                continue
            expected = published[(row[0], row[1], row[5])]
            assert float(expected["theta"]) == row[2], (row, expected)
            assert int(expected["hits"]) == row[7] and int(expected["early_alarms"]) == row[8], (row, expected)
        print("Check passed: Cumulative and Rolling-20 match the main common-reference table", flush=True)

    suffix = "" if args.reference == "common" else "_own_reference"
    write_table(f"synthetic_alarm_results{suffix}.csv", SUMMARY_COLUMNS, summary)
    write_table(f"synthetic_alarm_results{suffix}_by_seed.csv", ("seed", *SUMMARY_COLUMNS), per_seed)


if __name__ == "__main__":
    main()
