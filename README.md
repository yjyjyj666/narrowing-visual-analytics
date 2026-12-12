# When Does Narrowing Become Visible?

Team 14 — Elaine Zhou and Jing Yu  
Visualization for Machine Learning, Fall 2026

We study how cumulative and recent consumption-diversity measures give different judgments about user histories. Our planned tool links an overview, a user-by-time matrix and individual consumption sequences. Controlled synthetic sequences will support validation; a T-RECS matrix-factorization simulation will provide an application case.

## Current status

Simulator readiness and initial model-behavior checks are complete for the tested configurations. The diversity measures and shared alarm rule are implemented. The controlled synthetic experiment for RQ1 and RQ2 is complete, with separate seeds for threshold calibration and evaluation.

See the [RQ1 and RQ2 findings](docs/rq1_rq2_findings.md), [experiment design and reproduction steps](docs/synthetic_experiment.md), and [abrupt versus gradual narrowing comparison](results/synthetic/rq2_abrupt_vs_gradual.png).

The matrix-factorization application case, the H1 check with the pilot's label, the equal-sample diagnostic and the JSON export for the visualization are implemented; their results are provisional until the settings marked Proposed in the spec are confirmed. The MF data now come from the candidate configuration in [docs/mf_pipeline_experiment.md](docs/mf_pipeline_experiment.md), because the original MF ranked items worse than Random late in the run. See [MF case, H1 label check and equal-sample diagnostic](docs/mf_h1_diagnostic_findings.md) for results and reproduction steps.

The linked visualization is planned next.

Shared definitions (indexing, scoring, seeds and data files) are in [docs/spec.md](docs/spec.md). Rules for contributors and coding agents are in [AGENTS.md](AGENTS.md). Assumptions behind the experiments, and what they limit, are tracked in [docs/assumptions_and_limitations.md](docs/assumptions_and_limitations.md).

## Diversity measures

[`src/metrics.py`](src/metrics.py) computes cumulative, Rolling-10 and Rolling-20 diversity: the mean pairwise cosine distance of the actual attribute vectors of consumed items. Steps are 0-based and each value uses only items consumed up to that step. It also implements the shared alarm rule: a series stays below `(1 - theta) * reference` for three consecutive steps. The formulas are unchanged from our earlier pilot analysis. Threshold calibration and scoring are not part of this module.

## Original research and code

We build on **T-RECS: A Simulation Tool to Study the Societal Impact of Recommender Systems**, Eli Lucherini, Matthew Sun, Amy Winecoff and Arvind Narayanan, 2021.

- Paper: https://arxiv.org/abs/2107.08959
- Original framework: https://github.com/elucherini/t-recs
- Original experiment scripts: https://github.com/sunnymatt/t-recs-experiments
- Framework revision used: `0de83a3b5039d768c86bc5f3a0cf58b2d4072920`

The upstream framework is installed as a dependency rather than copied into this repository. We do not claim authorship of T-RECS. See [THIRD_PARTY.md](THIRD_PARTY.md) and the included upstream MIT license.

## Local changes

[`src/mf_checked.py`](src/mf_checked.py) subclasses the original MF model; the upstream source is unchanged.

1. It writes learned factors back using the explicit user and item identifiers returned by LensKit. Index alignment passed in the audited upstream runs; preserving the returned order makes the assumption explicit.
2. It assigns zero latent vectors and therefore zero prediction scores to items with no training interactions, rather than retaining arbitrary random scores for them. This is a disclosed cold-start policy, not a claim that those items have zero actual value.
3. It checks that the resulting prediction scores are finite.

The simulation scripts explicitly retain cumulative interactions across calls. Behavior checks also compare ALS iteration counts; 20 iterations are the current application-case starting point, while the readiness-only script uses 5 for its execution check. None of these changes uses actual preference information to train MF.

## Environment and installation

The existing environment was tested on macOS with Python **3.10.4**, NumPy 1.23.5, pandas 1.5.3, LensKit 0.14.4 and numba 0.57.1. Do not upgrade these dependencies without testing. `requirements.txt` is a snapshot of the working environment; clean installation on another machine has not yet been verified.

Using Python 3.10 and Git:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps "git+https://github.com/elucherini/t-recs.git@0de83a3b5039d768c86bc5f3a0cf58b2d4072920"
```

The separate `--no-deps` install intentionally avoids T-RECS's historical pandas pin. It does not modify the model algorithm. Windows activation commands differ.

## Run checks

From the repository root, with the environment active:

```bash
python scripts/check_adapter.py
python scripts/check_metrics.py
python scripts/check_export.py data/sample
python scripts/check_mf_experiment.py
python scripts/check_readiness.py
python scripts/audit_behavior.py --iterations 20 --corrected-only
```

The first command is a small smoke test. The second compares the diversity measures with brute-force pairwise distances and checks the alarm rule and the recent-versus-early ratio; it takes about a second. The third checks the committed visualization data sample against the spec. The readiness script runs two original MF configurations and one Random reference. The final command uses the local adapter and runs two updated models and a frozen-model reference. To also run original-versus-adapted comparisons, omit `--corrected-only`.

Runs write JSON summaries and compressed synthetic histories under `results/`. Large arrays are ignored by Git. Runtime depends on machine and settings; the complete comparison takes several minutes, not just the smoke-test duration. A NUMBA or Matplotlib cache warning can be addressed by setting their cache directories to writable local locations.

## Reproduce the paper figures

From the repository root, with the environment active. Every seed is fixed: calibration 0–4, evaluation 5–9, MF 123.

```bash
python scripts/calibrate_synthetic_alarms.py   # synthetic histories, thresholds and Table I: results/synthetic/synthetic_alarm_results*.csv
python scripts/window_sweep.py                 # Fig. 5 data: results/synthetic/window_sweep.csv
python scripts/run_mf_experiment.py --seeds 123 --policies candidate candidate_repeats --output-dir results/mf_candidate
python scripts/evaluate_alternate_labels.py    # Fig. 6a data
python scripts/equal_sample_diagnostic.py      # Fig. 6b data
python scripts/export_vis_data.py              # data/synthetic.json, data/mf.json, data/mf_repeats.json
python scripts/check_export.py
python prototype/build_triage_data.py          # data/triage_data.js for the tool
python paper/make_figures.py                   # paper/figures/*.pdf
```

The whole sequence took about six minutes on a laptop. The MF simulation trains ALS on several threads, so MF histories differ slightly between runs: the MF numbers and the MF panel of Fig. 7 can shift a little, while the qualitative pattern stays the same. The first five commands rewrite the committed CSV files under `results/synthetic/`; with the pinned environment they come out unchanged. `paper/make_figures.py` writes Figs. 1, 2 and 4–7 and stops with an error if the 10% thresholds or the alarms of the three demonstration users differ from the paper.

Fig. 3 is a screenshot of the tool, composed by `paper/compose_tool_figure.py` from two captures of a 1440-pixel-wide page at device scale 2: `prototype/triage.html?scenario=a&detector=r10&group=hit` with the first matrix row outlined (overview, group cards and matrix), and the same query with `&row=s5-u0006-abrupt` (history view).

## Open the visualization tool

After `prototype/build_triage_data.py`, open `prototype/triage.html` in a browser. The page loads D3 7.9.0 from jsDelivr, so it needs internet access. The view is kept in the page URL, so a link such as `prototype/triage.html?scenario=a&detector=r10&group=hit` reopens it.

## Checks and limitations

- Tested runs used 500 users, 2,000 items, 20 random startup steps and 100 deployment steps, with fixed preferences and no repeated consumption.
- Logs were checked for retained interactions, valid choices and factor index alignment.
- The original MF could recommend untrained items almost exclusively in its first deployment step. The explicit zero-score policy removed this effect in the tested cases.
- The original model showed personalization, but late in the run it ranked items worse than Random. The candidate configuration in [docs/mf_pipeline_experiment.md](docs/mf_pipeline_experiment.md) adds latent factors and two random slots per slate and ranks above Random throughout. This is an analysis case, not evidence that MF always outperforms Random or causes filter bubbles.
- No broad multi-seed inference, drift grid, full-paper reproduction or visualization evaluation is claimed.

See [docs/model_audit.md](docs/model_audit.md) for the audit details and [results/README.md](results/README.md) for the provenance of the included result files.
