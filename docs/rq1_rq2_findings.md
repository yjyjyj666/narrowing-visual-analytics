# Synthetic experiment findings for RQ1 and RQ2

Each of 10 seeds generated 500 simulated users with stationary, abrupt, and gradual histories. Stationary histories from seeds 0–4 calibrated the thresholds. Seeds 5–9 supplied 2,500 held-out histories per scenario. The results below are for the synthetic experiment with narrowing to two topics.

## RQ1. How do the three windows compare?

The table uses the 10% calibration target as an example. The false-alarm column reports the actual rate on held-out stationary histories. Mean delay is measured among each detector's timely hits. Every detector uses the same reference, the diversity of items 0–19 (spec §4).

| Detector | Actual false-alarm rate | Abrupt detection rate | Abrupt mean delay | Gradual detection rate | Gradual mean delay |
|---|---:|---:|---:|---:|---:|
| Cumulative | 10.48% | 47.32% | 21.09 steps | 33.32% | 25.24 steps |
| Rolling-10 | 8.24% | 90.68% | 10.72 steps | 85.40% | 20.15 steps |
| Rolling-20 | 8.08% | 93.40% | 14.16 steps | 90.04% | 22.14 steps |

In the pooled results at all three calibration targets, Rolling-20 detected the most histories, while Rolling-10 had the shortest mean delay among its own timely hits. Actual false-alarm rates vary by detector and target, so read them alongside the detection rates and delays.

The shared reference was adopted on December 7, 2026, after these results were first seen. Under the earlier rule, each detector used its own value at index 19, so Rolling-10's baseline covered only items 10–19. Only Rolling-10 changes: at the 10% target it then detected 86.36% abrupt and 79.28% gradual histories, at an actual false-alarm rate of 10.48% ([earlier-rule table](../results/synthetic/synthetic_alarm_results_own_reference.csv)). Rolling-20 detects the most under both rules.

A [window sweep](../results/synthetic/window_sweep.csv) over W = 5, 10, …, 60 at the 10% target ([figure](../results/synthetic/window_sweep.png)) puts these windows in context. Mean delay rises with W up to W = 40. Gradual detection peaks at W = 30 (90.2%) and is within 0.4 points of it from W = 20 to W = 30, then falls (87.9% at W = 35, 82.1% at W = 40); abrupt detection stays within 1.7 points of its peak (94.9% at W = 35) from W = 20 to W = 40. Larger windows detect less, because their alarms come too late for the 40-step scoring span. The sweep is exploratory and was added after the main results were seen.

## RQ2. Does abrupt narrowing differ from gradual narrowing?

Across all nine detector–target comparisons in the pooled results, gradual narrowing had fewer timely hits and longer mean delays. At the 10% target, Rolling-10 detection fell from 90.68% to 85.40% and mean delay rose from 10.72 to 20.15 steps.

![Detection and delay for abrupt versus gradual narrowing](../results/synthetic/rq2_abrupt_vs_gradual.png)

[Aggregate results](../results/synthetic/synthetic_alarm_results.csv) · [Per-seed results](../results/synthetic/synthetic_alarm_results_by_seed.csv) · [Experiment design, example figures, and reproduction commands](synthetic_experiment.md)
