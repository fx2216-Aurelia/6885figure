# Reproducing the NeuroSync course results

## Verify the saved evidence

Run this command from the root of [course v6](https://github.com/fx2216-Aurelia/6885figure/tree/main) with Python 3.9 or later.

```sh
python3 verify.py
```

The [verifier](verify.py) checks evidence integrity, counts action transitions for Figure S1 and runs nine analyses. It reads the records in [data](data/) using the Python standard library. No GitHub sign-in, network, checkpoints, external log archive or simulator is needed once the course files are local. This procedure recomputes statistics from saved observations. It does not train policies, generate new trajectories or rebuild figures.

To isolate one result, use its command below from the same directory.

| Command | Result |
| --- | --- |
| `python3 -B scripts/reproduce_evidence.py --check-only` | Online return contrasts, read use, reminders, early exits and cost sensitivity |
| `python3 -B scripts/check_scoring_ablation.py` | Batch 4, restricted versus unrestricted Q scoring and score calls |
| `python3 -B scripts/check_gate_agreement.py` | Batch 4 risk versus Q, one-read gains, Table S2 trigger counts and the timing bound |
| `python3 -B scripts/check_suffix_bound.py` | State-dependent return bounds for batch 1 |
| `python3 -B scripts/check_return_decomposition.py` | Figure 2, the 69.738-step overlap and 40.702-step tail |
| `python3 -B scripts/check_reading_quality.py` | Paired noise and correlated-read contrasts with observed read counts |
| `python3 -B scripts/plot_tradeoffs.py --check-only` | Figure 3, all sensor conditions and shared-cap planner contrasts |
| `python3 -B scripts/plot_mechanism.py --check-only` | Figure 4, equal-use replay contrasts and pre-read actions |
| `python3 -B scripts/check_value_gate.py` | Figure S2, one-read value-gate contrasts, measurement use and label stability |

See [README.md](README.md#build-the-paper-and-figures) for figure sources, optional plotting dependencies and TeX commands. The detailed notes cover [online comparisons](EVIDENCE_REPRODUCTION.md), [single-query replay](MECHANISM_EVIDENCE.md), [reading quality](READING_QUALITY_EVIDENCE.md) and [return decomposition](RETURN_DECOMPOSITION.md).

## Reading the estimates

### Interpreting the two bounds

In batch 1, R is the fixed-threshold risk gate and N is the same controller without second readings. The first disagreement in a coupled pair is observable on the logged R trajectory. Timing alone bounds the absolute mean return difference between R and tailored-only uncertainty (U_T) by 0.4002 steps. Using the state and rewards at the only disagreement that can affect return gives **mean R − U_T in [0.0100, 0.03630] steps per episode** and **mean U_T − N >110.40 steps per episode**. Both implications hold for the same 1,000 batch-1 scenarios, with the same deterministic controller, thresholds, eligibility, budget and random draws, a zero charge for reads and zero terminal reward. They are deterministic consequences of the logs and simulator rules. No confidence level or claim about fresh samples attaches to either bound.

### Paired statistics

The analysis uses cumulative simulated step reward. A measurement is one executed second read, and a reminder is any executed action other than waiting. A strict early exit is a disengagement event before the final scheduled decision at `t = 50`. Reminder rates use actual decisions as their denominator.

For each policy contrast, match rows on model, evaluation scenario, and, when applicable, budget or reading condition. Check that paired groups use the same environment seed and that there is one row per group and key. Subtract returns within each pair, then average over scenarios within each model. Average the five model differences equally and form the descriptive 95% interval as `mean ± 2.7764451052 × sample_sd / sqrt(5)`. For the primary cross-budget comparison average the budget-1 and budget-3 effects within each model before computing the interval. A contrast with changed measurement use should be interpreted alongside the observed counts.

## One-read value-gate experiment

[Figure S2](figures/figS2_value_gate.pdf) uses the post-audit results from `20261215T084559_measurement_value_gate_recovery1`. The [provenance record](data/value_gate/provenance.json) lists the source files and hashes. The [runner snapshot](offline_sources/value_gate/run_recovery.py) records the executed design.

**Baseline and target.** The risk gate R in the earlier online comparisons uses a fixed threshold per model. Here, dynamic R adjusts its threshold with time and the remaining budget. Each episode allows one extra read starting at decision 1. The simulated error correlation is 0.40 and the Fixed95 update assumes 0.95. Each training label estimates the difference in return from querying now versus skipping now. Both branches follow dynamic R thereafter. Querying spends the only read, while skipping preserves the option to use it later. In the [Figure 4 replay](MECHANISM_EVIDENCE.md), neither branch can query later.

**Snapshot timing.** The [frozen configuration](data/value_gate/CONFIG_EXECUTION_FROZEN.json) lists decisions 5, 25 and 45. The runner used `t = 1 + (episode % 5)`, 25 and 45 on zero-based reference episodes, whenever reached. The records contain 40 snapshots at each of decisions 1–5, 195 at 25 and 194 at 45. Thus 160 of the 200 early snapshots differ from the planned time. The analysis uses all 589 observed snapshots.

**Training and development.** Each model contributed 40 no-query reference trajectories. Four whole trajectories per model were held out for diagnostics. The [529 training labels](data/value_gate/training_labels.csv) each average 16 paired futures. The 60 diagnostic snapshots each use two independent batches of 16, for [10,384 paired futures](data/value_gate/label_future_pairs.csv.gz) overall.

Each model has two [ridge fits](data/value_gate/fitted_regressors_postaudit.json). The full fit includes the action the Fixed95 controller would take without a read and its interactions with the current posterior. The ablation sets those terms to zero. For each fit, the [development evaluation](data/value_gate/development_candidate_episodes_postaudit.csv) used 30 scenarios per model. Across 2,850 development episodes, all ten [frozen thresholds](data/value_gate/thresholds_frozen_postaudit.csv) maximized development return among candidates within 0.10 reads per episode of dynamic R.

**Paired evaluation.** Match the [750 policy episodes](data/value_gate/formal_episodes_postaudit.csv) by model, scenario and environment seed. The three policies share 50 scenarios per model. The [37,028 logged decisions](data/value_gate/formal_steps_postaudit.csv.gz) support episode-level reconciliation. Compute differences before rounding and form the descriptive intervals over five model means.

| Value gate minus comparator | Simulated steps per episode | Descriptive 95% interval | Read differences by model (0–4) |
| --- | ---: | ---: | --- |
| Dynamic R | −26.128 | [−89.878, +37.622] | 0, −0.08, 0, +0.04, 0 |
| Gate without action features | +8.179 | [−9.255, +25.612] | 0, −0.08, 0, 0, +0.22 |

The value gate, dynamic R and the ablation used 0.984, 0.992 and 0.956 reads per episode, respectively. Only one model improved on dynamic R. Both intervals include zero. Across the 250 paired scenarios, the value gate and dynamic R queried at the same time in 93. The value gate queried earlier in 91 and later in 60. Only the value gate queried in two, and only dynamic R queried in four.

For model 4, the two learned gates differed by 0.22 reads per episode in evaluation, limiting any attribution of their return difference to the action features.

**Label stability.** The [two diagnostic batches](data/value_gate/label_noise_diagnostic.csv) agreed in sign at 32 of 60 snapshots (53.3%). Both estimates were negative at 28 snapshots and positive at four. Of the 28 disagreements, 25 had opposite nonzero signs and three had zero in batch A and a negative estimate in batch B. [Within-model Spearman correlations](data/value_gate/label_noise_rank_stability.csv) ranged from −0.476 to +0.643. This diagnostic measures sampling variability. It cannot establish why the learned gate performed as it did.

To redraw Figure S2 from the bundled records with Matplotlib and NumPy, run `python3 -B scripts/plot_value_gate.py`.

## Optional comparison with original logs

The [v6.0.0 research logs ZIP](https://github.com/fx2216-Aurelia/6885figure/releases/download/v6.0.0/NeuroSync_E6885_Research_Logs.zip) contains the earlier experiments’ logs and configuration records under `part2_stepcount/`, with local paths redacted. Course v6 supplies the [value-gate records](data/value_gate/) separately. The archive omits checkpoints, notebooks and upstream simulator code.

Use a disposable copy of the course directory because some exporters replace local evidence. The first two commands read the ZIP directly. For the third, supply the extracted directory containing `part2_stepcount/`.

```sh
python3 -B scripts/check_gate_agreement.py --research-zip /path/to/NeuroSync_E6885_Research_Logs.zip
python3 -B scripts/check_suffix_bound.py --research-zip /path/to/NeuroSync_E6885_Research_Logs.zip
python3 -B scripts/rebuild_cumulative_returns.py --research-root /path/to/unpacked/logs
```

The gate exporter checks configurations and log hashes against [gate_sources.json](data/gate_sources.json), reconstructs eligibility from every R step and verifies the uncompressed CSV digest. The suffix check independently extracts the six batch-1 records at decisions 48–50 in the two affected episodes and compares them with [the saved records](data/gate_suffix_evidence.csv). The cumulative exporter reconstructs the fixed-cohort curves from paired trajectories. These calculations reuse logged outcomes.

## Earlier source runs

The following run directories are under `part2_stepcount/s3a_same_step_measurement/outputs/`.

| Report component | Source run | Inputs and audit records |
| --- | --- | --- |
| R against no second reading (N) | `20261213T1800_r_vs_n_formal` | `formal_episodes.csv`, `paired_episode_comparisons.csv`, `checkpoint_summary.csv`, `frozen_config.json`, `checkpoint_manifest.json`, `final_audit.json` |
| Value-of-information (V) against uncertainty (U), development-matched use | `20261213T0855_nfuv_matched_use_retry2` | `formal_episodes.csv`, `checkpoint_summary.csv`, `thresholds_frozen.json`, `development_threshold_candidates.csv`, `final_audit.json` |
| Unrestricted V against R, development-matched use | `20261213T1015_vr_full_episode` | `formal_episodes.csv`, `paired_episode_comparisons.csv`, `checkpoint_summary.csv`, `R_thresholds_frozen.json`, `REPORT.md` |
| Restricted value score against R, and unrestricted V | `20261213T1315_vcustom_r_v_formal` | `formal_episodes.csv`, `paired_episode_comparisons.csv`, `checkpoint_summary.csv`, `thresholds_frozen.json`, `recovery_audit_linear_v2.json`, `postrun_audit_fix.json` |
| Reading quality and redundancy | `20261214T1030_rn_quality_formal_retry1` | `formal_episodes.csv`, `summary_reconciled.json`, `checkpoint_condition_summary_reconciled.csv`, `fixed_C_residual_correlation_checks.json` |
| Shared-cap planning comparison and Karine-style baseline | `20261213T231613_cross_budget_aomdp_karine_retry1` | `formal_episodes.csv`, `formal_contrasts_by_model.csv`, `formal_contrasts_summary.csv`, `CONFIG_EXECUTION_FROZEN.json`, `INPUTS_MANIFEST.json`, `seed_manifest_execution.csv.gz`, `summary_reconciliation.json`, `RUN_COMMANDS.md` |
| Exact-use, single-query mechanism decomposition | `20261214T1205_r_selection_mechanism_formal` | `selection_lists_frozen.json`, `branch_results.csv`, `snapshot_incremental_returns.csv`, `per_model_results.csv`, `formal_independent_audit.json`, `seed_manifest_frozen.csv.gz`, `frozen_config.json`, `run_replay.py` |

The source runs also preserve `formal_steps.csv.gz` where applicable. Compare per-episode reward, measurement count, message count, and length with sums over the sequential log on the shared episode key. Compare archived hashes with the relevant runtime or input manifest. Use the reconciled outputs for the quality run and the restricted-score audit, which were regenerated from saved policy outputs after aggregation issues. The original simulation rows and failure records were retained.

## Simulation source and environment

Simulation requires a separate environment. The [course source subset](offline_sources/README.md) contains project code, configuration files and 25 checkpoints. Local paths in some files and checkpoint metadata have been normalized. The [checkpoint index](offline_sources/CHECKPOINT_INDEX.csv) gives the original and distributed ZIP hashes and the hash of the unchanged policy weights.

To fetch [StepCountJITAI at the recorded commit](https://github.com/reml-lab/StepCountJITAI/tree/1a31610d701e2db1fa4e0ca5221f355c5b2b409e), run the [fetch script](offline_sources/part2_stepcount/scripts/fetch_upstream.sh) from the course root in a working copy. This optional step requires network access, Git and `shasum`. The script checks out commit `1a31610d701e2db1fa4e0ca5221f355c5b2b409e` under `offline_sources/part2_stepcount/upstream/` and validates the recorded checksums.

```sh
sh offline_sources/part2_stepcount/scripts/fetch_upstream.sh
```

The recorded cross-budget run used Python 3.9.6, NumPy 1.26.4, PyTorch 2.5.1, Stable-Baselines3 2.4.1, Gymnasium 1.0.0 and SciPy 1.13.1. See the [dependency lock](offline_sources/part2_stepcount/requirements_s2.lock.txt). Full workflows may rely on the original research tree, Git metadata, saved snapshots, previous runs, development configurations and seed manifests. The source subset documents these workflows. The offline checks above cover the saved evidence only.

### Runners and model roles

The [original evaluation scripts](offline_sources/part2_stepcount/s3a_same_step_measurement/scripts/) include the R versus N, matched-use, Q-scoring and sensor-quality studies. The [continuous-probability DQNs](offline_sources/part2_stepcount/s3a_p_continuous/outputs/20261212T1905_continuous_p_pilot_retry2/checkpoints/) supply the gate proposal. The [static R thresholds](offline_sources/part2_stepcount/s3a_same_step_measurement/outputs/20261213T1015_vr_full_episode/R_thresholds_frozen.json) are shared across the earlier test budgets.

The [cross-budget run](offline_sources/part2_stepcount/s3a_same_step_measurement/outputs/20261213T231613_cross_budget_aomdp_karine_retry1/) includes its runner, audits and Karine-style baseline. The active policies use the [Fixed95 checkpoints](offline_sources/part2_stepcount/s3a_same_step_measurement/outputs/20261214T0405_bayes_fixed95_cross_training_retry3/checkpoints/) to choose reminders. The [single-query replay](offline_sources/part2_stepcount/s3a_same_step_measurement/outputs/20261214T1205_r_selection_mechanism_formal/run_replay.py) and [value-gate experiment](offline_sources/value_gate/run_recovery.py) reuse these networks in separate proposal and execution roles.

The original runners protect completed run directories and check seed histories. A new simulation needs its own output directory and audited seeds. Use a working copy for utilities that write diagnostic files.
