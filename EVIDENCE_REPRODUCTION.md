# Online comparisons, query agreement and return bounds

## Recover Table 1 from the course package

Run these read-only commands from the course root with Python 3.9 or later. They use the standard library. The [reproduction guide](REPRODUCE.md) lists all nine checks.

```sh
python3 -B scripts/reproduce_evidence.py --check-only
python3 -B scripts/check_scoring_ablation.py
python3 -B scripts/check_gate_agreement.py
python3 -B scripts/check_suffix_bound.py
```

The first command checks `data/paired_episode_evidence.csv` against `data/evidence_sources.json`. It recovers batches 1–3, the restricted-Q versus R contrast in batch 4 and the cross-budget comparisons. The second and third commands also use `data/scoring_ablation_episodes.csv` and `data/scoring_ablation_sources.json` to recover the two additional contrasts from batch 4. The third command reproduces the trigger counts in Supplementary Table S2. The fourth tightens the batch-1 return bound using the logged state and rewards at the first disagreement. Main Table 2 provides the selector key.

| Batch | Contrast | Run under `part2_stepcount/s3a_same_step_measurement/outputs/` |
| --- | --- | --- |
| 1 | R − N | `20261213T1800_r_vs_n_formal` |
| 2 | V − U | `20261213T0855_nfuv_matched_use_retry2` |
| 3 | R − V | `20261213T1015_vr_full_episode` |
| 4 | R − V, restricted Q − V, restricted Q − R | `20261213T1315_vcustom_r_v_formal` |
| 5 | Planner − R with Fixed95, plus a secondary comparison with the Karine-style policy | `20261213T231613_cross_budget_aomdp_karine_retry1` |

Batches 1–4 use separate sets of 200 paired scenarios per model. For each contrast, take the episode difference first, then average within model and give each of the five model means equal weight. The descriptive 95% interval uses the sample standard deviation of those five means and four degrees of freedom. R − V is +13.191 [4.948, 21.433] in batch 3 and +11.849 [−8.885, 32.582] in batch 4. The controllers are shared across these batches. Batch 4 uses 2.973, 2.896 and 2.913 reads per episode for R, V and restricted Q, respectively. Subtraction before rounding gives +0.077 reads for R − V.

Batch 5 reuses the same 100 evaluation scenarios per model at each cap. Average the cap-1 and cap-3 planner contrasts within model before forming the primary interval. The two active policies have the same cap and different realized use. Both assume error correlation 0.95 when updating a real second reading. The planner also generates hypothetical readings under that assumption. The simulator generates real readings at correlation 0.40. The passive comparator shares the cap-3 evaluation scenarios. Matching model indices for that comparison makes no assumption of common training seeds or initialization.

## Calibration and the selector key

Batches 1–4 use a fixed cap of five and static thresholds. The [one-read value-gate experiment](REPRODUCE.md#one-read-value-gate-experiment) uses a separate dynamic risk baseline. For each checkpoint, U and V use 100 development scenarios to minimize the read-count gap among choices with both means in [2.75, 3.25]. R uses 100 fresh development scenarios per checkpoint to match frozen V use. Restricted Q is calibrated separately to R use. These choices depend only on counts. The main table's test-set matching criterion is a difference of at most 0.25 mean reads for the designated contrast. All models remain in the estimates.

For U, the query condition is `|p − 0.5| ≤ δ`. For V and restricted Q, the estimated Q score must strictly exceed the corresponding threshold. In checkpoint order the frozen values are

| Selector | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| U, half-width δ | 0.11 | 0.10 | 0.10 | 0.11 | 0.11 |
| V | 0.1475 | 0.1300 | 0.1575 | 0.1175 | 0.1300 |
| Restricted Q | 0.1125 | 0.1125 | 0.1625 | 0.0925 | 0.1075 |
| R and U_T | 0.16 | 0.13 | 0.19 | 0.14 | 0.12 |

The planner uses a different development criterion. Its threshold of zero maximizes mean simulated return among 0, 5 and 10 on 20 separate cap-five scenarios per model. At each feasible decision it queries if the mean query-minus-skip gain across 32 paired rollouts exceeds that threshold. R supplies the continuation inside each rollout. The live planner makes a fresh comparison at the next feasible decision.

For batch 1 the first command also checks message counts, decisions, strict early exits, reads and three transitions defined relative to the true context. Supplementary Figure S1 counts any proposed-to-executed action change at the 3,006 queries. The 864 revisions include 248 switches to waiting. Scoring the other 616 revisions against the simulated context yields 562 corrections and 54 new mismatches.

## Post hoc test of the proposal direction

`data/gate_candidates.csv.gz` contains the pre-read posterior, gate proposal and observed query indicator at each eligible point on the logged R histories. The script verifies the digest of the uncompressed CSV in `data/gate_sources.json` and reconstructs every original query. Eligibility requires `t ≥ 1`, remaining budget and a tailored proposal. The five thresholds, in checkpoint order, are 0.16, 0.13, 0.19, 0.14 and 0.12.

For proposal 2 risk equals `p`, and for proposal 3 it equals `1 − p`. The alternative U_T uses `min(p, 1 − p)` with the same eligibility and strict threshold comparison. Unrestricted U in batch 2 has its own calibration and can consider other actions. All entries below count pointwise decisions on R's histories. No alternative rollout was required.

| Logged arm | Eligible | Opposite the posterior mode | R queries | U_T queries on logged points | Disagreements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch 1, cap 5 | 30,020 | 115 | 3,006 | 3,004 | 2 |
| Batch 5, cap 1 | 3,038 | 2 | 480 | 480 | 0 |
| Batch 5, cap 3 | 10,669 | 12 | 1,239 | 1,239 | 0 |
| Batch 5, cap 5 | 15,008 | 29 | 1,639 | 1,639 | 0 |

## A bound from disagreement times

Under shared random draws and the same deterministic controller, the policies have identical histories through the input to their first differing query decision. Every first disagreement must therefore occur on an observed R history. Both recorded differences occur under zero-based model index 3, in episode 73 at `t = 48` and episode 119 at `t = 50`. The compact export covers all 1,000 model–episode pairs.

The batch-1 simulator uses `n_version = 0` and no direct query fee. Each nonterminal reward lies in [0, 200.1] simulated steps. Termination pays zero, including at `t = 50`. After an earlier exit, treat remaining rewards as zero. If the first disagreement is at `d`, at most `50 − d` reward-bearing decisions can differ, including the current decision. Even if the policies take entirely different actions thereafter, the absolute difference in their batch mean returns is bounded by

```text
200.1 × [(50 − 48) + (50 − 50)] / 1,000 = 0.4002 simulated steps per episode.
```

This bound uses the disagreement times alone. Separately, R queried 45 times at the final decision. Omitting only those reads would save 45/3,006 of the reads with unchanged simulated return under the same reward convention.

## A tighter bound from the observed state

`scripts/check_suffix_bound.py` matches the two first disagreements to the six R records in `data/gate_suffix_evidence.csv`, covering decisions 48–50 in each of the affected episodes. It checks the digest and simulator parameters in `data/gate_suffix_sources.json`, the trigger records in `data/gate_candidates.csv.gz` and all 1,000 paired returns in `data/paired_episode_evidence.csv`.

In batch 1 the same frozen deterministic DQN proposes and executes reminders. R and U_T share the initial state, scenario and time-indexed random draws, eligibility, thresholds, fusion rule and cap. Only the score changes. Queries have no direct cost. All rewards from termination onward are zero, including at the scheduled final decision. These assumptions make it possible to bound the return even though U_T's later actions were never observed.

1. In episode 119, the first disagreement occurs at `t = 50`. Its contribution to the return difference is zero.
2. In episode 73 at `t = 48`, the controller proposes action 2 in true context 1. R queries, changes to action 3 and receives 36.39934256 steps. U_T skips and executes the original, mismatched proposal. It receives 0.1 steps. Both actions send a reminder and therefore produce the same habituation. Write `z = 36.39934256 − 0.1` for R's immediate advantage.
3. At `t = 49`, R waits and receives 0.1. U_T's disengagement started near 0.00343 at `t = 48`. Even two mismatches add only 0.8, below the 0.99 exit threshold. Thus U_T receives at least 0.1. A matched reminder would give the largest possible bonus. Sending it raises habituation by another 0.05, reducing the available bonus by `200 × 0.05 = 10`. The largest bonus U_T can obtain is therefore `z − 10`.
4. The episode-73 advantage lies between `z − (z − 10) = 10` and `z`. All other episodes have zero contribution. Dividing by 1,000 gives the following bounds in simulated steps per episode.

| Batch-1 contrast | Deterministic implication |
| --- | ---: |
| Mean R − U_T | [0.0100, 0.03630] |
| Mean U_T − N | >110.40 |

The second row follows by subtracting the upper bound from the paired mean R − N, approximately 110.4395993. The script uses unrounded returns and rounds the final bounds outward, giving [110.4032, 110.4296] for U_T − N. These consequences of the archived batch and reward rule carry no confidence level and do not predict the effect on new scenarios, controllers or thresholds. The 3,004 U_T triggers above count decisions on R's histories. A different first query can change later inputs and actual use.

## Optional reconstruction from the research archive

To reconstruct the paired episode and scoring files, use the extracted [research logs ZIP](https://github.com/fx2216-Aurelia/6885figure/releases/download/v6.0.0/NeuroSync_E6885_Research_Logs.zip) or an original checkout containing the listed `formal_episodes.csv` files. The following commands replace local evidence and manifests, even when `--check-only` suppresses rendering. Use a disposable copy of the course directory.

```sh
python3 -B scripts/reproduce_evidence.py --extract-from /path/to/neurosync --check-only
python3 -B scripts/check_scoring_ablation.py --extract-from /path/to/neurosync
```

[REPRODUCE.md](REPRODUCE.md) describes how to run both `check_gate_agreement.py` and `check_suffix_bound.py` with `--research-zip`. These options compare the compact evidence with the original logs. The gate audit reconstructs eligibility from the full R trajectories and verifies the original thresholds. For the simulator source, see the [pinned fetch instructions](REPRODUCE.md#simulation-source-and-environment).
