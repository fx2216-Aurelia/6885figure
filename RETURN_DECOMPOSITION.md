# Return accumulated before and after the earlier termination

Main Figure 2 compares R with N in batch 1. Here the suffix starts when the shorter episode has ended. The separate [directional scoring bound](EVIDENCE_REPRODUCTION.md) compares R with U_T and starts at their first differing query decision. The two calculations use different reference policies and split points.

Each of the existing 1,000 StepCountJITAI R/N pairs has two policy-specific lengths, `T_R` and `T_N`. Let `m = min(T_R, T_N)`. In each policy log, sum raw rewards over `0 <= t < m` for the overlap and over `m <= t < T_arm` for the suffix. Subtract the N sum from the R sum for each component. The suffix contribution is zero for both arms when lengths agree. The two components add to the original paired episodic return difference.

| Component | R minus N, simulated steps | Descriptive 95% paired interval |
| --- | ---: | ---: |
| Overlapping decision indices | +69.738 | [+55.463, +84.013] |
| After the earlier termination | +40.702 | [+2.338, +79.066] |
| Total | +110.440 | [+63.298, +157.582] |

The score for a model is the mean of its 200 paired scenarios, and the reported estimate gives equal weight to the five model means. The intervals use a two-sided paired t interval with four degrees of freedom. R and N average 50.711 and 49.767 realized decisions. R lasts longer in 36 pairs, N in 2, and the lengths tie in 962.

The overlap is a set of aligned decision indices. Policy state and actions may differ at those indices. Because the split point depends on realized termination in both policies, this is a descriptive breakdown of the observed return gap and does not identify a treatment mediation effect.

## Recompute from the submission bundle

```sh
python3 -B scripts/check_return_decomposition.py
```

The script verifies the compact CSV and its previously archived paired reference by SHA-256. It checks that both sums reconstruct each arm's original episodic return and that the overlapping length is the shorter logged length. The compact data and its provenance are in `data/return_decomposition_pairs.csv` and `data/return_decomposition_sources.json`.

## Rebuild from the original research checkout

```sh
python3 -B scripts/check_return_decomposition.py --extract-from /path/to/neurosync
```

This command reads the pinned `formal_steps.csv.gz` and `paired_episode_comparisons.csv` under `part2_stepcount/s3a_same_step_measurement/outputs/20261213T1800_r_vs_n_formal`, checks the source hashes and step/episode coverage, reconciles the sums against the independent archived paired returns in `data/paired_episode_evidence.csv`, and rebuilds only the compact evidence and its manifest. No simulator or model execution is required. The command uses the Python standard library.
