# Reading-quality evidence

Run these standard-library checks from the course root with Python 3.9 or later. The first checks the paired contrasts below. The second covers all of the sensor conditions in main Figure 3 as well as the separate planning comparison.

```bash
python3 -B scripts/check_reading_quality.py
python3 -B scripts/plot_tradeoffs.py --check-only
```

The first check reads `data/reading_quality_episodes.csv`, pairs conditions by checkpoint and scenario, and averages the 200 paired episode differences within each of five checkpoints. It computes the descriptive 95% paired t interval from the five checkpoint means with four degrees of freedom. The read counts are arithmetic means over the 1,000 matched scenarios. The quality sweep uses a separate batch of scenarios. Its independent-read reference therefore differs from the R − N estimate in main Table 1.

| Contrast | Return difference per episode | Descriptive 95% paired interval |
| --- | ---: | ---: |
| Higher independent noise minus reference (`R_sigma08 − R_ref`) | −45.003 | [−77.634, −12.372] |
| Correlated read minus no read (`R_rho08 − N`) | +33.358 | [+14.844, +51.872] |

The reference and higher-noise conditions used 2.913 and 2.883 reads per episode, respectively. The correlated-read condition used 2.851 more reads per episode than the no-read baseline. Return is measured in raw simulated steps.

## Source

The evidence was extracted from `part2_stepcount/s3a_same_step_measurement/outputs/20261214T1030_rn_quality_formal_retry1/formal_episodes.csv` in the NeuroSync research repository. The source log contains six conditions. The compact file for the first check includes the four conditions required for the two contrasts above, with original raw returns, measurement counts, checkpoint indices, episode indices and common environment seeds. The full sweep is available in `data/tradeoff_quality_episodes.csv`.

The run's `frozen_config.json` identifies the reference as `sigma2=0.4, rho=0`, the higher-noise condition as `sigma2=0.8, rho=0`, and the correlated condition as `sigma2=0.4, rho=0.8`. The first-read standard deviation is 0.4. The run's `REPORT.md` and `summary_reconciled.json` document the audit of the original simulator outputs.

| File | SHA-256 |
| --- | --- |
| Original `formal_episodes.csv` | `d3fc79258bfcde2ded53786c7bd4f44754bfcebe9589eb4337e5c961e58815a3` |
| Original `frozen_config.json` | `0b7612c628113198acdcb947fcbed5bb9ac48d3ca2891501b56be03c81a1a7c4` |
| Archived `reading_quality_episodes.csv` | `3a77f43df8353803f5c61cb6e29c02c2c161df01c6a21d9c7ac51fca087ac83e` |

With the original repository available, pass the absolute path of its `formal_episodes.csv` as `--source-episodes`. The check verifies the original file's digest, confirms that all four conditions share their scenario seeds, and compares the projected source rows with the archive.
