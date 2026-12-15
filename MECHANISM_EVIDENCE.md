# One-read selection mechanism evidence

Main Figure 4 (`figures/figS1_single_query_v3.pdf`) uses the audited StepCount run `part2_stepcount/s3a_same_step_measurement/outputs/20261214T1205_r_selection_mechanism_formal`. The bundled evidence preserves 225 group–snapshot memberships covering 196 unique snapshots. The same saved branches supply details for any snapshot selected by more than one group. Source checksums are in `data/mechanism_source_manifest.json`.

## Recompute main Figure 4

The following checks use Python 3.9 or later and the bundled `data/mechanism_selected_snapshots.csv`. The first checks paired contrasts and controller action counts. The second also reports the mean one-read gain for each rule.

```sh
python3 -B scripts/plot_mechanism.py --check-only
python3 -B scripts/check_gate_agreement.py
```

For a fresh render with NumPy and Matplotlib, run this command from a working copy of the course directory. It writes `figures/figS1_single_query_v3.pdf` and a matching PNG.

```sh
python3 -B scripts/plot_figS1_v3.py . figures
```

The historical filename refers to an earlier placement. Supplementary Figure S1 shows action changes at actual online queries. Supplementary Table S2 compares trigger decisions on logged histories. The one-read replay and these two online analyses use different samples. The [state-dependent bound](EVIDENCE_REPRODUCTION.md) concerns batch 1 only. In this replay neither branch can query later. In the separate [value-gate experiment](REPRODUCE.md#one-read-value-gate-experiment), skipping preserves the option to query later under dynamic risk.

### Optional export from the original run

The next command needs a complete extracted research run, including its paired branch returns and audit files. It rewrites the local compact CSV and manifest even in `--check-only` mode. Use a disposable copy of the course package.

```sh
python3 -B scripts/plot_mechanism.py --extract-from /path/to/neurosync/part2_stepcount/s3a_same_step_measurement/outputs/20261214T1205_r_selection_mechanism_formal --check-only
```

The exporter verifies the original formal audit, the frozen seed checks, matched branch seed tuples, and equality between the mean of the 20 paired branch differences and each saved snapshot gain. It stores the three action-transition counts from the paired branch decisions and the simulated current context.

## Statistical units and interpretation

A samples randomly from all reached target states. B samples randomly among states with a tailored proposal from the gate network. C ranks that same subset by the estimated probability that the gate's proposed reminder context is wrong. Each of the 25 pools supplied three selections per rule, without a risk threshold. The continuous-probability DQN supplied gate proposals. A separate Fixed95-trained reminder DQN generated the no-query histories and chose the actions in both branches. Each snapshot compares one same-step additional reading with skipping that read, followed by the same frozen reminder controller using its usual single reading. The analysis averages branch pairs within snapshot, snapshots within pool, and pools within model. Descriptive paired 95% t intervals use the five model-level differences.

The mean one-read gains in simulated suffix steps are −1.336 for A, −4.795 for B and −3.488 for C. The main C−B estimate is +1.307 simulated steps [−14.663, +17.276]. B−A is −3.459 [−18.014, +11.097] and C−A is −2.152 [−24.392, +20.088]. These are local replay effects under the correlated read model and fixed fusion/controller. All three intervals cross zero. At the states selected by C, the separate reminder controller initially waited at 28/75 states, compared with 13/75 for B.

The action-transition diagnostics count paired futures. For a wrong-tailored starting action, wrong-to-correct frequencies are 4/40 (A), 3/60 (B), and 26/120 (C). Wrong-to-wait frequencies share those denominators and have numerators 19, 29, and 52. For a correct-tailored starting action, correct-to-wrong frequencies are 2/780, 2/1180, and 7/820. Within-snapshot futures and overlapping selections are dependent. These counts describe how the selected states responded and the return contrasts quantify the resulting replay effects.

## Seed audit

The formal manifest contains 14,415 unique seed values after 13 replacements. The observed historical collisions `2030441859` and `1800208434` are absent from that manifest and were replaced by `2929160066` and `3418634655`, respectively. The formal audit found zero overlap with successfully read historical sources and recorded one older malformed protection JSON. The first formal entry attempt stopped before replay due to a guard helper name error. The completed run passed the independent audit on 3,920 paired futures and 7,840 branch episodes.
