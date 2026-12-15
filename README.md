# Action-Conditioned Context Acquisition for Budgeted Adaptive Reminders

Aurelia Xia · ELEN E6885 · Course version 6

[Main paper](NeuroSync_E6885_Course_v6.pdf) · [Supplement](NeuroSync_E6885_Course_v6_Supplement.pdf) · [Download the course files](https://github.com/fx2216-Aurelia/6885figure/releases/download/v6.0.0/NeuroSync_E6885_Course_v6_LaTeX_and_Reproduction.zip) · [Reproduction guide](REPRODUCE.md)

When should a reminder system spend a limited budget on a second reading? In 1,000 paired StepCountJITAI scenarios, a fixed-threshold risk gate gained **110.4 simulated steps per episode** over the same controller without queries. It used 3.01 extra readings per episode. The gate considered only context-specific reminders. With that restriction and the same thresholds, mismatch risk and uncertainty disagreed at just 2 of 30,020 eligible decisions on the logged histories. On this batch, the [return difference between those two rules](EVIDENCE_REPRODUCTION.md#a-tighter-bound-from-the-observed-state) is bounded between 0.0100 and 0.03630 simulated steps per episode.

Course v6 adds a [one-read experiment](REPRODUCE.md#one-read-value-gate-experiment) with a learned gate and a separate, time-varying risk baseline. The learned gate minus dynamic risk averaged **−26.1 simulated steps per episode** with a descriptive 95% interval of **[−89.9, +37.6]**. The interval includes both losses and gains. All results concern simulated behavior.

## Verify the results offline

Download and extract the course files, or use a local checkout of the [main branch](https://github.com/fx2216-Aurelia/6885figure/tree/main). From the directory containing [verify.py](verify.py), run

```sh
python3 verify.py
```

Python 3.9 or later and its standard library are sufficient. The command checks the bundled evidence and action counts, then runs all nine analyses. Once the files are local, verification needs no GitHub account, network connection, checkpoints, simulator, TeX installation or plotting libraries. The [reproduction guide](REPRODUCE.md) lists each check and its inputs.

## Read the evidence

| Question | Evidence and calculation |
| --- | --- |
| How much did querying help, and how much did the proposal’s direction matter? | [Online comparisons and bounds](EVIDENCE_REPRODUCTION.md) |
| When did the return difference accrue? | [Return decomposition](RETURN_DECOMPOSITION.md) |
| What changed with sensor noise or correlated readings? | [Reading quality](READING_QUALITY_EVIDENCE.md) |
| How did three rules for spending a single read compare? | [One-read replay](MECHANISM_EVIDENCE.md) |
| Did a learned value gate improve on dynamic risk? | [Evaluation records](data/value_gate/) · [Analysis](scripts/check_value_gate.py) · [Figure S2](figures/figS2_value_gate.pdf) |

## Build the paper and figures

The [paper source](main.tex), [supplement source](supplement.tex), [bibliography](references.bib) and [vector figures](figures/) are included. With Tectonic and its TeX packages available, run

```sh
tectonic main.tex
tectonic supplement.tex
```

These commands produce `main.pdf` and `supplement.pdf`. The PDFs linked above carry the course release names. Tectonic may download packages on first use.

To redraw the empirical figures, run the commands below in a working copy. They replace the figure PDFs. The first command uses Matplotlib, NumPy, pandas and SciPy. The remaining commands use Matplotlib and NumPy. The third also writes a PNG.

```sh
python3 -B scripts/plot_action_return.py
python3 -B scripts/plot_quality_budget.py
python3 -B scripts/plot_figS1_v3.py . figures
python3 -B scripts/plot_value_gate.py
```

| Figure | Subject | PDF | Source |
| --- | --- | --- | --- |
| 1 | Decision architecture | [Schematic](figures/architecture_v2.pdf) | Supplied vector artwork |
| 2 | Cumulative return and episodes still running | [Return trajectories](figures/fig5_return_gap.pdf) | [Cumulative returns](data/cumulative_return_by_model.csv) · [Episode pairs](data/return_decomposition_pairs.csv) |
| 3 | Sensor quality, planning and read use | [Trade-offs](figures/fig3_quality_budget.pdf) | [Quality](data/reading_quality_by_model.csv) · [Budgets](data/budget_tradeoff_by_model.csv) |
| 4 | Single-query replay and initial actions | [Replay](figures/figS1_single_query_v3.pdf) | [Selected snapshots](data/mechanism_selected_snapshots.csv) |
| S1 | Action changes at online queries | [Action transitions](figures/fig4_actions_by_p.pdf) | [Transition counts](data/02_action_transitions.csv) |
| S2 | Learned value gate under a one-read cap | [Value gate](figures/figS2_value_gate.pdf) | [Label pairs](data/value_gate/label_noise_diagnostic.csv) · [Evaluation episodes](data/value_gate/formal_episodes_postaudit.csv) |

## Source code and historical logs

The [course repository](https://github.com/fx2216-Aurelia/6885figure) contains the [analysis scripts](scripts/), [evidence](data/), [project code and checkpoint index](offline_sources/README.md) and [value-gate runner](offline_sources/value_gate/run_recovery.py).

The optional [original experiment logs](https://github.com/fx2216-Aurelia/6885figure/releases/download/v6.0.0/NeuroSync_E6885_Research_Logs.zip) preserve the earlier runs’ step records and configurations. The later [value-gate records](data/value_gate/) ship with course v6. The [pinned StepCountJITAI source](REPRODUCE.md#simulation-source-and-environment) is available separately for simulation work.
