# Simulation source and checkpoints

For the nine offline checks, return to the [course root](../README.md) and run `python3 verify.py`. The [bundled evidence](../data/) is sufficient. No GitHub sign-in, checkpoint loading or simulator execution is required.

## Original experiments

[part2_stepcount](part2_stepcount/) preserves the original directory structure for project modules, configurations, runners, dependency lists and 25 checkpoint ZIP files. The [checkpoint index](CHECKPOINT_INDEX.csv) records the role, model index, path and SHA-256 digest of each set of weights. In experiments that use separate networks, the continuous-probability DQN proposes an action for the risk gate and the Fixed95 DQN selects the reminder.

Course v6 removes the developer’s home directory from serialized checkpoint metadata and normalizes some paths in archived scripts and manifests. The policy weights are unchanged. In the index, `sha256` identifies each distributed ZIP, `original_sha256` identifies the original checkpoint archive and `policy_sha256` identifies its unchanged `policy.pth` payload. Historical experiment manifests refer to the original checkpoint hashes.

The optional [research logs ZIP](https://github.com/fx2216-Aurelia/6885figure/releases/download/v6.0.0/NeuroSync_E6885_Research_Logs.zip) contains the earlier runs’ logs and configuration records with local paths redacted. Checkpoints are distributed here. The upstream simulator is available separately through the [pinned fetch instructions](../REPRODUCE.md#simulation-source-and-environment).

## Course v6 addition

The [value-gate runner](value_gate/run_recovery.py) comes from the later run `20261215T084559_measurement_value_gate_recovery1`. Its [evaluation records and diagnostics](../data/value_gate/) are included separately in the course repository. See the [experiment notes](../REPRODUCE.md#one-read-value-gate-experiment) for the executed snapshot schedule, training split and paired estimates.

The archived runners document the simulation workflows. Some resolve paths relative to the original research checkout and rely on earlier outputs, saved snapshots, seed manifests or Git metadata. The [reproduction guide](../REPRODUCE.md) maps the reported results to their source runs.
