#!/usr/bin/env python3
"""Build fixed-cohort cumulative R−N curves from the archived raw rewards."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RUN = Path('part2_stepcount/s3a_same_step_measurement/outputs/20261213T1800_r_vs_n_formal')
HORIZON = 51
T95 = 2.7764451051977987


def scene_key(row):
    return tuple(int(row[field]) for field in ('repeat', 'episode', 'env_seed'))


def audited_rewards(run):
    trajectories = defaultdict(dict)
    with gzip.open(run / 'formal_steps.csv.gz', 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            key = scene_key(row) + (row['group'],)
            decision = int(row['decision_index'])
            if decision in trajectories[key]:
                raise ValueError(f'Duplicate decision {key}, {decision}')
            trajectories[key][decision] = float(row['reward_raw'])

    pairs = {}
    with (run / 'paired_episode_comparisons.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = scene_key(row)
            if key in pairs:
                raise ValueError(f'Duplicate episode pair {key}')
            arms = []
            for group in ('R', 'N'):
                observed = trajectories.pop(key + (group,))
                length = int(row[f'{group}_steps'])
                if not 0 < length <= HORIZON or set(observed) != set(range(length)):
                    raise ValueError(f'Missing or duplicate time index in {key}, {group}')
                reward = [observed[t] for t in range(length)]
                if not math.isclose(math.fsum(reward), float(row[f'{group}_return_raw']), abs_tol=1e-8):
                    raise ValueError(f'Return failed to reconcile for {key}, {group}')
                arms.append(reward)
            pairs[key] = arms
    if trajectories or len(pairs) != 1000:
        raise ValueError('The saved step and paired episode inventories disagree')
    return pairs


def write_rows(path, records):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, required=True,
                        help='Unpacked research share or research checkout with the original step logs')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    pairs = audited_rewards(args.research_root / RUN)
    model_output = []
    for model in range(5):
        matched = [episodes for key, episodes in pairs.items() if key[0] == model]
        if len(matched) != 200:
            raise ValueError(f'Expected 200 paired scenes for model {model}')
        for t in range(HORIZON):
            risks = [math.fsum(risk[:t + 1]) for risk, _ in matched]
            no_reads = [math.fsum(no_read[:t + 1]) for _, no_read in matched]
            model_output.append({
                'model': model, 'decision_index': t, 'paired_scenarios': len(matched),
                'R_scenarios_reaching_t': sum(len(risk) > t for risk, _ in matched),
                'N_scenarios_reaching_t': sum(len(no_read) > t for _, no_read in matched),
                'mean_R_cumulative_return': mean(risks),
                'mean_N_cumulative_return': mean(no_reads),
                'mean_paired_cumulative_difference_R_minus_N': mean(
                    risk - no_read for risk, no_read in zip(risks, no_reads)
                ),
            })
    summary = []
    for t in range(HORIZON):
        values = [row['mean_paired_cumulative_difference_R_minus_N']
                  for row in model_output if row['decision_index'] == t]
        center = mean(values)
        half = T95 * stdev(values) / math.sqrt(len(values))
        summary.append({
            'decision_index': t, 'models': len(values),
            'mean_R_minus_N': center, 'ci95_low': center - half, 'ci95_high': center + half,
        })
    if not math.isclose(summary[-1]['mean_R_minus_N'], 110.440, abs_tol=.0005):
        raise ValueError(f'Final cumulative endpoint differs from the formal report: {summary[-1]}')
    write_rows(args.outdir / 'cumulative_return_by_model.csv', model_output)
    write_rows(args.outdir / 'cumulative_return_summary.csv', summary)
    print('Audited 1000 paired scenes across 51 decision times.')
    print(summary[-1])


if __name__ == '__main__':
    main()
