#!/usr/bin/env python3
"""Regenerate the trade-off panel from paired, audited simulator episodes."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PAIRED = DATA / 'paired_episode_evidence.csv'
QUALITY = DATA / 'tradeoff_quality_episodes.csv'
QUALITY_MANIFEST = DATA / 'tradeoff_quality_sources.json'
QUALITY_SOURCE = Path('part2_stepcount/s3a_same_step_measurement/outputs') / (
    '20261214T1030_rn_quality_formal_retry1/formal_episodes.csv'
)
QUALITY_SOURCE_SHA256 = 'd3fc79258bfcde2ded53786c7bd4f44754bfcebe9589eb4337e5c961e58815a3'
CONDITIONS = ('N', 'R_ref', 'R_sigma06', 'R_sigma08', 'R_rho05', 'R_rho08')
CAPS = (1, 3, 5)
T_CRITICAL = 2.7764451051977987


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export_quality(repo):
    source = repo / QUALITY_SOURCE
    if digest(source) != QUALITY_SOURCE_SHA256:
        raise ValueError('The original reading-quality evaluation has a different SHA-256.')
    grouped = defaultdict(dict)
    for row in read_rows(source):
        if row['phase'] != 'formal':
            raise ValueError('Unexpected calibration outcome in the formal file.')
        key = (int(row['repeat']), int(row['episode']))
        group = row['group']
        if group in grouped[key]:
            raise ValueError(f'Duplicate quality condition in {key}: {group}')
        grouped[key][group] = row

    columns = ['repeat', 'episode', 'env_seed']
    for group in CONDITIONS:
        columns.extend((f'{group}_return_raw', f'{group}_measurements'))

    with QUALITY.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for (repeat, episode), group_rows in sorted(grouped.items()):
            if set(group_rows) != set(CONDITIONS):
                raise ValueError(f'Incomplete condition pairing in {repeat, episode}')
            seeds = {row['env_seed'] for row in group_rows.values()}
            if len(seeds) != 1:
                raise ValueError(f'Unmatched scenario seeds in {repeat, episode}')
            out = {'repeat': repeat, 'episode': episode, 'env_seed': seeds.pop()}
            for group, row in group_rows.items():
                out[f'{group}_return_raw'] = row['return_raw']
                out[f'{group}_measurements'] = row['measurements']
            writer.writerow(out)

    manifest = {
        'source_file': QUALITY_SOURCE.as_posix(),
        'source_sha256': QUALITY_SOURCE_SHA256,
        'included_csv_sha256': digest(QUALITY),
        'paired_scenarios': len(grouped),
        'conditions': list(CONDITIONS),
    }
    QUALITY_MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def paired_summary(rows, first, second):
    effects = defaultdict(list)
    for row in rows:
        effects[int(row['repeat'])].append(float(row[first]) - float(row[second]))
    model_means = [mean(values) for _, values in sorted(effects.items())]
    if len(model_means) != 5:
        raise ValueError('A model-level interval requires the five registry checkpoints.')
    center = mean(model_means)
    radius = T_CRITICAL * stdev(model_means) / math.sqrt(5)
    return model_means, center, center - radius, center + radius


def check_grid(rows, scenario_key, episodes_per_model, expected_repeats):
    key_counts = Counter((int(row['repeat']), int(row[scenario_key])) for row in rows)
    expected = {(i, j): 1 for i in expected_repeats for j in range(episodes_per_model)}
    if dict(key_counts) != expected:
        raise ValueError('Unexpected missing or duplicate model/scenario pairs.')
    if len({row['env_seed'] for row in rows}) != len(rows):
        raise ValueError('Unexpected environment seed reuse within a comparison.')


def recover():
    if digest(PAIRED) != read_manifest(DATA / 'evidence_sources.json')['included_csv_sha256']:
        raise ValueError('Paired evidence checksum failed.')
    if digest(QUALITY) != read_manifest(QUALITY_MANIFEST)['included_csv_sha256']:
        raise ValueError('Reading-quality evidence checksum failed.')
    planner = defaultdict(list)
    for row in read_rows(PAIRED):
        if row['contrast'] == 'AOMDP_minus_R':
            planner[int(row['budget'])].append(row)
    if set(planner) != set(CAPS):
        raise ValueError('Cross-budget evidence has unexpected caps.')
    budget = {}
    for cap, rows in sorted(planner.items()):
        check_grid(rows, 'scenario', 100, range(5))
        if any(not 0 <= int(row[key]) <= cap for row in rows for key in ('reads_a', 'reads_b')):
            raise ValueError(f'Invalid acquisition count for cap {cap}.')
        budget[cap] = {
            'return': paired_summary(rows, 'return_a', 'return_b'),
            'reads_planner': mean(int(row['reads_a']) for row in rows),
            'reads_risk': mean(int(row['reads_b']) for row in rows),
        }

    quality_rows = read_rows(QUALITY)
    check_grid(quality_rows, 'episode', 200, range(5))
    if any(int(row['N_measurements']) != 0 for row in quality_rows):
        raise ValueError('No-query baseline acquired an additional reading.')
    quality = {
        group: paired_summary(quality_rows, f'{group}_return_raw', 'N_return_raw')
        for group in CONDITIONS[1:]
    }
    for middle, end in (('R_sigma06', 'R_sigma08'), ('R_rho05', 'R_rho08')):
        if not all(a > b > c for a, b, c in zip(
                quality['R_ref'][0], quality[middle][0], quality[end][0])):
            raise ValueError('Gains do not decline at both increments for every model.')
    _, center, low, high = paired_summary(
        quality_rows, 'R_rho08_return_raw', 'R_ref_return_raw')
    print(f'Correlation 0.8 versus 0: {center:+.3f} [{low:.3f}, {high:.3f}]')
    print('Both reading-quality sweeps decrease at each increment for all five models.')
    return budget, quality


def draw(budget, quality, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    navy, teal, beige, amber = '#183044', '#167D79', '#E8D9C1', '#9F6D3F'
    quiet, grid, spine = '#546575', '#E0E8ED', '#9BAAB5'
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelcolor': navy,
        'axes.edgecolor': spine, 'axes.linewidth': 0.55, 'xtick.color': quiet,
        'ytick.color': quiet, 'text.color': navy, 'pdf.fonttype': 42,
        'savefig.facecolor': 'white', 'axes.unicode_minus': True,
    })
    fig = plt.figure(figsize=(6.8, 2.14), facecolor='white')
    a, b, c = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1, 1, 1.42]})
    fig.subplots_adjust(left=.085, right=.976, bottom=.225, top=.76, wspace=.54)

    def title(axis, letter, heading):
        axis.text(0, 1.17, f'{letter}  {heading}', ha='left', va='bottom',
                  transform=axis.transAxes, fontsize=9.1, weight='bold')

    def style(axis, dimension):
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(length=0, pad=3)
        axis.set_axisbelow(True)
        axis.grid(axis=dimension, color=grid, linewidth=.55)

    title(a, 'A', 'Planning gain')
    style(a, 'y')
    a.axhline(0, color=quiet, lw=.75, ls=(0, (2.5, 2)), zorder=1)
    offsets = (-.18, -.09, 0, .09, .18)
    for i, cap in enumerate(CAPS):
        models, center, low, high = budget[cap]['return']
        a.scatter([i + dx for dx in offsets], models, s=10, color='#96AABA',
                  alpha=.82, edgecolors='white', linewidths=.25, zorder=2)
        a.errorbar(i, center, yerr=[[center - low], [high - center]], fmt='D', color=navy,
                   ms=4, lw=1, capsize=3, capthick=.8, zorder=3)
    a.set(xlim=(-.52, 2.52), ylim=(-27, 46), yticks=[-20, 0, 20, 40],
          xticks=range(3), xticklabels=CAPS, xlabel='Extra-read cap',
          ylabel='Planner − risk gate\n(simulated steps / episode)')

    title(b, 'B', 'Actual reads')
    style(b, 'y')
    for i, cap in enumerate(CAPS):
        values = budget[cap]
        b.bar(i - .14, values['reads_risk'], width=.23, color=beige, edgecolor=amber, lw=.7)
        b.bar(i + .14, values['reads_planner'], width=.23, color=teal, edgecolor=teal, lw=.7)
        b.hlines(cap, i - .37, i + .37, color=quiet, linewidth=.7, linestyles=(0, (2, 1.6)))
    b.set(xlim=(-.53, 2.53), ylim=(0, 5.35), yticks=[0, 1, 3, 5],
          xticks=range(3), xticklabels=CAPS, xlabel='Extra-read cap', ylabel='Reads / episode')
    b.legend(handles=[
        Line2D([], [], color=amber, marker='s', markerfacecolor=beige, linestyle='', markersize=4, label='Risk gate'),
        Line2D([], [], color=teal, marker='s', linestyle='', markersize=4, label='Planner'),
    ], loc='lower left', bbox_to_anchor=(-.025, .995), ncol=2, frameon=False,
        handletextpad=.3, columnspacing=.65, handlelength=.9, fontsize=6.7, borderaxespad=0)

    title(c, 'C', 'Second-read quality')
    style(c, 'x')
    c.axvline(0, color=quiet, lw=.75, ls=(0, (2.5, 2)), zorder=1)
    c.axhspan(-.45, .45, color='#F4EEE5', zorder=0)
    for i, (condition, value) in enumerate(quality.items()):
        _, center, low, high = value
        color = navy if condition == 'R_ref' else (teal if 'sigma' in condition else amber)
        c.errorbar(center, i, xerr=[[center - low], [high - center]], fmt='D', color=color,
                   ms=4, lw=1.05, capsize=3, capthick=.8)
    c.set(xlim=(-5, 151), xticks=[0, 50, 100, 150], ylim=(4.55, -.55),
          yticks=range(5), yticklabels=['Ref.', r'$\sigma_2=.6$', r'$\sigma_2=.8$', r'$\rho=.5$', r'$\rho=.8$'],
          xlabel='Risk gate − no query\n(simulated steps / episode)')
    c.text(0, 1.01, r'Reference $\sigma_2=.4$, $\rho=0$', ha='left', va='bottom',
           transform=c.transAxes, fontsize=6.7, color=quiet)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'Title': 'Sequential sensing trade-offs'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract-quality', type=Path, metavar='REPOSITORY')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/sequential_tradeoffs.pdf')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.extract_quality:
        export_quality(args.extract_quality)
    budget, quality = recover()
    for cap, point in budget.items():
        _, center, low, high = point['return']
        print(f'Cap {cap}: {center:+.3f} [{low:.3f}, {high:.3f}], '
              f'actual reads = {point["reads_planner"]:.3f} / {point["reads_risk"]:.3f}')
    for group, (_, center, low, high) in quality.items():
        print(f'{group} minus N: {center:+.3f} [{low:.3f}, {high:.3f}]')
    if not args.check_only:
        draw(budget, quality, args.output)


if __name__ == '__main__':
    main()
