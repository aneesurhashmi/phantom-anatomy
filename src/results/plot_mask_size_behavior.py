#!/usr/bin/env python3
"""Plot mask size versus judged behavior using completed experiments only.

Example (run from the repository root):
    python src/results/plot_mask_size_behavior.py --output-dir /tmp/mask_size_analysis

Reads *_llm.jsonl under experiments, requiring each judgment to match a successful
prediction in its _evaluation_input file inside experiments. Never imports filtration
results or calls a model. Defaults to gpt-6.1-sol / openai-responses judgments;
use --judge-model gpt-6-luna --judge-provider openai for the older judge.

Only bare no_mask, anatomy_masking, background_masking and blank_image/blank_image are used.
Percent removed = organ fraction for anatomy masking, its complement for background
masking, 0 for clean and 100 for the blank image (blank_image). Fractions use cached binary-mask voxel
sums and mask HEADER dimensions (the same grid as inference), not voxel arrays.
Arbitrary multi-mask unions are excluded: sums would double-count overlaps.
The known disjoint Left lung + Right lung pair is supported.

Exports separate and combined accuracy and abstention figures as all-model
comparisons and five-column model grids. Also saves CSVs and a JSON audit.
When matched random-region judgments are available, also exports both layouts
for the same QAs at 0% (no_mask), 20%, 50%, 80%, and 100% (blank image).
Use --show-trends to also export annotated random-mask figures with Pearson r
and fitted slopes across all five masking levels.
Common quantile bins describe the pooled size distribution; clean
and the blank image have separate endpoint bins. One QA-condition contributes one vote.
Accuracy = correct / all valid labels, including abstentions in the denominator.
Intervals are percentile bootstrap intervals resampling REPORTS, not individual
QAs. Curves use all available results with consistent judge settings. Models can have different
completed cohorts. Curves are descriptive: organ, task, mask type, and cohort
composition confound size. Use --question-type and --masking to inspect strata.

Requires numpy, matplotlib and nibabel. Creates or reuses the output directory,
overwriting generated analysis files without changing inputs. Live JSONL files are read as snapshots;
an incomplete trailing line is ignored and counted in the audit.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import BENCHMARK_ROOT, DATA_ROOT

from src.results.table_conventions import MODEL_LABELS, ordered_models

DATA = DATA_ROOT
CONDITIONS = {'no_mask', 'anatomy_masking', 'background_masking', 'blank_image', 'blank_image'}
LABELS = {'correct', 'incorrect', 'abstention'}
SHARED_STEM = 'shared_cohort_intersection_all_experiments'
RANDOM_STEM = f'{SHARED_STEM}_random_masking'
RANDOM_LEVELS = {f'random_masking_{pct}pct': pct for pct in (20, 50, 80)}
PROGRESSION_LEVELS = {'no_mask': 0, **RANDOM_LEVELS, 'blank_image': 100}
PROGRESSION_CSV = 'random_masking_rates.csv'
SLOPES_TXT = 'random_masking_slopes.txt'
TREND_NOTE = 'Pearson r and slope across all five levels (slope in pp per +10 pp masked)'


def snapshot(path, audit):
    with path.open('rb') as stream:
        payload = stream.read(path.stat().st_size)
    if payload and not payload.endswith(b'\n'):
        payload, _, tail = payload.rpartition(b'\n')
        audit['ignored_trailing_bytes'] += len(tail)
    for index, line in enumerate(payload.splitlines()):
        if line.strip():
            try:
                yield index, json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f'{path}:{index + 1}: invalid JSON') from exc


def names(row):
    value = row.get('anatomies') if 'anatomies' in row else row.get('anatomy')
    return tuple(sorted(set([value] if isinstance(value, str) else value or [])))


def identity(row):
    return (row.get('model'), row.get('report_id'), row.get('image_path'),
            row.get('qa_id') or row.get('question'), row.get('question_type'),
            row.get('subtype'), names(row), row.get('question'), row.get('answer'),
            row.get('run_id'))


def condition(row):
    value = row.get('perturbation', '').strip()
    return 'blank_image' if value == 'blank_image' else value


def usable(row):
    return not row.get('error') and row.get('prediction') is not None


def load_rows(args, audit, *, random_masking=False):
    root = args.experiments_root.resolve()
    candidates = defaultdict(list)
    pattern = f'{RANDOM_STEM}*_llm.jsonl' if random_masking else '*_llm.jsonl'
    conditions = RANDOM_LEVELS if random_masking else CONDITIONS
    files = sorted(root.rglob(pattern))
    audit['judgment_files'] = [str(p) for p in files]
    for path in files:
        for _, row in snapshot(path, audit):
            if row.get('perturbation', '').strip() not in conditions:
                continue
            if args.models and row.get('model') not in args.models:
                continue
            if args.question_type and row.get('question_type') not in args.question_type:
                continue
            if (row.get('judge_model'), row.get('judge_provider')) != (args.judge_model, args.judge_provider):
                audit['other_judge_rows'] += 1
                continue
            if not usable(row) or row.get('judge_label') not in LABELS or row.get('evaluation_status') == 'skipped_model_error':
                audit['invalid_judgment_rows'] += 1
                continue
            source = Path(row.get('_evaluation_input') or '/nonexistent').resolve()
            if not source.is_relative_to(root) or not source.is_file():
                audit['source_missing_or_outside_experiments'] += 1
                continue
            if random_masking and source.name != f'{RANDOM_STEM}.jsonl':
                audit['unexpected_random_mask_source'] += 1
                continue
            candidates[source].append(row)

    selected = {}
    conflicts = set()
    for source, judged in sorted(candidates.items()):
        wanted = {r.get('_evaluation_index') for r in judged}
        predictions = {index: r for index, r in snapshot(source, audit) if index in wanted}
        for row in judged:
            original = predictions.get(row.get('_evaluation_index'))
            if (original is None or not usable(original) or identity(original) != identity(row)
                    or condition(original) != condition(row)
                    or any(original.get(f) != row.get(f) for f in
                           ('prediction', 'mask_path', 'perturbation_seed', 'slice_indices', 'inference_signature'))):
                audit['judgment_prediction_mismatch'] += 1
                continue
            if random_masking and (
                original.get('mask_percent') != RANDOM_LEVELS[condition(row)]
                or row.get('mask_percent') != original.get('mask_percent')
                or any(original.get(f) != row.get(f) for f in
                       ('mask_method', 'mask_domain', 'masked_input_fraction'))
            ):
                audit['judgment_prediction_mismatch'] += 1
                continue
            key = (*identity(row), condition(row))
            if key in selected:
                if any(selected[key].get(f) != row.get(f) for f in
                       ('prediction', 'judge_label', 'mask_path', 'perturbation_seed', 'slice_indices')):
                    conflicts.add(key)
                else:
                    audit['duplicate_rows'] += 1
            selected[key] = row
    for key in conflicts:
        selected.pop(key, None)
    audit['ambiguous_qa_conditions_excluded'] = len(conflicts)
    return list(selected.values())


def random_mask_progression(main_rows, masked_rows, audit):
    """Use the same model-QA cohort at every plotted mask percentage."""
    endpoints = {
        (Path(row['_evaluation_input']).parent, identity(row), condition(row)): row
        for row in main_rows
        if condition(row) in {'no_mask', 'blank_image'}
        and Path(row['_evaluation_input']).name == f'{SHARED_STEM}.jsonl'
    }
    by_qa = defaultdict(dict)
    for row in masked_rows:
        directory = Path(row['_evaluation_input']).parent
        by_qa[directory, identity(row)][condition(row)] = row

    observations = []
    for (directory, key), rows in by_qa.items():
        for kind in ('no_mask', 'blank_image'):
            endpoint = endpoints.get((directory, key, kind))
            if endpoint is not None:
                rows[kind] = endpoint
        missing = PROGRESSION_LEVELS.keys() - rows.keys()
        for kind in sorted(missing):
            audit[f'qa_missing:{kind}'] += 1
        if missing:
            audit['incomplete_qas'] += 1
            continue
        audit['matched_qas'] += 1
        for kind, percent in PROGRESSION_LEVELS.items():
            row = rows[kind]
            observations.append(dict(
                row, condition=kind, masked_pct=percent, bin=percent,
                accuracy=float(row['judge_label'] == 'correct'),
                abstention_rate=float(row['judge_label'] == 'abstention'),
            ))
    return observations


class MaskSizes:
    def __init__(self, args):
        self.root = args.mask_root.resolve()
        with args.mask_stats.open(newline='') as stream:
            self.stats = {r['sample_path']: r for r in csv.DictReader(stream)}

    @lru_cache(maxsize=None)
    def grid_size(self, relative):
        import nibabel as nib
        image = nib.load(str(self.root / relative), mmap=True)
        if len(image.shape) != 3:
            raise ValueError('non_3d_mask')
        return image.shape

    def fraction(self, row):
        paths = sorted(set(filter(None, (row.get('mask_path') or '').split(';'))))
        if not paths:
            raise ValueError('missing_mask_path')
        relative = []
        for value in paths:
            path = Path(value)
            if path.is_absolute():
                path = path.relative_to(self.root)
            if '..' in path.parts or len(path.parts) < 3:
                raise ValueError('unsupported_mask_path')
            relative.append(path)
        if len(relative) > 1 and {p.parts[-2] for p in relative} != {'Left lung', 'Right lung'}:
            raise ValueError('overlapping_union_not_available_in_cache')
        if len(relative) > 2 or len({str(p.parent.parent) for p in relative}) != 1:
            raise ValueError('unsupported_mask_union')
        shapes = {self.grid_size(str(p)) for p in relative}
        if len(shapes) != 1:
            raise ValueError('mask_grid_mismatch')
        total = math.prod(next(iter(shapes)))
        count = 0.0
        for path in relative:
            sample, column = str(path.parent.parent), '/'.join(path.parts[-2:])
            value = self.stats.get(sample, {}).get(column)
            if value is None or value == '':
                raise ValueError('missing_cached_mask_count')
            count += float(value)
        if not math.isfinite(count) or not 0 <= count <= total:
            raise ValueError('invalid_cached_mask_count')
        return count / total


def observations(rows, sizes, args, audit):
    result = []
    for row in rows:
        kind = condition(row)
        if kind in {'anatomy_masking', 'background_masking'}:
            if args.masking != 'both' and kind != args.masking:
                continue
            try:
                fraction = sizes.fraction(row)
            except (OSError, ValueError, KeyError) as exc:
                reason = 'missing_mask_file' if isinstance(exc, OSError) else str(exc)
                audit[f'mask_exclusion:{reason}'] += 1
                continue
            removed = 100 * (fraction if kind == 'anatomy_masking' else 1 - fraction)
        else:
            removed = 0.0 if kind == 'no_mask' else 100.0
        result.append(dict(row, condition=kind, masked_pct=removed,
                           accuracy=float(row['judge_label'] == 'correct'),
                           abstention_rate=float(row['judge_label'] == 'abstention')))
    return result


def assign_bins(rows, args):
    # Deduplicate across models so models with more completed QAs do not set bins.
    unique = {(*identity(r)[1:], r['condition']): r['masked_pct'] for r in rows
              if r['condition'] in {'anatomy_masking', 'background_masking'}}
    values = list(unique.values())
    edges = (np.array(args.bin_edges, dtype=float) if args.bin_edges else
             np.unique(np.r_[0, np.quantile(values, np.linspace(0, 1, args.bins + 1)), 100])
             if values else np.array([0., 100.]))
    if edges[0] != 0 or edges[-1] != 100 or np.any(np.diff(edges) <= 0):
        raise ValueError('Bin edges must strictly increase from 0 to 100')
    for row in rows:
        if row['condition'] == 'no_mask':
            row['bin'] = -1
        elif row['condition'] == 'blank_image':
            row['bin'] = len(edges) - 1
        else:
            row['bin'] = min(int(np.searchsorted(edges, row['masked_pct'], side='right')) - 1, len(edges) - 2)
    return edges


def summarize(rows, args, rng, paired=False):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['condition'] if paired else 'all', row['bin'])].append(row)
    result = []
    for (model, kind, bin_id), items in sorted(groups.items()):
        reports = defaultdict(list)
        for row in items:
            reports[str(row['report_id'])].append(row)
        # Resample whole reports, retaining all QA observations within each draw.
        counts = np.array([len(rs) for rs in reports.values()])
        weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), args.bootstrap)
        denominator = weights @ counts
        entry = dict(model=model, condition=kind, bin=bin_id, n=len(items),
                     n_reports=len(reports), mean_masked_pct=float(np.mean([r['masked_pct'] for r in items])),
                     plotted=len(items) >= args.min_count and len(reports) >= args.min_reports,
                     condition_counts=json.dumps(dict(Counter(r['condition'] for r in items))),
                     task_counts=json.dumps(dict(Counter(r['question_type'] for r in items))))
        for metric in ('accuracy', 'abstention_rate'):
            sums = np.array([sum(r[metric] for r in rs) for rs in reports.values()])
            boot = (weights @ sums) / denominator
            low, high = np.quantile(boot, [.025, .975])
            entry.update({metric: float(sum(sums) / sum(counts)), metric + '_low': float(low), metric + '_high': float(high)})
        result.append(entry)
    return result


def write_csv(path, rows, fields=None):
    if not rows and fields is None:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_random_mask_slopes(summary, output_dir):
    """Report trends in the matched random-mask rates at 20%, 50%, and 80%."""
    models = ordered_models({row['model'] for row in summary})
    names = {model: MODEL_LABELS.get(model, model) for model in models}
    name_width = max([len('Model'), *(len(name) for name in names.values())])
    levels = np.array(list(RANDOM_LEVELS.values())) / 10
    lines = [
        'Slope in pp per 10 pp masked (20%, 50%, and 80% random-mask levels)',
        '',
        f'{"Model":<{name_width}}  {"Accuracy":>9}  {"Abstention":>10}',
    ]
    for model in models:
        points = {row['condition']: row for row in summary
                  if row['model'] == model and row['condition'] in RANDOM_LEVELS and row['plotted']}
        slopes = []
        for metric in ('accuracy', 'abstention_rate'):
            slope = np.nan
            if points.keys() == RANDOM_LEVELS.keys():
                rates = 100 * np.array([points[condition][metric] for condition in RANDOM_LEVELS])
                slope = round(np.polyfit(levels, rates, 1)[0], 1)
            slopes.append('—' if not np.isfinite(slope) else '0.0' if slope == 0 else f'{slope:+.1f}')
        lines.append(f'{names[model]:<{name_width}}  {slopes[0]:>9}  {slopes[1]:>10}')
    report = '\n'.join(lines) + '\n'
    (output_dir / SLOPES_TXT).write_text(report, encoding='utf-8')
    print(report, end='')


def random_mask_trend(points, metric):
    """Return Pearson r and the slope in pp per 10 pp masked."""
    rates = {row['condition']: row[metric] for row in points
             if row['condition'] in PROGRESSION_LEVELS and row['plotted']}
    if rates.keys() != PROGRESSION_LEVELS.keys():
        return None, None
    y = 100 * np.array([rates[condition] for condition in PROGRESSION_LEVELS])
    if not np.isfinite(y).all():
        return None, None
    if np.ptp(y) == 0:
        return None, 0.0
    x = np.array(list(PROGRESSION_LEVELS.values())) / 10
    return float(np.corrcoef(x, y)[0, 1]), float(np.polyfit(x, y, 1)[0])


def format_trend(value, precision):
    if value is None:
        return 'n/a'
    value = round(value, precision)
    return (f'{value:+.{precision}f}' if value else f'{0:.{precision}f}').replace('-', '−')


def plot(summary, args, *, random_masking=False, show_trends=False):
    """Save separate and combined metric comparisons and model grids."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = ordered_models({r['model'] for r in summary})
    colors = {m: LINE_COLORS[i % len(LINE_COLORS)] for i, m in enumerate(models)}
    markers = {m: LINE_MARKERS[i % len(LINE_MARKERS)] for i, m in enumerate(models)}
    if random_masking:
        prefix = 'random_masking_'
        ticks = list(PROGRESSION_LEVELS.values())
    else:
        prefix = ''
        ticks = [0, 20, 40, 60, 80, 100]

    def draw(ax, model, metric):
        points = sorted([r for r in summary if r['model'] == model], key=lambda r: r['bin'])
        x = [r['mean_masked_pct'] for r in points]
        y = [100*r[metric] if r['plotted'] else np.nan for r in points]
        label = MODEL_LABELS.get(model, model)
        annotation = None
        if show_trends:
            r, slope = random_mask_trend(points, metric)
            annotation = f'r = {format_trend(r, 3)}   Slope = {format_trend(slope, 2)}'
            label += '\n' + annotation
        ax.plot(x, y, color=colors[model], marker=markers[model], linewidth=2,
                markersize=6.5, markeredgecolor='white', markeredgewidth=.8, label=label)
        if args.show_ci:
            ax.fill_between(x, [100*r[metric+'_low'] if r['plotted'] else np.nan for r in points],
                            [100*r[metric+'_high'] if r['plotted'] else np.nan for r in points],
                            color=colors[model], alpha=.08)
        return annotation

    def style(ax):
        ax.set(xlim=(-2, 102), ylim=(-3, 103), xticks=ticks)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.25, linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', labelsize=14)
        ax.xaxis.label.set_size(17)
        ax.yaxis.label.set_size(17)

    metrics = (('accuracy', 'Accuracy'), ('abstention_rate', 'Abstention rate'))
    title_prefix = 'Random mask size vs ' if random_masking else 'Mask size vs '
    ncols = 5
    nrows = math.ceil(len(models) / ncols)

    comparison_height = 7.5 if show_trends else 6
    legend_bottom = .37 if show_trends else .19 + .04 * nrows
    suffix = '_with_trends' if show_trends else ''

    def save(fig, filename):
        for ext in ('png', 'pdf'):
            fig.savefig(args.output_dir / f'{prefix}{filename}{suffix}.{ext}', dpi=180)
        plt.close(fig)

    def add_model_legend(fig, ax, center=.5):
        handles, labels = ax.get_legend_handles_labels()
        if show_trends:
            fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(center, .025),
                       ncols=3, frameon=False, fontsize=10, columnspacing=1.1,
                       handletextpad=.5, handlelength=1.5, title='Five levels · slope in pp per +10 pp masked')
        else:
            fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(center, .025),
                       ncols=ncols, frameon=False, fontsize=12, columnspacing=1.5)

    def draw_comparison(ax, metric, title):
        for model in models:
            draw(ax, model, metric)
        style(ax)
        ax.set(xlabel='Mask size (%)', ylabel=title + ' (%)')
        ax.set_title(title_prefix + title.lower(), fontsize=21)

    def draw_model_grid(fig, grid, metric):
        for index, model in enumerate(models):
            row, col = divmod(index, ncols)
            ax = fig.add_subplot(grid[row, col])
            annotation = draw(ax, model, metric)
            style(ax)
            ax.set_title(MODEL_LABELS.get(model, model), fontsize=18,
                         pad=19 if show_trends else None)
            if annotation is not None:
                ax.text(.5, 1.015, annotation, transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=12)
            ax.tick_params(labelleft=col == 0)

    for metric, title in metrics:
        fig, ax = plt.subplots(figsize=(9, comparison_height))
        draw_comparison(ax, metric, title)
        add_model_legend(fig, ax)
        fig.subplots_adjust(left=.12, right=.97, top=.88, bottom=legend_bottom)
        save(fig, f'{metric}_all_models')

        fig = plt.figure(figsize=(18.5, 3 * nrows + 1.3))
        grid = fig.add_gridspec(nrows, ncols, left=.075, right=.985,
                              top=.85, bottom=.17, hspace=.52, wspace=.22)
        draw_model_grid(fig, grid, metric)
        fig.suptitle(title_prefix + title.lower(), fontsize=22)
        if show_trends:
            fig.text(.5, .925, TREND_NOTE, ha='center', fontsize=12)
        fig.supylabel(title + ' (%)', x=.02, fontsize=17)
        fig.supxlabel('Mask size (%)', y=.065, fontsize=17)
        save(fig, f'{metric}_model_panels')

    fig, axes = plt.subplots(1, 2, figsize=(16, comparison_height))
    for ax, (metric, title) in zip(axes, metrics):
        draw_comparison(ax, metric, title)
    fig.subplots_adjust(left=.075, right=.98, top=.88, bottom=legend_bottom, wspace=.25)
    if show_trends:
        for ax in axes:
            bounds = ax.get_position()
            add_model_legend(fig, ax, center=(bounds.x0 + bounds.x1) / 2)
    else:
        add_model_legend(fig, axes[0])
    save(fig, 'accuracy_abstention_combined')

    fig = plt.figure(figsize=(18.5, 6 * nrows + 2.2))
    sections = fig.add_gridspec(2, 1, left=.075, right=.985,
                                top=.89 if show_trends else .92, bottom=.10, hspace=.32)
    if show_trends:
        fig.text(.5, .975, TREND_NOTE, ha='center', fontsize=12)
    for section, (metric, title) in zip(sections, metrics):
        grid = section.subgridspec(nrows, ncols, hspace=.52, wspace=.22)
        draw_model_grid(fig, grid, metric)
        bounds = section.get_position(fig)
        heading_offset = .045 if show_trends else .035
        heading = title_prefix + title.lower() if random_masking else title
        fig.text(.5, bounds.y1 + heading_offset, heading, ha='center', fontsize=22)
        fig.text(.02, (bounds.y0 + bounds.y1) / 2, title + ' (%)',
                 va='center', rotation='vertical', fontsize=17)
    fig.supxlabel('Mask size (%)', y=.045, fontsize=17)
    save(fig, 'accuracy_abstention_model_panels')


# Fixed model order -> fixed color + marker (marker shape is a second cue besides color).
LINE_COLORS = ('#2f6db5', '#e8862a', '#3a9e48', '#d43f3a', '#8a5cc2',
               '#8c5a3c', '#d662b0', '#1b9e9a', '#b59b00', '#222222')
LINE_MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h')


def plot_random_masking(summary, args):
    plot(summary, args, random_masking=True)
    if args.show_trends:
        plot(summary, args, random_masking=True, show_trends=True)


def read_summary(path, args):
    with path.open(newline='') as stream:
        summary = list(csv.DictReader(stream))
    for row in summary:
        row['bin'] = int(row['bin'])
        row['mean_masked_pct'] = float(row['mean_masked_pct'])
        row['plotted'] = row['plotted'].lower() in {'true', '1'}
        for metric in ('accuracy', 'abstention_rate'):
            for suffix in ('', '_low', '_high'):
                row[metric + suffix] = float(row[metric + suffix])
    if args.models:
        summary = [r for r in summary if r['model'] in args.models]
    return summary


def replot(directory, args):
    """Regenerate figures from saved summaries."""
    summary = read_summary(directory / 'binned_rates.csv', args)
    if not summary:
        raise SystemExit('No eligible saved summaries to plot')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(summary, args)
    progression = directory / PROGRESSION_CSV
    if progression.is_file():
        summary = read_summary(progression, args)
        if summary:
            write_random_mask_slopes(summary, args.output_dir)
            plot_random_masking(summary, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiments-root', type=Path, default=BENCHMARK_ROOT / 'experiments')
    parser.add_argument('--mask-root', type=Path, default=DATA/'data/ctrate_segmentations/final_masks')
    parser.add_argument('--mask-stats', type=Path, default=DATA/'data/ctrate_segmentations/final_mask_voxel_sums.csv')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output directory; existing analysis files are overwritten')
    parser.add_argument('--replot-from', type=Path,
                        help='Generate figures from saved rate CSVs without data recomputation')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--judge-model', default='gpt-6.1-sol')
    parser.add_argument('--judge-provider', default='openai-responses')
    parser.add_argument('--question-type', nargs='+')
    parser.add_argument('--masking', choices=('both', 'anatomy_masking', 'background_masking'), default='both')
    parser.add_argument('--bins', type=int, default=8)
    parser.add_argument('--bin-edges', nargs='+', type=float, help='Optional fixed edges, including 0 and 100')
    parser.add_argument('--min-count', type=int, default=10)
    parser.add_argument('--min-reports', type=int, default=3)
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--show-ci', action='store_true', help='Show bootstrap shading on line plots (intervals are always saved in CSVs)')
    parser.add_argument('--show-trends', action='store_true',
                        help='Also save random-mask figures annotated with Pearson r and the fitted slope')
    args = parser.parse_args()
    if args.replot_from:
        replot(args.replot_from, args)
        print(f'Wrote accuracy/abstention figures in {args.output_dir}')
        return
    if min(args.bins, args.min_count, args.min_reports) < 1 or args.bootstrap < 100:
        parser.error('Bins/count/report thresholds must be positive; bootstrap must be >=100')
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error('Output path exists and is not a directory')
    if not args.experiments_root.is_dir():
        parser.error('Experiments root does not exist')
    if args.output_dir.resolve().is_relative_to(args.experiments_root.resolve()) or args.output_dir.resolve().is_relative_to(args.mask_root.resolve()):
        parser.error('Output directory must be outside experiment and mask inputs')
    audit = Counter()
    main_rows = load_rows(args, audit)
    rows = observations(main_rows, MaskSizes(args), args, audit)
    if not rows:
        raise SystemExit('No eligible rows. Check judge settings and experiment files; no outputs written.')
    edges = assign_bins(rows, args)
    rng = np.random.default_rng(args.seed)
    summary = summarize(rows, args, rng)
    by_condition = summarize(rows, args, rng, paired=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'report_id', 'qa_id', 'question_type', 'subtype', 'anatomy', 'anatomies',
              'condition', 'masked_pct', 'bin', 'judge_label', 'accuracy', 'abstention_rate',
              '_evaluation_input', '_evaluation_index']
    write_csv(args.output_dir/'observations.csv', rows, fields)
    write_csv(args.output_dir/'binned_rates.csv', summary)
    write_csv(args.output_dir/'condition_binned_rates.csv', by_condition)
    plot(summary, args)
    progression_audit = Counter()
    masked_rows = load_rows(args, progression_audit, random_masking=True)
    progression = random_mask_progression(main_rows, masked_rows, progression_audit)
    rates = summarize(progression, args, np.random.default_rng(args.seed), paired=True)
    write_csv(args.output_dir / PROGRESSION_CSV, rates, fields=list(summary[0]))
    if rates:
        write_random_mask_slopes(rates, args.output_dir)
        plot_random_masking(rates, args)
        print(f"Wrote random-mask progression for {progression_audit['matched_qas']} model-QA pairs")
    else:
        print('No QAs had matching judgments at all five random-mask progression levels')
    report = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  audit=dict(audit), bin_edges_pct=edges.tolist(), n_observations=len(rows),
                  random_masking=dict(progression_audit),
                  model_condition_counts=dict(Counter(f"{r['model']}:{r['condition']}" for r in rows)),
                  interpretation='Descriptive association, not a causal size effect. Cohorts differ by model and condition. '
                  'Accuracy includes abstentions as non-correct. CIs resample reports. '
                  'Multi-organ unions other than bilateral lungs are excluded without cached union sizes. '
                  'Header dimensions give the full CT grid, including air outside the patient. '
                  'This is whole-volume masking, not necessarily the fraction of slices seen by a slice-based model.')
    (args.output_dir/'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Wrote {len(rows)} observations to {args.output_dir}")
    for model in sorted({r['model'] for r in rows}):
        print(model, dict(Counter(r['condition'] for r in rows if r['model'] == model)))
    if args.models:
        missing = sorted(set(args.models) - {r['model'] for r in rows})
        if missing:
            print('No eligible completed judgments for:', ', '.join(missing))


if __name__ == '__main__':
    main()
