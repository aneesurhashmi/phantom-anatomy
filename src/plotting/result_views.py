"""Static comparison figures for the two-header benchmark result CSVs.

Differences and reconstructed matched references use the rounded exported values.
No confidence intervals or cross-task averages are inferred from these CSVs.
"""
from dataclasses import replace
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

from src.bench.masked_vqa_models import model_input_type
from src.plotting.radar_style import (
    RESULT_RADAR_APPEARANCE, resolve_radar_style, configure_radar_axis, add_model_legend,
)

from src.results.table_conventions import (
    AVERAGE_LABEL, MODEL_LABELS, TASK_LABELS, EXCLUDED_MODELS, ordered_models, ordered_tasks,
    ordered_conditions, condition_label as _condition_label,
)

PALETTE = [
    '#0B5FA5', '#E07B00', '#0A9A6B', '#C8372D', '#8E5BB5', '#3BA6D8',
    '#B8860B', '#D45087', '#5A6B7B', '#7CB342', '#00897B', '#6D4C41',
]
METRIC_LABELS = {
    'accuracy': 'Accuracy (%)',
    'accuracy_answer': 'Accuracy among answered questions (%)',
    'abstention_rate': 'Abstention rate (%)',
}
CONTRALATERAL_TABLE = 'contralateral_masking_table'
TABLE_LABELS = {
    'no_mask_table': 'Clean', 'masking_table': 'Masking',
    'slice_shuffling_table': 'Slice shuffling',
    'full_image_perturbation_table': 'Full-image perturbation',
    'anatomy_vs_full_image_perturbation_table': 'Target-anatomy versus full-image perturbation',
    'isolated_anatomy_perturbation_table': 'Isolated anatomy perturbation',
    CONTRALATERAL_TABLE: 'Contralateral masking',
}
ANATOMY_ID_LABELS = {
    'anatomy_identification-missing': 'Missing Anatomy-ID',
    'anatomy_identification-present': 'Present Anatomy-ID',
}
REFERENCE_LABELS = {
    'masking_table': 'Clean', 'slice_shuffling_table': 'Clean',
    'full_image_perturbation_table': 'Clean',
    'anatomy_vs_full_image_perturbation_table': 'Same full-image perturbation',
    'isolated_anatomy_perturbation_table': 'Clean with background masking',
    'contralateral_masking': 'Clean',
    CONTRALATERAL_TABLE: 'Anatomy masking',
    'mask_expansion_10pct': 'Clean',
}
_NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'
_SCORE = re.compile(rf'^\s*({_NUMBER})(?:\s*\(\s*({_NUMBER}|—|--)\s*\))?\s*$')


def condition_label(condition):
    """Apply plot terminology to the benchmark's condition labels."""
    return _condition_label(condition).replace('No masking', 'Clean')


def _radar_condition_title(table, condition):
    if table == CONTRALATERAL_TABLE and condition == 'contralateral_masking':
        return TABLE_LABELS[table]
    if table != 'isolated_anatomy_perturbation_table':
        condition = condition.removeprefix('background_masking,')
    return condition_label(condition)


def _model_colors(models):
    roster = ordered_models(set(MODEL_LABELS) | set(models))
    return {model: PALETTE[i % len(PALETTE)] for i, model in enumerate(roster)}


def _slice_input_types(selected):
    if selected.table.iloc[0] != 'slice_shuffling_table' or not selected.condition.eq('slice_shuffling').all():
        return {}
    return {model: model_input_type(model) for model in selected.model.unique()}


def _input_type_label(model, input_types):
    label = MODEL_LABELS.get(model, model)
    input_type = input_types.get(model)
    return f'{label} ({input_type})' if input_type else label


def _input_type_line_style(model, input_types):
    return '--' if input_types.get(model) == '2D' else '-'


def _parse_cell(value):
    if pd.isna(value) or str(value).strip() in {'', '—', '--'}:
        return np.nan, np.nan
    match = _SCORE.fullmatch(str(value))
    if not match:
        raise ValueError(f'Unrecognized score cell: {value!r}')
    score = float(match[1])
    delta = float(match[2]) if match[2] not in {None, '—', '--'} else np.nan
    if not 0 <= score <= 100 or (np.isfinite(delta) and abs(delta) > 100):
        raise ValueError(f'Score or difference outside percentage range: {value!r}')
    return score, delta


def read_result_table(path):
    """Return one row per model, condition, task, and metric, including gaps."""
    path = Path(path)
    frame = pd.read_csv(path, header=[0, 1], keep_default_na=False)
    model_cols = [c for c in frame if c[0] == 'model']
    setting_cols = [c for c in frame if c[0] in {'masking', 'perturbation'}]
    if len(model_cols) != 1 or len(setting_cols) > 1 or frame.columns.has_duplicates:
        raise ValueError('Expected unique two-level columns with one model column.')
    model_col = model_cols[0]
    frame = frame.loc[~frame[model_col].str.strip().isin(EXCLUDED_MODELS | {AVERAGE_LABEL})]
    condition_col = setting_cols[0] if setting_cols else None
    default_condition = 'contralateral_masking' if path.stem == CONTRALATERAL_TABLE else 'no_mask'
    keys = [model_col] + ([condition_col] if condition_col else [])
    if frame.duplicated(subset=keys).any():
        raise ValueError('Duplicate model/condition rows.')
    rows = []
    for _, record in frame.iterrows():
        model = str(record[model_col]).strip()
        condition = str(record[condition_col]).strip() if condition_col else default_condition
        if not model or not condition:
            raise ValueError('Empty model or condition name.')
        for task, metric in frame.columns:
            if task == AVERAGE_LABEL or metric not in METRIC_LABELS:
                continue
            score, delta = _parse_cell(record[(task, metric)])
            rows.append(dict(table=path.stem, model=model, condition=condition,
                             task=task, metric=metric, score=score, delta=delta,
                             reference=score - delta if np.isfinite(delta) else np.nan))
    if not rows:
        raise ValueError(f'No score columns in {path}')
    return pd.DataFrame(rows)


def read_random_prediction_table(path):
    """Read matched accuracy differences for each baseline in a random prediction CSV."""
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    if frame.empty or 'Model' not in frame:
        raise ValueError(f'Expected a random baseline row in {path}.')
    baselines = [label.strip() for label in frame.iloc[0]['Model'].split('/')]
    baselines = ['Fully-random' if label == 'Basic random' else label for label in baselines]
    if not all(baselines) or len(set(baselines)) != len(baselines):
        raise ValueError(f'Expected unique random baseline labels in {path}.')

    tasks = [task for task in TASK_LABELS if task in frame]
    models = frame.iloc[1:].copy()
    models['Model'] = models['Model'].str.strip()
    models = models.loc[~models['Model'].isin(EXCLUDED_MODELS | {AVERAGE_LABEL})]
    if not tasks or models.empty or models['Model'].eq('').any() or models['Model'].duplicated().any():
        raise ValueError(f'Expected task columns and unique model rows in {path}.')

    rows = []
    for model, *cells in models[['Model', *tasks]].itertuples(index=False, name=None):
        for task, cell in zip(tasks, cells):
            values = [value.strip() for value in cell.split('/')]
            if len(values) != len(baselines):
                raise ValueError(f'Expected {len(baselines)} values for {model}, {task} in {path}.')
            for baseline, value in zip(baselines, values):
                delta = np.nan
                if value not in {'', '--', '—'}:
                    delta = float(value)
                    if not -100 <= delta <= 100:
                        raise ValueError(f'Difference outside percentage range for {model}, {task}: {value!r}')
                rows.append(dict(table='random_prediction', model=model, condition=baseline,
                                 task=task, metric='accuracy', delta=delta))
    return pd.DataFrame(rows)


def _select(data, metric, condition=None):
    selected = data.loc[data.metric.eq(metric) & ~data.model.isin(EXCLUDED_MODELS)].copy()
    if condition is not None:
        selected = selected.loc[selected.condition.eq(condition)]
    if selected.empty:
        raise ValueError('No rows for the requested metric/condition.')
    if selected.table.nunique() != 1:
        raise ValueError('Pass one result table at a time.')
    return selected


def _task_label(task):
    return TASK_LABELS.get(task, task.replace('_', ' ')).replace('\\\\', '\n')


def _condition_radar_tasks(group, condition):
    """Share task order, masking exclusions, and empty-axis handling across views."""
    omitted = ({'anatomy_identification-missing'} if condition.startswith('background_masking') else
               {'anatomy_identification-present'} if condition.startswith('anatomy_masking') else set())
    return [task for task in ordered_tasks(group.task.unique()) if task not in omitted
            and group.loc[group.task.eq(task), 'score'].notna().any()]


def _panels(count, ncols, width=4.6, height=4.8, figure=None, polar=False, gridspec_kw=None, axes=None):
    if axes is not None:
        axes = list(axes)
        if len(axes) != count:
            raise ValueError('Provide exactly one axes per panel.')
        return figure if figure is not None else axes[0].figure, axes
    ncols = min(max(1, int(ncols)), count)
    nrows = int(np.ceil(count / ncols))
    subplot_kw = {'projection': 'polar'} if polar else {}
    if figure is None:
        fig, grid = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows),
                                 subplot_kw=subplot_kw, gridspec_kw=gridspec_kw, squeeze=False, layout='constrained')
    else:
        fig = figure
        grid = fig.subplots(nrows, ncols, subplot_kw=subplot_kw, gridspec_kw=gridspec_kw, squeeze=False)
    axes = list(grid.flat)
    for ax in axes[count:]:
        ax.remove()
    return fig, axes[:count]


def save_figure(fig, directory, name, *, png_dpi=150, png_max_size=6000):
    """Export a vector PDF and a compressed PNG with bounded pixel dimensions.

    PNGs use at most png_dpi and png_max_size pixels on the longest side, including
    the tight bounding box and padding. Set png_max_size=0 to disable the cap.
    Font sizes and the original figure DPI are preserved. PDF text stays editable.
    """
    if not isinstance(png_dpi, (int, float)) or not np.isfinite(png_dpi) or png_dpi <= 0:
        raise ValueError('png_dpi must be positive and finite.')
    if not isinstance(png_max_size, int) or isinstance(png_max_size, bool) or png_max_size < 0:
        raise ValueError('png_max_size must be a nonnegative integer (0 disables the cap).')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f'{name}.pdf', directory / f'{name}.png']
    padding = .1
    original_dpi = fig.dpi
    with plt.rc_context({'pdf.fonttype': 42, 'pdf.compression': 9, 'svg.fonttype': 'none'}):
        fig.savefig(paths[0], dpi=300, bbox_inches='tight', pad_inches=padding, facecolor='white')
        try:
            effective_dpi = float(png_dpi)
            if png_max_size:
                # Probe at bounded resolution rather than allocating a huge canvas.
                probe_dpi = min(effective_dpi, png_max_size / max(fig.get_size_inches()))
                fig.set_dpi(probe_dpi)
                fig.canvas.draw()
                bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(padding)
                # Leave 1% for renderer rounding when the target DPI changes.
                effective_dpi = min(effective_dpi, .99 * png_max_size / max(bbox.width, bbox.height))
            fig.savefig(paths[1], dpi=effective_dpi, bbox_inches='tight', pad_inches=padding,
                        facecolor='white', pil_kwargs={'optimize': True, 'compress_level': 9})
        finally:
            fig.set_dpi(original_dpi)
    return paths


def _radial_panel_height(style, model_count):
    """Reserve one readable text line per model ring, plus polar decorations."""
    diameter = 2 * (2.6 + model_count + .15)
    task_height = 2 * style.label_size * 1.12
    decorations = 2 * (style.label_pad + 7 + task_height) + style.title_pad + style.title_size * 1.2
    # The font-scaled radial rings need spare vertical room for their repeated
    # model names and the task labels around the polar axes.
    ring_label_size = style.ring_label_size or style.tick_size
    return 1.25 * max(style.panel_height, (diameter * ring_label_size * 1.12 + decorations) / 72)


def plot_radial_changes(data, metric='accuracy', limit=100, ncols=2, *, figure=None, show_title=True,
                         radar_style=None, axes=None, colorbar_ax=None, task_labels=None):
    """One circular change map per condition: model rings × VQA task sectors.

    Conditions and each panel's tasks follow the absolute radars, including their
    masking exclusions. Colors encode signed differences from the table's matched
    reference; missing comparisons retain gray cells and unavailable model rings.
    All models and conditions share the observed min/max difference scale, with
    zero neutral. One-sided ranges include zero; all-zero data use +/-1 pp.
    limit is only a validation bound, not the radial color scale.
    Model labels have arcs on both sides in the matching radar series color.
    Ring area does not encode sample count or importance. radar_style shares
    typography and panel allocations with the radar figures.
    """
    style = resolve_radar_style(radar_style)
    if task_labels is None:
        task_labels = ANATOMY_ID_LABELS if style.tangent_task_labels else {}
    ring_label_size = style.ring_label_size or style.tick_size
    selected = _select(data, metric)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('limit must be positive and finite.')
    if selected.delta.abs().gt(limit + 1e-8).any():
        raise ValueError('Some differences exceed limit; widen the common scale.')
    if not selected.delta.notna().any():
        raise ValueError('No matched differences available for this table.')
    models = ordered_models(selected.model.unique())
    input_types = _slice_input_types(selected)
    # Read inward from the outside, starting with the 2D group.
    models.sort(key=lambda model: input_types.get(model) == '2D')
    separate_groups = {'2D', '3D'}.issubset(input_types.values())
    ring_gap = .65
    conditions = ordered_conditions(selected.condition.unique())
    colors = _model_colors(models)
    table = selected.table.iloc[0]
    differences = selected.loc[np.isfinite(selected.delta), 'delta']
    lower = min(float(differences.min()), 0.)
    upper = max(float(differences.max()), 0.)
    if lower == upper:
        lower, upper = -1., 1.
    if lower < 0 < upper:
        norm = TwoSlopeNorm(vmin=lower, vcenter=0, vmax=upper)
        cmap = plt.get_cmap('RdBu')
    else:
        # Keep one-sided changes on their signed half of the diverging palette.
        from matplotlib.colors import ListedColormap
        norm = Normalize(vmin=lower, vmax=upper)
        start, end = (0., .5) if upper == 0 else (.5, 1.)
        cmap = ListedColormap(plt.get_cmap('RdBu')(np.linspace(start, end, 256)))
    cmap = cmap.with_extremes(bad='#E4E8ED')
    opening = np.deg2rad(80)
    # Run each arc behind its label and leave clearance before either sector edge.
    leader_end = opening / 2 - np.deg2rad(5)
    leader_angles = np.linspace(-leader_end, leader_end, 65)
    half_opening_deg = np.rad2deg(opening / 2)
    inner = 2.6
    outer = inner + len(models) + ring_gap * separate_groups
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, panel_axes = _panels(
            len(conditions), ncols, width=style.panel_width, height=_radial_panel_height(style, outer - inner),
            figure=figure, polar=True, axes=axes,
            gridspec_kw={'hspace': style.row_gap, 'wspace': style.column_gap})
        if figure is None and axes is None and show_title:
            fig.set_figheight(fig.get_figheight() + .45)
        axes = {}
        for ax, condition in zip(panel_axes, conditions):
            axes[condition] = ax
            group = selected.loc[selected.condition.eq(condition)]
            tasks = (ordered_tasks(group.task.unique()) if table == 'random_prediction'
                     else _condition_radar_tasks(group, condition))
            if not tasks:
                raise ValueError(f'{condition} needs at least one task with scores for a radial map.')
            matrix = group.pivot(index='model', columns='task', values='delta').reindex(
                index=models, columns=tasks)
            sector = (2*np.pi - opening) / len(tasks)
            centers = opening/2 + sector*(np.arange(len(tasks)) + .5)
            ax.set_theta_offset(np.pi/2)
            ax.set_theta_direction(-1)
            ax.set_ylim(0, outer + .15)
            ax.grid(False)
            ax.spines['polar'].set_visible(False)
            ax.set_yticks([])
            ax.set_xticks(centers)
            panel_title = _radar_condition_title(table, condition)
            configure_radar_axis(
                ax, [task_labels.get(task, _task_label(task)) for task in tasks],
                radar_style=style, title=panel_title)
            ax.grid(False)
            ax.spines['polar'].set_visible(False)
            # Keep the entire stroke in the opening when the panel is resized.
            opening_clip = Wedge((.5, .5), .5, 90 - half_opening_deg, 90 + half_opening_deg,
                                 transform=ax.transAxes)
            for i, model in enumerate(models):
                ring_base = inner + i
                if separate_groups and input_types.get(model) == '2D':
                    ring_base += ring_gap
                for j, theta in enumerate(centers):
                    value = matrix.iloc[i, j]
                    color = cmap(norm(value)) if np.isfinite(value) else '#E4E8ED'
                    patch = ax.bar(theta, .94, width=sector*.985, bottom=ring_base,
                                   color=color, edgecolor='white', linewidth=.45, align='center')[0]
                    patch.set_gid(f'{model}|{condition}|{tasks[j]}|{value}')
                radius = ring_base + .47
                width = .19 * style.tick_size
                leader, = ax.plot(
                    leader_angles, np.full_like(leader_angles, radius), color=colors[model],
                    linewidth=width, solid_capstyle='round', zorder=3,
                    path_effects=[pe.Stroke(linewidth=width + .10 * style.tick_size,
                                            foreground='white'), pe.Normal()])
                leader.set_clip_path(opening_clip)
                leader.set_gid(f'model-ring-leader-{model}')
                ax.text(0, radius, _input_type_label(model, input_types), ha='center', va='center',
                        fontsize=ring_label_size, color=style.ring_label_color, zorder=4,
                        bbox=dict(facecolor=ax.get_facecolor(), edgecolor='none', pad=.1 * ring_label_size))
        from matplotlib.cm import ScalarMappable
        colorbar_options = ({'cax': colorbar_ax} if colorbar_ax is not None else
                            {'ax': list(axes.values()), 'location': 'right',
                             'fraction': .025, 'pad': .055, 'shrink': .65})
        reference = REFERENCE_LABELS.get(table, 'matched reference')
        metric_name = METRIC_LABELS[metric].removesuffix(' (%)')
        # Space tick labels evenly along the displayed scale, including its neutral point.
        ticks = norm.inverse(np.linspace(0., 1., 5))
        scale_label = ('Model − random (pp)' if table == 'random_prediction'
                       else f'{metric_name} change (pp)\nvs. {reference}')
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), **colorbar_options,
                           ticks=ticks, label=scale_label)
        bar.ax.tick_params(labelsize=style.tick_size)
        bar.ax.yaxis.label.set_size(style.label_size)
        if show_title:
            fig.suptitle(f'{TABLE_LABELS.get(table, table)} · '
                         f'{METRIC_LABELS[metric].replace(" (%)", "")} change (pp)',
                         fontsize=style.figure_title_size or style.title_size + 1.5, fontweight='bold')
    return fig, axes


def plot_grouped_change_bars(data, metric='accuracy', limit=100, ncols=2, group_by='model',
                             *, figure=None, show_legend=True, show_title=True):
    """Grouped changes; group_by='condition' puts perturbations on the y-axis.

    The other dimension becomes the bar series and legend. Missing series keep
    their slot; gray dashes mark missing comparisons, rather than zero-length bars.
    """
    selected = _select(data,metric)
    if group_by not in {'model','condition'}:
        raise ValueError("group_by must be 'model' or 'condition'.")
    if not np.isfinite(limit) or limit <= 0 or selected.delta.abs().gt(limit+1e-8).any():
        raise ValueError('Use a positive limit covering all differences.')
    tasks = [t for t in ordered_tasks(selected.task.unique())
             if selected.loc[selected.task.eq(t),'delta'].notna().any()]
    if not tasks:
        raise ValueError('No matched differences available.')
    models,conditions = ordered_models(selected.model.unique()),ordered_conditions(selected.condition.unique())
    input_types = _slice_input_types(selected)
    models.sort(key=lambda model: input_types.get(model) or '')
    by_condition = group_by=='condition'
    groups,series = (conditions,models) if by_condition else (models,conditions)
    series_key = 'model' if by_condition else 'condition'
    roster = ordered_models(set(MODEL_LABELS)|set(models)) if by_condition else conditions
    colors = {key:PALETTE[i%len(PALETTE)] for i,key in enumerate(roster)}
    labels = ([condition_label(c.removeprefix('background_masking,')) for c in groups]
              if by_condition else [_input_type_label(m, input_types) for m in groups])
    panel_height=max(4.,.36*len(groups)+1.2,.065*len(groups)*len(series)+1.2)
    fig,axes = _panels(len(tasks),ncols,width=5.5,height=panel_height,figure=figure)
    height = .78/len(series)
    for ax,task in zip(axes,tasks):
        values = selected.loc[selected.task.eq(task)].pivot(
            index=group_by,columns=series_key,values='delta').reindex(index=groups,columns=series)
        for i in range(len(groups)):
            if i%2==0:ax.axhspan(i-.48,i+.48,color='#F5F7F9',zorder=0)
        ax.axvline(0,color='#778292',lw=.9,zorder=1)
        for j,key in enumerate(series):
            positions = np.arange(len(groups))+(j-(len(series)-1)/2)*height
            numbers = values[key].to_numpy(float)
            valid = np.isfinite(numbers)
            ax.barh(positions[valid],numbers[valid],height=height*.9,
                    color=colors[key],edgecolor='white',lw=.2,zorder=2)
            # A short dash on the right marks an unavailable series/group slot.
            for y in positions[~valid]:
                ax.text(.98,y,'—',transform=ax.get_yaxis_transform(),ha='right',va='center',
                        color='#AAB2BC',fontsize=5)
        ax.set_yticks(range(len(groups)),labels,fontsize=8)
        ax.set_ylim(len(groups)-.6,-.6)
        ax.set_xlim(-limit,limit)
        ax.set_xlabel(f'{METRIC_LABELS[metric].replace(" (%)", "")} change (pp)',fontsize=9)
        ax.set_ylabel('Perturbation' if by_condition else 'Model',fontsize=9)
        ax.set_title(_task_label(task).replace('\n',' '),fontsize=11,fontweight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#E5E9EE',lw=.6)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=7)
    handles = [Line2D([],[],lw=6,color=colors[key],
                      label=_input_type_label(key, input_types) if by_condition else
                      condition_label(key.removeprefix('background_masking,'))) for key in series]
    if show_legend:
        fig.legend(handles=handles,loc='outside lower center',ncol=min(4,len(series)),frameon=False,fontsize=8,
                   title='Models' if by_condition else 'Conditions',title_fontsize=9)
    table=selected.table.iloc[0]
    if show_title:
        fig.suptitle(f'{TABLE_LABELS.get(table,table)} · {METRIC_LABELS[metric].replace(" (%)", "").lower()} changes\n'
                     f'Compared with {REFERENCE_LABELS.get(table,"matched reference").lower()}; '
                     'gray dashes = unavailable',fontsize=12,fontweight='bold')
    return fig,dict(zip(tasks,axes))


def plot_absolute_radars(data, metric='accuracy', ncols=2, *, fill=True, fill_alpha=.10,
                         highlight=None, figure=None, show_legend=True, show_title=True,
                         radar_style=None, axes=None, task_labels=None):
    """One absolute-score radar per condition, optionally in an existing subfigure.

    radar_style accepts RadarStyle or dictionary overrides for text sizes, title
    clearance, label padding, panel dimensions, subplot gaps, and legend columns.
    Panel dimensions apply to standalone figures; a SubFigure uses its allocation.
    """
    style = resolve_radar_style(radar_style)
    if task_labels is None:
        task_labels = ANATOMY_ID_LABELS if style.tangent_task_labels else {}
    selected = _select(data,metric)
    if not 0 <= fill_alpha <= 1:
        raise ValueError('fill_alpha must be between zero and one.')
    models = ordered_models(selected.model.unique())
    input_types = _slice_input_types(selected)
    models.sort(key=lambda model: input_types.get(model) or '')
    conditions = ordered_conditions(selected.condition.unique())
    colors = _model_colors(models)
    table = selected.table.iloc[0]
    markers = ['o','s','^','D','v','P','X','h','<','>','*','d']
    styles = {m:(color, markers[i % len(markers)]) for i, (m, color) in enumerate(colors.items())}
    highlight = set(highlight or [])
    if highlight-set(models):
        raise ValueError('Unknown highlighted models.')
    fig,axs = _panels(len(conditions),ncols,width=style.panel_width,height=style.panel_height,
                       figure=figure,polar=True,axes=axes,
                       gridspec_kw={'hspace':style.row_gap,'wspace':style.column_gap})
    if figure is None and axes is None:
        # Allow room for the figure heading and the shared model legend.
        extra = (.45 if show_title else 0) + (.25 * min(2, np.ceil(len(models) / style.legend_cols)) + .1 if show_legend else 0)
        fig.set_figheight(fig.get_figheight() + extra)
        if show_legend and style.legend_rows == 2:
            fig.get_layout_engine().set(h_pad=.12)
    axes = {}
    for ax,condition in zip(axs,conditions):
        axes[condition] = ax
        group = selected.loc[selected.condition.eq(condition)]
        tasks = _condition_radar_tasks(group, condition)
        if len(tasks)<3:
            raise ValueError(f'{condition} needs at least three tasks with scores for a radar.')
        matrix = group.pivot(index='model',columns='task',values='score').reindex(index=models,columns=tasks)
        angles = np.linspace(0,2*np.pi,len(tasks),endpoint=False)
        closed = np.r_[angles,angles[0]]
        ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1);ax.set_ylim(0,100)
        ax.set_xticks(angles)
        panel_title = _radar_condition_title(table, condition)
        configure_radar_axis(ax,[task_labels.get(t, _task_label(t)) for t in tasks],ticks=[25,50,75,100],
                             title=panel_title, radar_style=style)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        present = [m for m in models if matrix.loc[m].notna().any()]
        order = sorted(present,key=lambda m:(m in highlight,-matrix.loc[m].mean()))
        for m in order:
            values = matrix.loc[m].to_numpy(float)
            emphasized = not highlight or m in highlight
            if fill and np.isfinite(values).all():
                ax.fill(closed,np.r_[values,values[0]],color=styles[m][0],
                        alpha=fill_alpha if emphasized else fill_alpha*.2,lw=0,zorder=1)
            line, = ax.plot(closed,np.r_[values,values[0]],color=styles[m][0],lw=style.line_width,
                            linestyle=_input_type_line_style(m, input_types),
                            alpha=.9 if emphasized else .2,zorder=3)
            line.set_path_effects([pe.Stroke(linewidth=style.line_width+1.0,foreground='white',alpha=.5),pe.Normal()])
        for m in order:
            emphasized = not highlight or m in highlight
            ax.scatter(angles,matrix.loc[m].to_numpy(float),color=styles[m][0],marker=styles[m][1],
                       s=style.marker_size**2,edgecolors='white',lw=.5,alpha=1 if emphasized else .25,zorder=5)
    if show_title:
        fig.suptitle(f'{TABLE_LABELS.get(table, table)} · '
                     f'{METRIC_LABELS[metric]}',fontsize=style.figure_title_size or style.title_size + 1.5,fontweight='bold')
    if show_legend:
        handles = [Line2D([],[],color=styles[m][0],marker=styles[m][1],lw=1.4,
                          linestyle=_input_type_line_style(m, input_types),
                          label=_input_type_label(m, input_types)) for m in models]
        add_model_legend(fig, handles, radar_style=style)
    return fig,axes


def plot_clean_random_comparison(clean, random, *, limit=100, fill_alpha=.10, radar_style=None):
    """Place the clean accuracy radar and one matched change map per random baseline in a row."""
    style = resolve_radar_style(radar_style)
    font_scale = 1.45
    style = replace(style, label_size=style.label_size * font_scale,
                    tick_size=style.tick_size * font_scale,
                    title_size=style.title_size * font_scale,
                    legend_size=style.legend_size * 2.4,
                    panel_width=style.panel_width * 1.15,
                    ring_label_size=(style.ring_label_size or style.tick_size) * 1.75)
    count = random.condition.nunique() + 1
    # Keep the existing figure dimensions when enlarging the text and circles.
    height = _radial_panel_height(style, random.model.nunique()) + 1.4
    style = replace(style, label_size=style.label_size * 1.5,
                    tick_size=style.tick_size * 1.1, title_size=style.title_size * 1.45,
                    ring_label_size=style.ring_label_size * 1.07,
                    **RESULT_RADAR_APPEARANCE)
    widths = [1.4] * count + [.14]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig = plt.figure(figsize=(sum(widths) * style.panel_width, height), layout='constrained')
        grid = fig.add_gridspec(1, count + 1, width_ratios=widths,
                               wspace=style.column_gap)
        radar_ax = fig.add_subplot(grid[0, 0], projection='polar')
        radial_axes = [fig.add_subplot(grid[0, i], projection='polar') for i in range(1, count)]
        # Keep titles aligned when polar axes shrink to preserve their aspect ratio.
        for ax in [radar_ax, *radial_axes]:
            ax.set_anchor('N')
        colorbar_ax = fig.add_subplot(grid[0, -1], box_aspect=11)
        try:
            _, radars = plot_absolute_radars(
                clean, figure=fig, axes=[radar_ax], fill_alpha=fill_alpha, show_title=False,
                radar_style=style)
            radar_ax.title.set_text('Clean accuracy')
            _, changes = plot_radial_changes(
                random, limit=limit, figure=fig, axes=radial_axes, colorbar_ax=colorbar_ax,
                show_title=False, radar_style=style)
        except Exception:
            plt.close(fig)
            raise
    return fig, {'radars': radars, 'differences': changes}


def plot_radar_difference_versions(data, difference_view='bar', metric='accuracy', limit=100,
                                    radar_cols=2, difference_cols=2, fill=True, fill_alpha=.10,
                                    highlight=None, figsize=None, radar_style=None, radial_layout='auto',
                                    show_title=True):
    """Compose absolute radars with change bars or radial maps.

    Each plot family includes all conditions from one table. Bars group conditions on
    the y-axis and models by color. Radial maps match the radar panels by condition
    and use model rings and VQA task sectors, with one common diverging scale.
    Clean-only tables have no changes.
    radar_style shares the standalone radar typography/spacing controls. figsize
    determines the whole composition; radar_cols controls side-by-side radar grids.
    The radial version shares one grid so paired circle sizes and titles align.
    radial_layout='auto' gives perturbation tables two plot rows (radars above
    radial maps), with one condition per column. 'rows' applies this to any table;
    'columns' keeps radar and radial grids side by side. Legends use at most two rows.
    Set show_title=False to omit the title above the panel grid.
    """
    if difference_view not in {'bar','radial'}:
        raise ValueError("difference_view must be 'bar' or 'radial'.")
    if radial_layout not in {'auto', 'rows', 'columns'}:
        raise ValueError("radial_layout must be 'auto', 'rows', or 'columns'.")
    style = resolve_radar_style(radar_style)
    selected = _select(data,metric)
    if not selected.delta.notna().any():
        raise ValueError('No matched differences: use the standalone clean radar instead.')
    if not np.isfinite(limit) or limit<=0 or selected.delta.abs().gt(limit+1e-8).any():
        raise ValueError('Use a positive limit covering all differences.')
    if radar_cols<1 or difference_cols<1:
        raise ValueError('Panel column counts must be positive.')
    models = ordered_models(selected.model.unique())
    input_types = _slice_input_types(selected)
    models.sort(key=lambda model: input_types.get(model) or '')
    conditions = ordered_conditions(selected.condition.unique())
    tasks = [t for t in ordered_tasks(selected.task.unique())
             if selected.loc[selected.task.eq(t),'delta'].notna().any()]
    table = selected.table.iloc[0]
    perturbation_tables = {
        'full_image_perturbation_table', 'isolated_anatomy_perturbation_table', 'anatomy_vs_full_image_perturbation_table',
    }
    two_rows = (difference_view == 'radial' and
                (radial_layout == 'rows' or (radial_layout == 'auto' and table in perturbation_tables)))
    radar_rows = int(np.ceil(len(conditions)/int(radar_cols)))
    change_count = len(tasks) if difference_view == 'bar' else len(conditions)
    change_rows = int(np.ceil(change_count/int(difference_cols)))
    bar_height = max(3.5,.065*len(conditions)*len(models)+1.2)
    change_height = bar_height if difference_view=='bar' else _radial_panel_height(style, len(models))
    if figsize is None:
        height = max(radar_rows*style.panel_height, change_rows*change_height) + 1.4
        # Keep eleven ring labels readable in single-row radial compositions.
        if difference_view == 'radial':
            height = max(6.5, height)
        width = (style.panel_width * (min(int(radar_cols), len(conditions)) +
                                      min(int(difference_cols), len(conditions))) + .8
                 if difference_view == 'radial' else 21 * max(1, style.label_size / 10.5))
        if two_rows:
            width = style.panel_width * len(conditions) + .8
            height = 2 * _radial_panel_height(style, len(models)) + 1.4
        figsize = (width, height)
    with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'}):
        fig = plt.figure(figsize=figsize,layout='constrained')
        metric_heading = METRIC_LABELS[metric]
        score_heading = f'Radar · {metric_heading}'
        change_heading = f'Bars · Δ {metric_heading.replace(" (%)", "")} (pp)'
        heading_style = dict(
            fontsize=style.heading_size or style.title_size + 1, fontweight='bold', color='#253247',
            bbox=dict(boxstyle='round,pad=.30', facecolor='#F2F5F9',
                      edgecolor='#D4DDE7', linewidth=.65))
        if difference_view == 'radial':
            # A common GridSpec gives every polar axes the same physical space.
            # Separate subfigures let differing labels resize the two plot types.
            if two_rows:
                count = len(conditions)
                grid = fig.add_gridspec(
                    2, count + 1, width_ratios=[1] * count + [.18],
                    hspace=style.row_gap, wspace=style.column_gap)
                radar_axes = [fig.add_subplot(grid[0, i], projection='polar') for i in range(count)]
                radial_axes = [fig.add_subplot(grid[1, i], projection='polar') for i in range(count)]
                colorbar_ax = fig.add_subplot(grid[1, -1], box_aspect=18)
            else:
                left_cols = min(int(radar_cols), len(conditions))
                right_cols = min(int(difference_cols), len(conditions))
                rows = max(radar_rows, change_rows)
                grid = fig.add_gridspec(
                    rows, left_cols + right_cols + 2,
                    width_ratios=[1] * left_cols + [.08] + [1] * right_cols + [.18],
                    hspace=style.row_gap, wspace=style.column_gap)
                radar_axes = [fig.add_subplot(grid[i//left_cols, i%left_cols], projection='polar')
                              for i in range(len(conditions))]
                radial_axes = [fig.add_subplot(grid[i//right_cols, left_cols+1+i%right_cols], projection='polar')
                               for i in range(len(conditions))]
                divider = fig.add_subplot(grid[:, left_cols])
                divider.set_axis_off()
                line, = divider.plot([.5, .5], [0, 1], transform=divider.transAxes,
                                     color='#CBD5E1', lw=1, solid_capstyle='round')
                line.set_gid('comparison-divider')
                colorbar_ax = fig.add_subplot(grid[:, -1], box_aspect=18 * rows)
            _, radars = plot_absolute_radars(
                data, metric, ncols=radar_cols, fill=fill, fill_alpha=fill_alpha,
                highlight=highlight, figure=fig, axes=radar_axes, show_legend=False,
                show_title=False, radar_style=style)
            _, changes = plot_radial_changes(
                data, metric, limit, ncols=difference_cols, figure=fig, axes=radial_axes,
                colorbar_ax=colorbar_ax, show_title=False, radar_style=style)
        else:
            left, right = fig.subfigures(1, 2, width_ratios=[1, 1], wspace=.06)
            _, radars = plot_absolute_radars(
                data, metric, ncols=radar_cols, fill=fill, fill_alpha=fill_alpha,
                highlight=highlight, figure=left, show_legend=False, show_title=False,
                radar_style=style)
            _, changes = plot_grouped_change_bars(
                data, metric, limit, ncols=difference_cols, group_by='condition', figure=right,
                show_legend=False, show_title=False)
            for ax in changes.values():
                ax.title.set_fontsize(style.title_size)
                ax.tick_params(axis='x', labelsize=style.tick_size)
                ax.tick_params(axis='y', labelsize=style.label_size)
                ax.xaxis.label.set_size(style.label_size)
                ax.yaxis.label.set_size(style.label_size)
            left.suptitle(score_heading, **heading_style)
            right.suptitle(change_heading, **heading_style)
            line = Line2D([.5, .5], [.10, .93], transform=fig.transFigure,
                          color='#CBD5E1', lw=1, solid_capstyle='round')
            line.set_gid('comparison-divider')
            fig.add_artist(line)
        if style.tangent_task_labels:
            polar_axes = list(radars.values())
            if difference_view == 'radial':
                polar_axes.extend(changes.values())
            title_lines = max(ax.title.get_text().count('\n') + 1 for ax in polar_axes)
            title_height = title_lines * style.title_size * 1.18 / 72
            title_offset = ScaledTranslation(0, title_height, fig.dpi_scale_trans)
            for ax in polar_axes:
                ax.set_anchor('N')
                ax.title.set_verticalalignment('top')
                ax.title.set_transform(ax.title.get_transform() + title_offset)
        if show_title:
            fig.suptitle(TABLE_LABELS.get(table, table),
                         fontsize=style.figure_title_size or style.title_size + 1.5, fontweight='bold')
        colors = _model_colors(models)
        handles = [Line2D([], [], color=colors[m], lw=2,
                          linestyle=_input_type_line_style(m, input_types),
                          label=_input_type_label(m, input_types)) for m in models]
        add_model_legend(fig, handles, radar_style=style)
    return fig,{'radars':radars,'differences':changes}
