"""Shared typography and spacing for static benchmark radar and radial figures."""
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import math
from textwrap import fill

import matplotlib.patheffects as pe
from matplotlib.colors import is_color_like


@dataclass(frozen=True)
class RadarStyle:
    """Text/padding in points, panel allocations in inches, subplot gaps as ratios.

    title_pad is extra clearance above the task labels. Panel dimensions
    include room for labels; they describe the complete panel, not circle diameter.
    In an existing SubFigure its allocated space determines the final panel size.
    figure_title_size and heading_size optionally override title_size + 1.5/+1.
    """

    label_size: float = 9.5
    tick_size: float = 7.5
    title_size: float = 11.5
    figure_title_size: float | None = None
    heading_size: float | None = None
    label_pad: float = 12
    title_y: float = 1.0
    title_pad: float = 10
    title_wrap: int = 23
    line_width: float = 1.7
    marker_size: float = 4.8
    panel_width: float = 5.8
    panel_height: float = 3.9
    row_gap: float = .06
    column_gap: float = .08
    legend_size: float = 9
    legend_cols: int = 4
    legend_rows: int = 1
    web_color: str | None = None
    ring_label_size: float | None = None
    ring_label_color: str = '#253247'
    tangent_task_labels: bool = False


def resolve_radar_style(style=None):
    """Accept a RadarStyle instance or a sparse dictionary of overrides."""
    if style is None:
        result = RadarStyle()
    elif isinstance(style, RadarStyle):
        result = style
    elif isinstance(style, Mapping):
        unknown = set(style) - {field.name for field in fields(RadarStyle)}
        if unknown:
            raise ValueError(f'Unknown radar style settings: {sorted(unknown)}')
        result = RadarStyle(**style)
    else:
        raise TypeError('radar_style must be a RadarStyle or a dictionary.')

    nonnegative = {'label_pad', 'title_pad', 'row_gap', 'column_gap'}
    for field in fields(result):
        value = getattr(result, field.name)
        if field.name == 'tangent_task_labels':
            if not isinstance(value, bool):
                raise ValueError('tangent_task_labels must be a boolean.')
            continue
        if field.name in {'web_color', 'ring_label_color'}:
            if not (value is None and field.name == 'web_color') and not is_color_like(value):
                raise ValueError(f'{field.name} must be a Matplotlib color.')
            continue
        if value is None and field.name in {'figure_title_size', 'heading_size', 'ring_label_size'}:
            continue
        valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(value))
        if not valid or (value < 0 if field.name in nonnegative else value <= 0):
            bound = 'nonnegative' if field.name in nonnegative else 'positive'
            raise ValueError(f'{field.name} must be {bound} and finite.')
    if int(result.legend_cols) != result.legend_cols or int(result.title_wrap) != result.title_wrap:
        raise ValueError('legend_cols and title_wrap must be integers.')
    if result.legend_rows not in (1, 2):
        raise ValueError('legend_rows must be 1 or 2.')
    return result


def configure_radar_axis(ax, labels, *, title=None, ticks=None, radar_style=None):
    """Style an existing radar while preserving its points and radial limits.

    Labels align outward according to position around the circle. Titles reserve
    the tallest task label's height plus the requested extra clearance.
    """
    style = resolve_radar_style(radar_style)
    angles = ax.get_xticks()
    if len(labels) != len(angles):
        raise ValueError('Radar labels must match the angular tick positions.')
    if style.tangent_task_labels:
        labels = [fill(label.replace('\n', ' '), width=16, break_on_hyphens=False)
                  for label in labels]
    ax.set_xticks(angles, labels, fontsize=style.label_size, color='#253247')
    ax.tick_params(axis='x', pad=style.label_pad, length=0)
    offset, direction = ax.get_theta_offset(), ax.get_theta_direction()
    if style.tangent_task_labels:
        ax.tick_params(axis='x', labelrotation='auto')
        for angle, label in zip(angles, ax.get_xticklabels()):
            # Keep the edge closest to the circle fixed when the text wraps.
            upper_half = (offset + direction * angle) % math.tau <= math.pi
            label.set(ha='center', va='bottom' if upper_half else 'top',
                      multialignment='center', linespacing=1.0)
    else:
        for angle, label in zip(angles, ax.get_xticklabels()):
            x, y = math.cos(offset + direction * angle), math.sin(offset + direction * angle)
            label.set_horizontalalignment('left' if x > .15 else 'right' if x < -.15 else 'center')
            label.set_verticalalignment('bottom' if y > .15 else 'top' if y < -.15 else 'center')
            label.set_linespacing(1.12)
    if ticks is not None:
        ax.set_yticks(ticks)
    ax.tick_params(axis='y', labelsize=style.tick_size, colors='#7C8796', pad=2)
    ax.set_rlabel_position(22.5)
    for label in ax.get_yticklabels():
        label.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white', alpha=.9)])
    ax.set_facecolor('white')
    ax.set_axisbelow(True)
    ax.grid(False)
    web_scale = max(1, style.label_size / 24) if style.web_color else 1
    ax.yaxis.grid(True, color=style.web_color or '#DCE2E9', lw=.6 * web_scale)
    ax.xaxis.grid(True, color=style.web_color or '#E8ECF1', lw=.55 * web_scale)
    ax.spines['polar'].set_color(style.web_color or '#B6C1CE')
    ax.spines['polar'].set_linewidth(.9 * web_scale)
    if title:
        # Polar tick labels extend beyond the circle by an extra seven points.
        top_lines = max((str(label).count('\n') + 1 for label in labels), default=1)
        label_height = style.label_size * (1.06 if style.tangent_task_labels else top_lines * 1.12)
        title_offset = style.label_pad + 7 + label_height + style.title_pad
        ax.set_title(fill(title, width=int(style.title_wrap)), fontsize=style.title_size,
                     fontweight='bold', color='#253247', y=style.title_y, pad=title_offset)
    return style


def add_model_legend(fig, handles, *, radar_style=None, legend_cols=None):
    """Fit a shared legend in up to two rows, with an option to start at two."""
    style = resolve_radar_style(radar_style)
    handles = list(handles)
    if not handles:
        return None
    options = dict(handles=handles, loc='outside lower center', frameon=False,
                   fontsize=style.legend_size, columnspacing=1.5, handlelength=2.4,
                   labelcolor='#253247')
    requested = int(style.legend_cols if legend_cols is None else legend_cols)
    if style.legend_rows == 1:
        legend = fig.legend(ncol=len(handles), **options)
        width = legend.get_window_extent().width / fig.dpi
        if width <= fig.get_figwidth() - .4:
            return legend
        legend.remove()
        columns = min(len(handles), max(math.ceil(len(handles) / 2), requested))
    else:
        columns = math.ceil(len(handles) / 2)
    legend = fig.legend(ncol=columns, **options)
    width = legend.get_window_extent().width / fig.dpi
    if width > fig.get_figwidth() - .4:
        fig.set_figwidth(width + .4)
    return legend


# Export typography before table-specific increases; also shared by the notebook.
EXPORT_STYLE = RadarStyle(
    label_size=10.5, tick_size=8, title_size=12.5, legend_size=10,
    figure_title_size=14, heading_size=13.5,
    panel_width=6.2, panel_height=4.2,
)
RESULT_RADAR_APPEARANCE = {
    'web_color': '#748297',
    'ring_label_color': '#111827',
    'legend_rows': 2,
    'label_pad': 0,
    'tangent_task_labels': True,
}
TABLE_FONT_SCALES = {
    'full_image_perturbation_table': 8.0,
    'anatomy_vs_full_image_perturbation_table': 8.0,
    'isolated_anatomy_perturbation_table': 8.0,
    'masking_table': 2.88,
}


def table_radar_style(table, font_scale=1.0):
    """Scale the shared radar and radial style for the table's panel layout.

    Panel width grows more slowly than the text to keep the exported PDF page
    within TeX's dimension limit. Radial row heights reserve space for the
    complete model roster and its larger labels.
    """
    if not isinstance(font_scale, (int, float)) or not math.isfinite(font_scale) or font_scale <= 0:
        raise ValueError('font_scale must be positive and finite.')
    factor = TABLE_FONT_SCALES.get(table, 1.0) * font_scale
    font_fields = ('label_size', 'tick_size', 'title_size', 'legend_size',
                   'figure_title_size', 'heading_size')
    changes = {name: getattr(EXPORT_STYLE, name) * factor for name in font_fields}
    # Limit width growth: TeX cannot include PDF pages wider than \maxdimen.
    # Radial row heights provide the extra room needed for large ring labels.
    panel_factor = 1 + .85 * (factor - 1)
    changes.update(panel_width=EXPORT_STYLE.panel_width * panel_factor,
                   panel_height=EXPORT_STYLE.panel_height * panel_factor)
    if table != 'no_mask_table':
        # Compact exports can use a larger increase than the wide perturbation grids.
        compact = table not in TABLE_FONT_SCALES
        changes.update(RESULT_RADAR_APPEARANCE)
        changes.update(
            label_size=changes['label_size'] * (1.65 if compact else 1.15),
            ring_label_size=changes['tick_size'] * (1.4 if compact else 1.12),
            tick_size=changes['tick_size'] * (1.2 if compact else 1.1),
            title_size=changes['title_size'] * (1.8 if compact else 1.28),
            legend_size=changes['legend_size'] * (1.9 if compact else 1.35),
            figure_title_size=changes['figure_title_size'] * 1.15,
            heading_size=changes['heading_size'] * 1.15,
            line_width=EXPORT_STYLE.line_width * math.sqrt(factor),
            marker_size=EXPORT_STYLE.marker_size * math.sqrt(factor),
        )
        if compact:
            changes['panel_width'] *= 1.42
            changes['panel_height'] *= 1.5
    return replace(EXPORT_STYLE, **changes)
