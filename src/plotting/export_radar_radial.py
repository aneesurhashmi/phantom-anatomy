#!/usr/bin/env python3
"""Export accuracy radars with radial changes from the benchmark result CSVs.

Each comparison table produces one combined radar + radial figure. When
random_prediction.csv is available, the clean radar includes one radial map per
random baseline. Select contralateral_masking_table to refresh its combined
figure and standalone accuracy radar.
Exports are vector PDF and compressed PNG (up to 150 dpi and 6,000 pixels per side).
Perturbation figures use two plot rows, with radars above the matching radial maps.
"""
from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys

# Support both direct execution and python -m src.plotting.export_radar_radial.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.plotting.radar_style import EXPORT_STYLE, table_radar_style
from src.plotting.result_views import (
    CONTRALATERAL_TABLE,
    TABLE_LABELS,
    plot_absolute_radars,
    plot_clean_random_comparison,
    plot_radar_difference_versions,
    read_random_prediction_table,
    read_result_table,
    save_figure,
)

TABLE_NAMES = tuple(TABLE_LABELS)
DEFAULT_TABLES = tuple(name for name in TABLE_NAMES
                       if name not in {CONTRALATERAL_TABLE, 'anatomy_vs_full_image_perturbation_table'})
CONTRALATERAL_FIGURE_PREFIX = 'shared_cohort_intersection_all_experiments_contralateral_masking'

def export_tables(results_dir, output_dir=None, *, tables=DEFAULT_TABLES, ncols=2,
                  font_scale=1.0, fill_alpha=.07, limit=100, radial_layout='auto',
                  png_dpi=150, png_max_size=6000):
    """Save one accuracy figure per requested CSV and return the saved paths.

    results_dir is the directory containing the CSV files. By default, figures
    go in its sibling figures/ directory. font_scale applies an additional
    multiplier to the table-specific fonts; panel sizing adapts to the text.
    PNG output is capped independently of the figure dimensions and font sizes.
    Radial colors span the observed differences across all models and conditions
    in each table, keeping zero neutral. limit only validates the input range.
    """
    results_dir = Path(results_dir).expanduser().resolve()
    output_dir = (Path(output_dir).expanduser().resolve() if output_dir is not None
                  else results_dir.parent / 'figures')
    tables = tuple(dict.fromkeys(tables))
    if not tables or set(tables) - set(TABLE_NAMES):
        raise ValueError(f'Select one or more known tables: {", ".join(TABLE_NAMES)}')
    if not isinstance(ncols, int) or ncols < 1:
        raise ValueError('ncols must be a positive integer.')
    if not math.isfinite(font_scale) or font_scale <= 0:
        raise ValueError('font_scale must be positive and finite.')
    if not 0 <= fill_alpha <= 1:
        raise ValueError('fill_alpha must be between zero and one.')
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError('limit must be positive and finite.')
    if radial_layout not in {'auto', 'rows', 'columns'}:
        raise ValueError("radial_layout must be 'auto', 'rows', or 'columns'.")

    if not math.isfinite(png_dpi) or png_dpi <= 0:
        raise ValueError('png_dpi must be positive and finite.')
    if not isinstance(png_max_size, int) or isinstance(png_max_size, bool) or png_max_size < 0:
        raise ValueError('png_max_size must be a nonnegative integer (0 disables the cap).')

    paths = [results_dir / f'{name}.csv' for name in tables]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing result tables:\n' + '\n'.join(missing))
    # Read the complete input set before writing figures, so missing or malformed
    # CSVs are reported before an export batch starts.
    data_by_table = {path.stem: read_result_table(path) for path in paths}
    random_path = results_dir / 'random_prediction.csv'
    random = (read_random_prediction_table(random_path)
              if 'no_mask_table' in tables and random_path.is_file() else None)
    saved = []
    for name, data in data_by_table.items():
        style = table_radar_style(name, font_scale=font_scale)
        if name == 'no_mask_table':
            if random is None:
                fig, panels = plot_absolute_radars(
                    data, metric='accuracy', ncols=ncols, fill_alpha=fill_alpha,
                    radar_style=style, show_title=False)
            else:
                fig, panels = plot_clean_random_comparison(
                    data, random, limit=limit, fill_alpha=fill_alpha, radar_style=style)
            output_name = 'clean_accuracy_radar'
        else:
            fig, panels = plot_radar_difference_versions(
                data, difference_view='radial', metric='accuracy', limit=limit,
                radar_cols=ncols, difference_cols=ncols, fill_alpha=fill_alpha,
                radar_style=style, radial_layout=radial_layout, show_title=False)
            output_name = f'{name}_radar_radial'
            if name == CONTRALATERAL_TABLE:
                output_name = f'{CONTRALATERAL_FIGURE_PREFIX}_radar_radial'
        try:
            paths = save_figure(fig, output_dir, output_name,
                                png_dpi=png_dpi, png_max_size=png_max_size)
        finally:
            plt.close(fig)
            # Release large PNG rendering buffers before constructing the next figure.
            del fig, panels
            gc.collect()
        saved.extend(paths)
        for path in paths:
            print(f'Saved: {path}', flush=True)
        if name == CONTRALATERAL_TABLE:
            fig, panels = plot_absolute_radars(
                data, metric='accuracy', fill_alpha=fill_alpha, radar_style=style, show_title=False)
            try:
                paths = save_figure(fig, output_dir, f'{CONTRALATERAL_FIGURE_PREFIX}_accuracy_radar',
                                    png_dpi=png_dpi, png_max_size=png_max_size)
            finally:
                plt.close(fig)
                del fig, panels
            saved.extend(paths)
            for path in paths:
                print(f'Saved: {path}', flush=True)
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True,
                        help='Directory containing the result CSVs (e.g. .../shared_cohort/csv).')
    parser.add_argument('--output-dir', type=Path,
                        help='Figure directory (default: <results-dir>/../figures).')
    parser.add_argument('--tables', nargs='+', choices=TABLE_NAMES, default=DEFAULT_TABLES, metavar='TABLE',
                        help='Table names without .csv. Select contralateral or target-anatomy vs. full-image explicitly: '
                             + ', '.join(TABLE_NAMES))
    parser.add_argument('--ncols', type=int, default=2,
                        help='Columns in side-by-side grids and standalone radars (default: %(default)s).')
    parser.add_argument('--radial-layout', choices=('auto', 'rows', 'columns'), default='auto',
                        help='auto: perturbations in two rows; rows: all comparisons in two rows; '
                             'columns: side-by-side grids (default: auto).')
    parser.add_argument('--font-scale', type=float, default=1.0,
                        help='Additional multiplier for table-specific font sizes (default: %(default)s).')
    parser.add_argument('--fill-alpha', type=float, default=.07,
                        help='Radar fill opacity, from 0 to 1 (default: %(default)s).')
    parser.add_argument('--limit', type=float, default=100,
                        help='Validation bound for differences in pp; radial colors use the observed '
                             'range across all models and conditions (default: %(default)s).')
    parser.add_argument('--png-dpi', type=float, default=150,
                        help='Maximum PNG resolution in dpi (default: %(default)s).')
    parser.add_argument('--png-max-size', type=int, default=6000, metavar='PIXELS',
                        help='Maximum PNG width or height; 0 disables the cap (default: %(default)s).')
    args = parser.parse_args(argv)
    try:
        saved = export_tables(**vars(args))
    except (OSError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(f'Exported {len(saved) // 2} figures as PDF and PNG.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
