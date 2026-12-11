"""Optional LaTeX cell shading; requires xcolor with the table option."""
import argparse
import math

DIFFERENCE_COLOR_CAPTION = (
    " Shading of all three metric cells is based only on the task's accuracy "
    "difference: green for increased accuracy, red for decreased accuracy. "
    "Tint strength is 1 percent per percentage point, capped at 50 percent. "
    "Zero or unavailable accuracy differences are unshaded."
)
ABSOLUTE_COLOR_CAPTION = (
    " Shading of all three metric cells is based only on absolute accuracy: "
    "above 50 percent is green, below 50 percent is red, and 50 percent is "
    "unshaded. Tint strength is the distance from 50 percent, capped at "
    "50 percent. Unavailable accuracy is unshaded."
)


def add_comparison_color_arguments(parser):
    parser.add_argument("--use-colors", action="store_true",
                        help="Shade LaTeX cells by accuracy (requires xcolor[table])")
    parser.add_argument(
        "--color-by-difference", action=argparse.BooleanOptionalAction, default=True,
        help="With --use-colors, shade by the matched accuracy difference (default). "
             "Use --no-color-by-difference to shade by absolute accuracy.",
    )


def comparison_color_caption(color_by_difference):
    return DIFFERENCE_COLOR_CAPTION if color_by_difference else ABSOLUTE_COLOR_CAPTION


def comparison_accuracy_delta(result, color_by_difference):
    return result["Δ accuracy (pp)"] if color_by_difference else result["accuracy (%)"] - 50


def color_prefix(value, change, metric, use_colors=False):
    if not use_colors or not math.isfinite(value) or not math.isfinite(change) or abs(change) < .05:
        return ""
    improvement = -change if metric == 'abstention_rate' else change
    color = 'green' if improvement > 0 else 'red'
    return rf'\cellcolor{{{color}!{min(50.0, abs(change)):.1f}!white}}'
