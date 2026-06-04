#!/usr/bin/env python3
"""
Ball-and-stick plots: F1 by reaction class for BEL-LLM vs EGAT
(vertical stick from 0 to F$_1$, filled marker at the top).

Four panels: applicability (binary plausibility), breaking bonds, forming bonds,
and atom-level localization — same numeric values as paper Tables
tab:single_step_class_app, tab:breaking_bonds_comparison, tab:forming_bonds_egat,
tab:atom_localization_egat.

Style aligned with aggregate_and_plot_transfer_results_minmax.py:
  agg backend, dpi=300, large sans-serif typography, bold axis labels.

Usage:
  python analysis/plot_bel_egat_f1_by_reaction_class.py
  python analysis/plot_bel_egat_f1_by_reaction_class.py -o figures/bel_egat_f1_four_panel.png

Writes both PNG and PDF: same stem as ``-o`` (extension ignored), e.g. ``out.png`` → ``out.png`` + ``out.pdf``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import hex2color, to_hex
from matplotlib.lines import Line2D
import numpy as np

plt.switch_backend("agg")

# --- Paper table values (F1 only) ------------------------------------------------

LABELS_7 = [
    "Oxidative addition",
    "Reductive elimination",
    "C–H activation",
    "β-atom elimination",
    "Migratory insertion",
    "Transmetalation",
    "Metathesis",
]

LABELS_10 = LABELS_7 + ["Agnostic-20", "Agnostic-50", "Agnostic-100"]

# Abbreviations (reaction-class key); x-axis shows these; glossary gives full names
ABBREV_7 = ["OA", "RE", "CH", "BXE", "MI", "TM", "MET"]
ABBREV_10 = ABBREV_7 + ["A20", "A50", "A100"]
assert len(LABELS_7) == len(ABBREV_7) and len(LABELS_10) == len(ABBREV_10)

# Applicability (binary plausibility F1)
APPLICABILITY_BEL = np.array([0.960, 0.948, 0.960, 0.928, 0.937, 0.862, 0.900])
APPLICABILITY_EGAT = np.array([0.936, 0.981, 0.841, 0.936, 0.924, 0.893, 0.902])

# Breaking bonds (direction-specific pair F1)
BREAKING_BEL = np.array(
    [0.858, 0.885, 0.863, 0.929, 0.929, 0.716, 0.833, 0.670, 0.749, 0.801]
)
BREAKING_EGAT = np.array(
    [0.635, 0.808, 0.653, 0.855, 0.810, 0.576, 0.648, 0.451, 0.508, 0.529]
)

# Forming bonds (direction-specific pair F1)
FORMING_BEL = np.array(
    [0.839, 0.784, 0.809, 0.925, 0.853, 0.710, 0.866, 0.498, 0.628, 0.706]
)
FORMING_EGAT = np.array(
    [0.312, 0.484, 0.301, 0.280, 0.433, 0.206, 0.377, 0.108, 0.116, 0.134]
)

# Atom-level localization F1
ATOM_BEL = np.array([0.917, 0.909, 0.869, 0.953, 0.926, 0.860, 0.876])
ATOM_EGAT = np.array([0.746, 0.822, 0.627, 0.882, 0.779, 0.738, 0.733])

# Same palette as aggregate_and_plot_transfer_results_minmax.SETTING_COLOR
SETTING_COLOR = {
    "1": "#2ecc71",
    "2_1shot": "#3498db",
    "2": "#e67e22",
    "2_10shot": "#9b59b6",
    "3_1shot": "#c0392b",
    "3": "#d4a017",
    "3_10shot": "#1abc9c",
}


def _mix_toward_white(hex_color: str, frac_white: float = 0.40) -> str:
    """Pastel tint: same hue family as minmax SETTING_COLOR, softer on the eye."""
    f = float(np.clip(frac_white, 0.0, 1.0))
    r, g, b = hex2color(hex_color)
    r = r * (1.0 - f) + f
    g = g * (1.0 - f) + f
    b = b * (1.0 - f) + f
    return to_hex((r, g, b))


# Softer variants of the minmax blue / orange used for 1-shot vs 5-shot there
MODEL_COLORS = {
    "BEL-LLM": _mix_toward_white(SETTING_COLOR["2_1shot"], 0.38),
    "EGAT": _mix_toward_white(SETTING_COLOR["2"], 0.38),
}

# Ball-and-stick: stick linewidth (points) == circle diameter (points) for Line2D "o"
BALL_DIAMETER_PT = 11.0
STICK_LW = BALL_DIAMETER_PT
BALL_MS = BALL_DIAMETER_PT
# Colored contour on white fill; ~2 pt reads clearly at 300 dpi
BALL_MEW = 2.0
# x offset between BEL and EGAT stick centers (7-class panels use a touch tighter pairs)
GROUP_HALF_SPACING = 0.11
GROUP_HALF_SPACING_SEVEN_CLASS = 0.088

# Glossary: between x-tick (20) and y-tick (24) label sizes
GLOSSARY_FONTSIZE = 22
# \quad only works inside math mode; use visible UTF-8 space between items
_G = "\u2003\u2003"  # two em spaces


def _reaction_class_glossary_lines() -> tuple[str, str]:
    """Two-line figure footer: abbrev — full name (ordered, publication-style)."""
    line1 = (
        r"$\mathbf{OA}$ — Oxidative addition" + _G
        + r"$\mathbf{RE}$ — Reductive elimination" + _G
        + r"$\mathbf{CH}$ — C–H activation" + _G
        + r"$\mathbf{BXE}$ — $\beta$-atom elimination" + _G
        + r"$\mathbf{MI}$ — Migratory insertion"
    )
    line2 = (
        r"$\mathbf{TM}$ — Transmetalation" + _G
        + r"$\mathbf{MET}$ — $\sigma$-metathesis" + _G
        + r"$\mathbf{A20}$ / $\mathbf{A50}$ / $\mathbf{A100}$ — Agnostic-20 / 50 / 100"
    )
    return line1, line2


def _setup_helvetica_bold_axes():
    """Prefer Helvetica; fall back to common TeX-free sans fonts."""
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = [
        "Helvetica",
        "Helvetica Neue",
        "Arial",
        "Nimbus Sans",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.labelweight"] = "bold"
    mpl.rcParams["axes.titleweight"] = "bold"


def _stick_ball(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    color: str,
    zbase: int = 2,
):
    """Vertical line from 0 to y with a filled circle at the top (ball-and-stick)."""
    y = np.clip(np.asarray(y, dtype=float), 0.0, None)
    ax.vlines(
        x,
        0.0,
        y,
        colors=color,
        linewidth=STICK_LW,
        alpha=1.0,
        zorder=zbase,
        capstyle="round",
    )
    ax.plot(
        x,
        y,
        "o",
        markersize=BALL_MS,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=BALL_MEW,
        clip_on=False,
        zorder=zbase + 1,
        linestyle="none",
    )


def _panel_ball_stick(
    ax: plt.Axes,
    labels: list[str],
    bel: np.ndarray,
    egat: np.ndarray,
    title: str,
    *,
    ylabel: str | None = None,
    group_half_spacing: float | None = None,
    x_margin: float = 0.48,
    x_tick_labels: list[str] | None = None,
):
    if len(labels) != len(bel) or len(labels) != len(egat):
        raise ValueError("labels and series lengths must match")
    if x_tick_labels is not None and len(x_tick_labels) != len(labels):
        raise ValueError("x_tick_labels must match labels length")
    gh = GROUP_HALF_SPACING if group_half_spacing is None else group_half_spacing
    x0 = np.arange(len(labels), dtype=float)
    x_bel = x0 - gh
    x_egat = x0 + gh

    _stick_ball(ax, x_bel, bel, color=MODEL_COLORS["BEL-LLM"])
    _stick_ball(ax, x_egat, egat, color=MODEL_COLORS["EGAT"])

    ax.set_title(title, fontsize=26, fontweight="bold", pad=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(x0[0] - x_margin, x0[-1] + x_margin)
    ax.set_xticks(x0)
    ax.tick_params(axis="y", labelsize=24, direction="in", width=1.2)
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
    ticks = x_tick_labels if x_tick_labels is not None else labels
    if x_tick_labels is not None:
        ax.tick_params(axis="x", labelsize=20, direction="out")
        ax.set_xticklabels(ticks, rotation=0, ha="center")
    else:
        ax.tick_params(axis="x", labelsize=18, direction="out")
        ax.set_xticklabels(ticks, rotation=42, ha="right")
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")
    ax.axhline(0.0, color="black", linewidth=0.8, zorder=1)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=28, fontweight="bold")


def _model_legend_handles() -> list[Line2D]:
    """Proxy artists for fig.legend (stick + ball)."""
    handles = []
    for name, color in MODEL_COLORS.items():
        h = Line2D(
            [0],
            [0],
            color=color,
            linestyle="-",
            linewidth=STICK_LW,
            marker="o",
            markersize=BALL_MS,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=BALL_MEW,
            label=name,
        )
        handles.append(h)
    return handles


def plot_four_panel(
    output_path: Path,
) -> None:
    _setup_helvetica_bold_axes()

    fig, axes = plt.subplots(2, 2, figsize=(18, 14), sharey=True)
    ax00, ax01, ax10, ax11 = axes.ravel()

    _panel_ball_stick(
        ax00,
        LABELS_7,
        APPLICABILITY_BEL,
        APPLICABILITY_EGAT,
        "Applicability (binary plausibility)",
        ylabel=r"F$_1$ score",
        group_half_spacing=GROUP_HALF_SPACING_SEVEN_CLASS,
        x_margin=0.44,
        x_tick_labels=ABBREV_7,
    )
    _panel_ball_stick(
        ax01,
        LABELS_10,
        BREAKING_BEL,
        BREAKING_EGAT,
        "Breaking bonds (pair-level)",
        x_tick_labels=ABBREV_10,
    )
    _panel_ball_stick(
        ax10,
        LABELS_10,
        FORMING_BEL,
        FORMING_EGAT,
        "Forming bonds (pair-level)",
        ylabel=r"F$_1$ score",
        x_tick_labels=ABBREV_10,
    )
    _panel_ball_stick(
        ax11,
        LABELS_7,
        ATOM_BEL,
        ATOM_EGAT,
        "Atom-level localization",
        group_half_spacing=GROUP_HALF_SPACING_SEVEN_CLASS,
        x_margin=0.44,
        x_tick_labels=ABBREV_7,
    )

    leg_font = font_manager.FontProperties(weight="bold", size=22)
    handles = _model_legend_handles()
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=2,
        frameon=False,
        prop=leg_font,
        columnspacing=2.0,
        handletextpad=0.6,
        handlelength=1.2,
        borderaxespad=0.0,
    )

    # fig.supxlabel("Reaction class (abbreviations)", fontsize=28, fontweight="bold", y=0.065)
    # fig.supxlabel("Reaction class", fontsize=28, fontweight="bold", y=0.02)
    fig.align_ylabels([ax00, ax10])
    # Reserve vertical space so the external legend is not clipped
    fig.tight_layout(rect=(0.02, 0.04, 1.0, 0.94))
    # g1, g2 = _reaction_class_glossary_lines()
    # fig.text(
    #     0.5,
    #     0.034,
    #     g1,
    #     ha="center",
    #     va="bottom",
    #     fontsize=GLOSSARY_FONTSIZE,
    #     color="0.15",
    # )
    # fig.text(
    #     0.5,
    #     0.012,
    #     g2,
    #     ha="center",
    #     va="bottom",
    #     fontsize=GLOSSARY_FONTSIZE,
    #     color="0.15",
    # )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = output_path.with_suffix("")
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")
    fig.savefig(str(png_path), dpi=300, bbox_inches="tight")
    fig.savefig(str(pdf_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BEL-LLM vs EGAT F1 by reaction class (four panels).")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "bel_egat_f1_by_reaction_class.png",
        help="Output base path; writes <stem>.png and <stem>.pdf (suffix ignored)",
    )
    args = parser.parse_args()
    plot_four_panel(args.output)


if __name__ == "__main__":
    main()
