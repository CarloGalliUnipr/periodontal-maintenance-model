"""Shared plotting style for make_figures_theory.py (figures of the J Theor Biol manuscript).

Text sizes: 8 pt for titles, axis labels and series names, 7 pt for legends, annotations and tick labels,
at the printed width of 190 mm (JTB double column). Panel letters are bold, 9 pt, outside the top-left corner.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# colours: one per entity across all figures
BLUE, ORANGE = "#2a78d6", "#d9541f"           # slowly adapting host (memory rate 0.01), instantly adapting host
GREY, INK, INK2, MUTED = "#7a7a7a", "#0b0b0b", "#4a4945", "#b5b3ad"
VIOLET, RED = "#6b5bd2", "#c8372d"             # set 122; damage / attachment-loss marks
SHADE_RED, SHADE_BLUE = "#fbe9e1", "#e8f0fb"    # context spans
# memory rates, long memory dark: navy -> blue -> teal -> green -> olive (ordered in lightness, >= 3:1 on white)
EPS_ORDER = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
EPS_COL = {0.001: "#0a2650", 0.003: "#163f7a", 0.01: BLUE, 0.03: "#13896a", 0.1: "#4f8a2a", 0.3: "#8a8a12"}
EPS_MK = {0.001: "D", 0.003: "s", 0.01: "o", 0.03: "^", 0.1: "v", 0.3: "P"}
ALPHA0 = "#4a4945"                              # no sensitization (alpha = 0)

W2 = 190 / 25.4                                  # JTB double-column width, inches
W1 = 90 / 25.4                                   # JTB single column
DAYS = 100 / 60                                  # illustrative time scale: one model unit = 1.67 days (T = 60 = 100 days)
MONTH = 30.44 / DAYS                             # model units per month

__all__ = ["BLUE", "ORANGE", "GREY", "INK", "INK2", "MUTED", "VIOLET", "RED", "SHADE_RED", "SHADE_BLUE", "EPS_ORDER",
           "EPS_COL", "EPS_MK", "ALPHA0", "W2", "W1", "DAYS", "MONTH", "setup", "panel", "save"]


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 4,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "savefig.dpi": 600, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": False})


def panel(ax, letter, title=None, dx=-0.16, dy=1.0):
    """Bold panel letter outside the axes' top-left corner; regular, left-aligned title."""
    if title:
        ax.set_title(title)
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def save(fig, out, name, src=None):
    """Vector PDF for submission and a 400-dpi PNG to view; one source-data CSV per panel group."""
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    png = os.path.join(out, f"{name}.png")
    fig.savefig(png, dpi=400)
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    for k, v in (src or {}).items():
        if v is not None:
            v.to_csv(os.path.join(sd, f"{name}_{k}.csv"), index=False)
    return png
