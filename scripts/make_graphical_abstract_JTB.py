"""Graphical abstract for "Slow sensitization could spare a healthy periodontal site but harm a healing one"
(J Theor Biol submission).

Usage: python -I make_graphical_abstract_JTB.py DATA_DIR [OUT.tiff]

DATA_DIR is the folder written by prepare_figure_data.py (it reads e32 and e25). Writes a 13 cm wide (5.12 in) LZW TIFF
at 600 dpi.

Left: the model as a loop. Right: a schematic history of one site (never inflamed, periodontitis, therapy, recovery under
plaque control); the sensitization curves of the slowly and instantly adapting hosts are illustrative, not simulation
output. The band gives the plaque tolerated by the slow host (eps = 0.01) relative to the instant host, as in the
Abstract: never inflamed, median asymptotic damage margin over 240 sets (Experiment 32C, r = 1); after therapy, median
finite-horizon margin (D > 0.01 within 100 recalls) in the fixed cohort of 200 sets maintained at every entry time, at
immediate entry and after 12 months (Experiment 25A, threshold law, A5_summary.csv; identical to Experiment 24D).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import glob
DATA = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "graphical_abstract_JTB.tiff"
BLUE, ORANGE, INK, GREY, LOSS, LIGHT = "#1F5FA8", "#C8601A", "#222222", "#6B6B6B", "#8E3B8E", "#F2F2F2"
BIG, SMALL = 7.5, 6.5
plt.rcParams.update({"font.size": SMALL, "pdf.fonttype": 42, "ps.fonttype": 42})
find = lambda exp, name: sorted(glob.glob(os.path.join(DATA, exp, "**", name), recursive=True))[0]

# never inflamed: Experiment 32C, slow (eps 0.01) / instant asymptotic damage threshold, r = 1, median over 240 sets
C = pd.read_csv(find("e32", "C_memory_duration.csv"))
d = C[(C.start == "never") & (C.r == 1.0)]
r_never = float((d[d.host == "eps0.01"].set_index("set_id").damage_asym / d[d.host == "instant"].set_index("set_id").damage_asym).dropna().median())
# after therapy: Experiment 25A, threshold law, fixed cohort of 200 sets, finite-horizon margin
A5 = pd.read_csv(find("e25", "A5_summary.csv")).set_index(["law", "start"])
r0, r12 = A5.loc[("threshold", "0 months"), "cohort_median"], A5.loc[("threshold", "12 months"), "cohort_median"]
pct = lambda r: f"{100 * (r - 1):+.0f}%".replace("-", "\u2212")
print("never inflamed", round(r_never, 3), "| entry after therapy", round(r0, 3), "| after 12 months", round(r12, 3))

fig = plt.figure(figsize=(5.12, 2.0))

# ================= left: the model
ax = fig.add_axes([0.0, 0.0, 0.37, 1.0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.02, 0.97, "The model", fontsize=BIG, va="top", fontweight="bold")

def node(x, y, s, c=INK, w=0.40):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.055), w, 0.11, boxstyle="round,pad=0.01,rounding_size=0.04",
                                fc="white", ec=c, lw=0.8))
    ax.text(x, y, s, ha="center", va="center", fontsize=SMALL, color=c)

def arr(p, q, c=INK, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=c, lw=0.8, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

t = np.linspace(0, 1, 300); T = 1 / 3
ax.plot(0.03 + 0.30 * t, 0.80 + 0.08 * (1 - np.exp(-3 * (t % T) / T)), color=GREY, lw=0.9)
ax.text(0.02, 0.765, "plaque, removed\nat each recall", ha="left", va="top", fontsize=SMALL, color=GREY)
node(0.60, 0.83, "inflammation", w=0.40)
node(0.20, 0.47, "microbes", w=0.30)
node(0.79, 0.47, "sensitization", c=BLUE, w=0.36)
node(0.37, 0.12, "attachment loss", c=LOSS, w=0.44)
arr((0.34, 0.84), (0.385, 0.84))
arr((0.25, 0.525), (0.44, 0.77)); arr((0.48, 0.77), (0.29, 0.525))
arr((0.68, 0.77), (0.77, 0.525), c=BLUE)
arr((0.92, 0.525), (0.81, 0.88), c=BLUE, ls=(0, (2, 1.5)), rad=0.45)
ax.text(0.79, 0.385, "lowers threshold,\nslowly", fontsize=SMALL, color=BLUE, ha="center", va="top")
arr((0.56, 0.77), (0.42, 0.175), c=LOSS)
arr((0.20, 0.175), (0.20, 0.415), c=LOSS)

# ================= right: one site's history
ax = fig.add_axes([0.42, 0.0, 0.575, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.text(0.0, 9.5, "Does slow sensitization protect? It depends on history", fontsize=BIG, va="top", fontweight="bold")
# phases
x_dis0, x_th = 2.2, 4.4
for x0, x1, lab in ((0, x_dis0, "never\ninflamed"), (x_dis0, x_th, "periodontitis"), (x_th, 10, "after therapy, under plaque control")):
    ax.add_patch(Rectangle((x0, 4.0), x1 - x0, 4.3, fc=LIGHT if lab == "periodontitis" else "white", ec="none"))
    ax.text((x0 + x1) / 2, 7.95, lab, ha="center", va="top", fontsize=SMALL, color=GREY)
ax.plot([x_th, x_th], [4.0, 8.3], color=INK, lw=0.8)
ax.plot([0, 10], [4.0, 4.0], color=GREY, lw=0.6)
# illustrative sensitization curves
x = np.linspace(0, 10, 600)
up = 1 - np.exp(-(x - x_dis0) / 0.5)
slow = np.where(x < x_dis0, 0.08, np.where(x < x_th, 0.08 + 0.82 * up, 0.08 + 0.82 * (1 - np.exp(-(x_th - x_dis0) / 0.5)) * np.exp(-(x - x_th) / 1.6)))
inst = np.where((x >= x_dis0) & (x < x_th), 0.90, 0.08)
yb, ys = 4.25, 2.5
ax.plot(x, yb + ys * inst, color=ORANGE, lw=1.0, ls=(0, (3, 1.5)))
ax.plot(x, yb + ys * slow, color=BLUE, lw=1.4)
ax.text(6.4, yb + ys * 0.80, "slow host: sensitization\nfades over months", color=BLUE, fontsize=SMALL, va="center")
ax.text(1.1, yb + ys * 0.08 + 0.25, "instant host", color=ORANGE, fontsize=SMALL, ha="center", va="bottom")
# verdict band: plaque tolerated by the slow host relative to the instant host
y0, h = 1.75, 1.45
x_cross = x_th + 1.75
ax.add_patch(Rectangle((0, y0), x_dis0, h, fc=BLUE, alpha=0.18, ec="none"))
ax.add_patch(Rectangle((x_th, y0), x_cross - x_th, h, fc=LOSS, alpha=0.18, ec="none"))
ax.add_patch(Rectangle((x_cross, y0), 10 - x_cross, h, fc=BLUE, alpha=0.18, ec="none"))
ax.text(x_dis0 / 2, y0 + h / 2, f"protected\n{pct(r_never)} plaque", ha="center", va="center", fontsize=SMALL, color=BLUE)
ax.text((x_th + x_cross) / 2, y0 + h / 2, f"more\nvulnerable\n{pct(r0)}", ha="center", va="center", fontsize=SMALL, color=LOSS)
ax.text((x_cross + 10) / 2, y0 + h / 2, f"protected again\n{pct(r12)} after a year", ha="center", va="center", fontsize=SMALL, color=BLUE)
ax.text(0.0, y0 - 0.25, "Plaque tolerated by the slow host, relative to the instant host", fontsize=SMALL, color=GREY, va="top")
ax.text(0.0, 0.85, "Attachment can still be lost while a site recovers.", fontsize=SMALL, color=LOSS, va="top")

fig.savefig(OUT, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
print("written", OUT)
