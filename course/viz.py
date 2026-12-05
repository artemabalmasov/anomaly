"""Shared plotting style for the course notebooks.

Categorical colours follow a fixed, colour-blind-checked order (blue, orange, aqua,
yellow, magenta, green, violet, red): normal data is always slot 1 (blue) and
planted anomalies are always slot 2 (orange), so colours mean the same thing in
every notebook. Sequential maps use a single blue ramp; diverging maps use
blue/orange around a grey midpoint.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NORMAL, ANOMALY = SERIES[0], SERIES[1]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced",
                                                     "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_bo", ["#1757ac", "#84b9f3", "#efefef", "#f7a77d", "#c4531b"])
SCORE = LinearSegmentedColormap.from_list("score", ["#f4f8fd", "#cce3fd", "#84b9f3", "#f7a77d", "#e0581c",
                                                    "#8f3010"])


def style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.bbox": "tight", "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "axes.grid": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5,
        "font.family": "DejaVu Sans", "image.cmap": "seq_blue",
    })
    for cmap in (SEQ, DIV, SCORE):
        if cmap.name not in plt.colormaps():
            plt.colormaps.register(cmap)


def score_map(ax, score_fn, X, y=None, title="", grid: int = 160, pad: float = 1.0, levels: int = 14):
    """Filled contour of an anomaly score over the 2-D plane, with the points on top."""
    lo, hi = X.min(0) - pad, X.max(0) + pad
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    zz = score_fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    cs = ax.contourf(xx, yy, zz, levels=levels, cmap=SCORE)
    yv = np.zeros(len(X), int) if y is None else np.asarray(y)
    ax.scatter(*X[yv == 0].T, s=6, c=NORMAL, edgecolors="white", linewidths=0.3, label="normal")
    if yv.any():
        ax.scatter(*X[yv == 1].T, s=16, c=ANOMALY, edgecolors="white", linewidths=0.5, label="anomaly")
    ax.set_title(title)
    ax.grid(False)
    return cs


def shade_windows(ax, windows, color=ANOMALY, alpha=0.15, label="labelled event"):
    for i, (a, b) in enumerate(windows):
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0, label=label if i == 0 else None)
