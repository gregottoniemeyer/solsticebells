#!/usr/bin/env python3

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/fontconfig")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


OUTPUT_PATH = Path("img") / "semicircle.pdf"


def main() -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    theta = np.linspace(np.pi, 0.0, 720)
    x = np.cos(theta)
    y = np.sin(theta)

    points = np.column_stack([x, y])
    segments = np.stack([points[:-1], points[1:]], axis=1)

    midpoint_theta = 0.5 * (theta[:-1] + theta[1:])
    linewidths = 1.0 + 9.0 * np.sin(midpoint_theta)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    lines = LineCollection(
        segments,
        colors="black",
        linewidths=linewidths,
        capstyle="round",
        joinstyle="round",
    )
    ax.add_collection(lines)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUTPUT_PATH)
    plt.close(fig)

    return OUTPUT_PATH


if __name__ == "__main__":
    print(main())
