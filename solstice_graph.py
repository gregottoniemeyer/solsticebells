#!/usr/bin/env python3

import argparse
import datetime as dt
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np


def solar_declination(day_of_year: int) -> float:
    return math.radians(23.44) * math.sin(
        2 * math.pi * (284 + day_of_year) / 365.0
    )


def day_length_hours(date: dt.date, lat_deg: float, zenith_deg: float = 90.833) -> float:
    lat = math.radians(lat_deg)
    dec = solar_declination(date.timetuple().tm_yday)
    z = math.radians(zenith_deg)

    denom = math.cos(lat) * math.cos(dec)
    if abs(denom) < 1e-12:
        raise ValueError("Numerical instability at this latitude.")

    cos_omega = (math.cos(z) - math.sin(lat) * math.sin(dec)) / denom
    cos_omega = min(1.0, max(-1.0, cos_omega))
    omega = math.acos(cos_omega)

    return 24.0 * omega / math.pi


def daylight_change_minutes(
    latitude: float,
    start_date: dt.date = dt.date(2026, 12, 20),
) -> np.ndarray:
    dates = [start_date + dt.timedelta(days=i) for i in range(367)]
    daylight_minutes = np.array(
        [day_length_hours(date, latitude) * 60.0 for date in dates],
        dtype=np.float64,
    )
    return np.gradient(daylight_minutes)


def make_graph(output_path: str = "img/solstice_graph.png") -> str:
    latitudes = range(-60, 61, 20)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    changes = []

    for latitude in latitudes:
        change = daylight_change_minutes(latitude)
        changes.append(change)
        x = np.arange(len(change), dtype=np.float64)
        points = np.column_stack([x, change])
        segments = np.stack([points[:-1], points[1:]], axis=1)

        center_distance = np.abs((x[:-1] + 0.5) - (len(change) - 1) / 2.0)
        center_distance /= center_distance.max()

        if latitude > 0:
            grey = 0.8 * (1.0 - center_distance)
        elif latitude < 0:
            grey = 0.8 * center_distance
        else:
            grey = np.full_like(center_distance, 0.4)

        colors = np.column_stack([grey, grey, grey, np.ones_like(grey)])
        lines = LineCollection(
            segments,
            colors=colors,
            linewidths=3.0,
            capstyle="round",
            joinstyle="round",
        )
        ax.add_collection(lines)

    all_changes = np.concatenate(changes)
    y_padding = float(np.ptp(all_changes)) * 0.03
    ax.set_xlim(-2, 367)
    ax.set_ylim(float(all_changes.min()) - y_padding, float(all_changes.max()) + y_padding)
    ax.set_xlabel("Days from winter solstice")
    ax.set_ylabel("Daylight change (minutes/day)")
    ax.grid(True, alpha=0.25)
    ax.legend(
        [Line2D([0], [0], color="black", linewidth=1.2)],
        ["latitude traces"],
        frameon=False,
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(output)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)

    return str(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a bare solstice-to-solstice daylight-change graph."
    )
    parser.add_argument(
        "--output",
        default="img/solstice_graph.png",
        help="Output image path (default: img/solstice_graph.png)",
    )
    args = parser.parse_args()

    print(make_graph(args.output))


if __name__ == "__main__":
    main()
