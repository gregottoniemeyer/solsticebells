#!/usr/bin/env python3

import datetime as dt
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/fontconfig")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


START_DATETIME = dt.datetime(2026, 12, 20)
SPAN_DAYS = 365.25
OUTPUT_PATH = Path("img") / "daylight_365.pdf"
LATITUDES = [60, 40, 20, 0, -20, -40, -60]


def fractional_day_of_year(moment: dt.datetime) -> float:
    year_start = dt.datetime(moment.year, 1, 1)
    return (moment - year_start).total_seconds() / 86400.0 + 1.0


def solar_declination(moment: dt.datetime) -> float:
    day = fractional_day_of_year(moment)
    return math.radians(23.44) * math.sin(2.0 * math.pi * (284.0 + day) / 365.25)


def day_length_hours(moment: dt.datetime, lat_deg: float, zenith_deg: float = 90.833) -> float:
    lat = math.radians(lat_deg)
    dec = solar_declination(moment)
    zenith = math.radians(zenith_deg)

    denom = math.cos(lat) * math.cos(dec)
    if abs(denom) < 1e-12:
        raise ValueError(f"Numerical instability at latitude {lat_deg}.")

    cos_omega = (math.cos(zenith) - math.sin(lat) * math.sin(dec)) / denom
    cos_omega = min(1.0, max(-1.0, cos_omega))
    omega = math.acos(cos_omega)
    return 24.0 * omega / math.pi


def linewidths_for(daylight_by_lat: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    diffs = {lat: np.abs(np.diff(daylight)) for lat, daylight in daylight_by_lat.items()}
    all_diffs = np.concatenate(list(diffs.values()))
    low = float(all_diffs.min())
    high = float(all_diffs.max())

    if math.isclose(low, high):
        return {lat: np.full_like(values, 3.0) for lat, values in diffs.items()}

    return {
        lat: 1.0 + 4.0 * (values - low) / (high - low)
        for lat, values in diffs.items()
    }


def draw_segmented_line(ax, dates, values, widths, color, label):
    for i, width in enumerate(widths):
        ax.plot(
            dates[i : i + 2],
            values[i : i + 2],
            color=color,
            linewidth=float(width),
            solid_capstyle="round",
            alpha=0.92,
        )

    ax.plot([], [], color=color, linewidth=3.0, solid_capstyle="round", label=label)


def main() -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sample_step_days = 0.25
    offsets = np.arange(0.0, SPAN_DAYS + sample_step_days, sample_step_days)
    offsets[-1] = SPAN_DAYS
    dates = [START_DATETIME + dt.timedelta(days=float(offset)) for offset in offsets]

    daylight_by_lat = {
        lat: np.array([day_length_hours(moment, lat) for moment in dates], dtype=float)
        for lat in LATITUDES
    }
    widths_by_lat = linewidths_for(daylight_by_lat)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.2)

    colors = {
        60: "#005f73",
        40: "#0a9396",
        20: "#94d2bd",
        0: "#444444",
        -20: "#ee9b00",
        -40: "#ca6702",
        -60: "#9b2226",
    }

    for lat in LATITUDES:
        draw_segmented_line(
            ax,
            dates,
            daylight_by_lat[lat],
            widths_by_lat[lat],
            colors[lat],
            f"{lat:+d} deg",
        )

    ax.set_title("Daylight Across 365.25 Days from 20 Dec 2026", pad=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Daylight hours")
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(0, 24)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))
    ax.yaxis.set_major_locator(plt.MultipleLocator(4))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(1))

    ax.grid(True, which="major", color="#cfcfcf", linewidth=0.6, alpha=0.7)
    ax.grid(True, which="minor", color="#e9e9e9", linewidth=0.35, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=len(LATITUDES),
        frameon=False,
        handlelength=2.4,
        columnspacing=1.3,
    )

    fig.savefig(OUTPUT_PATH)
    plt.close(fig)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(main())
