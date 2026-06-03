#!/usr/bin/env python3

import argparse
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
import matplotlib.ticker as mticker
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np


UTC = dt.timezone.utc
START_DATETIME = dt.datetime(2026, 12, 21, 20, 50, tzinfo=UTC)
END_DATETIME = dt.datetime(2027, 12, 22, 2, 42, tzinfo=UTC)
PLOT_START_DATETIME = START_DATETIME - dt.timedelta(days=1)
PLOT_END_DATETIME = END_DATETIME + dt.timedelta(days=1)
SEASON_TICKS = [
    START_DATETIME,
    dt.datetime(2027, 3, 20, 20, 24, tzinfo=UTC),
    dt.datetime(2027, 6, 21, 14, 10, tzinfo=UTC),
    dt.datetime(2027, 9, 23, 6, 1, tzinfo=UTC),
    END_DATETIME,
]
LATITUDES = list(range(-60, 61, 20))


def fractional_day_of_year(moment: dt.datetime) -> float:
    year_start = dt.datetime(moment.year, 1, 1, tzinfo=UTC)
    return (moment - year_start).total_seconds() / 86400.0 + 1.0


def solar_declination(day_of_year: float) -> float:
    return math.radians(23.44) * math.sin(
        2 * math.pi * (284 + day_of_year) / 365.0
    )


def day_length_hours(moment: dt.datetime, lat_deg: float, zenith_deg: float = 90.833) -> float:
    lat = math.radians(lat_deg)
    dec = solar_declination(fractional_day_of_year(moment))
    z = math.radians(zenith_deg)

    denom = math.cos(lat) * math.cos(dec)
    if abs(denom) < 1e-12:
        raise ValueError("Numerical instability at this latitude.")

    cos_omega = (math.cos(z) - math.sin(lat) * math.sin(dec)) / denom
    cos_omega = min(1.0, max(-1.0, cos_omega))
    omega = math.acos(cos_omega)

    return 24.0 * omega / math.pi


def daylight_series(
    latitude: float,
    start_datetime: dt.datetime = PLOT_START_DATETIME,
    end_datetime: dt.datetime = PLOT_END_DATETIME,
) -> tuple[list[dt.datetime], np.ndarray, np.ndarray]:
    total_days = (end_datetime - start_datetime).total_seconds() / 86400.0
    offsets = np.arange(0.0, total_days, 1.0)
    day_offsets = np.append(offsets, total_days)
    dates = [start_datetime + dt.timedelta(days=float(offset)) for offset in offsets]
    dates.append(end_datetime)
    daylight_hours = np.array(
        [day_length_hours(moment, latitude) for moment in dates],
        dtype=np.float64,
    )
    daylight_change = np.gradient(daylight_hours * 60.0, day_offsets)
    return dates, daylight_hours, daylight_change


def linewidths_for(daylight_by_lat: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    segment_daylight = {
        lat: 0.5 * (daylight[:-1] + daylight[1:])
        for lat, daylight in daylight_by_lat.items()
    }
    all_daylight = np.concatenate(list(segment_daylight.values()))
    low = float(all_daylight.min())
    high = float(all_daylight.max())

    if math.isclose(low, high):
        return {
            lat: np.full_like(values, 3.0)
            for lat, values in segment_daylight.items()
        }

    return {
        lat: 1.0 + 9.0 * (values - low) / (high - low)
        for lat, values in segment_daylight.items()
    }


def make_graph(output_path: str = "img/daylight_365.pdf") -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    changes = []
    daylight_by_lat = {}
    series_by_lat = {}

    for latitude in LATITUDES:
        dates, daylight_hours, change = daylight_series(latitude)
        daylight_by_lat[latitude] = daylight_hours
        series_by_lat[latitude] = (dates, change)
        changes.append(change)

    widths_by_lat = linewidths_for(daylight_by_lat)

    for latitude in LATITUDES:
        dates, change = series_by_lat[latitude]
        x = mdates.date2num(dates)
        points = np.column_stack([x, change])
        segments = np.stack([points[:-1], points[1:]], axis=1)

        lines = LineCollection(
            segments,
            colors="black",
            linewidths=widths_by_lat[latitude],
            capstyle="round",
            joinstyle="round",
        )
        ax.add_collection(lines)

    all_changes = np.concatenate(changes)
    y_padding = float(np.ptp(all_changes)) * 0.03
    ax.set_xlim(PLOT_START_DATETIME, PLOT_END_DATETIME)
    ax.set_ylim(float(all_changes.min()) - y_padding, float(all_changes.max()) + y_padding)
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Daylight change (minutes/day)")

    ax.set_xticks(SEASON_TICKS)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d", tz=UTC))
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax.grid(True, which="major", color="#cfcfcf", linewidth=0.6, alpha=0.7)
    ax.grid(True, which="minor", color="#e9e9e9", linewidth=0.35, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        [Line2D([0], [0], color="black", linewidth=3.0, solid_capstyle="round")],
        ["latitude traces"],
        frameon=False,
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)

    return str(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a bare solstice-to-solstice daylight-change graph."
    )
    parser.add_argument(
        "--output",
        default="img/daylight_365.pdf",
        help="Output PDF path (default: img/daylight_365.pdf)",
    )
    args = parser.parse_args()

    print(make_graph(args.output))


if __name__ == "__main__":
    main()
