#!/usr/bin/env python3

import os
import math
import glob
import time
import random
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import sounddevice as sd


# ---------------------------------------------------
# Solar geometry
# ---------------------------------------------------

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


# ---------------------------------------------------
# Formatting
# ---------------------------------------------------

def fmt_time(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m:02d}:{s:05.2f}"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


# ---------------------------------------------------
# Bell schedule
# ---------------------------------------------------

def bell_schedule(
    latitude: float,
    duration: float = 120.0,
    bells: int = 24,
    start_date: dt.date = dt.date(2026, 12, 21),
    exponent: float = 1.0,
):
    """
    Distribute bells over `duration` seconds, inversely proportional to
    the rate of daylight change across the year.

    Equinox (high |rate|) => bells cluster (short intervals).
    Solstice (low |rate|) => bells spread (long intervals).

    `exponent` controls contrast:
        1.0 = linear (natural proportionality)
        >1  = accentuated (bigger ratio between slowest and fastest)
        <1  = compressed (more uniform)
    """

    if not (-80.0 <= latitude <= 80.0):
        raise ValueError("Latitude must be between -80 and +80.")
    if duration <= 0:
        raise ValueError("Duration must be > 0 seconds.")
    if bells < 2:
        raise ValueError("Need at least 2 bells.")

    end_date = start_date + dt.timedelta(days=365)
    daily_dates = pd.date_range(start_date, end_date, freq="D")
    n_days = len(daily_dates)

    daylight_minutes = np.array([
        day_length_hours(d.date(), latitude) * 60.0
        for d in daily_dates
    ], dtype=np.float64)

    derivative = np.gradient(daylight_minutes)
    magnitude = np.abs(derivative)

    # Apply exponent to accentuate contrast
    shaped = np.power(magnitude, exponent)

    # Build CDF of shaped curve
    cdf = np.zeros(n_days, dtype=np.float64)
    for i in range(1, n_days):
        cdf[i] = cdf[i - 1] + 0.5 * (shaped[i - 1] + shaped[i])
    cdf /= cdf[-1]

    quantiles = np.linspace(0.0, 1.0, bells)
    bell_day_indices = np.interp(quantiles, cdf, np.arange(n_days))
    bell_times = bell_day_indices / (n_days - 1) * duration

    sample_indices = np.round(bell_day_indices).astype(int)
    sample_indices = np.clip(sample_indices, 0, n_days - 1)
    sample_dates = daily_dates[sample_indices]
    sample_derivative = derivative[sample_indices]

    intervals = np.diff(bell_times)

    df = pd.DataFrame({
        "bell": np.arange(1, bells + 1),
        "sample_date": sample_dates.date,
        "rate_min_per_day": sample_derivative,
        "time_sec": bell_times,
    })
    df["interval_to_next_sec"] = list(intervals) + [np.nan]
    return df


# ---------------------------------------------------
# Plotting
# ---------------------------------------------------

def plot_bell_schedule(
    schedule_df: pd.DataFrame,
    latitude: float,
    duration: float,
    exponent: float,
    out_dir: str = "../img",
    start_date: dt.date = dt.date(2026, 12, 21),
):
    """
    Save a Matplotlib diagram of the bell schedule.

    The diagram shows the daily rate of daylight change across the solar year,
    with each bell marked at the date from which its timing was derived.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    end_date = start_date + dt.timedelta(days=365)
    daily_dates = pd.date_range(start_date, end_date, freq="D")

    daylight_minutes = np.array([
        day_length_hours(d.date(), latitude) * 60.0
        for d in daily_dates
    ], dtype=np.float64)

    derivative = np.gradient(daylight_minutes)
    magnitude = np.abs(derivative)
    shaped = np.power(magnitude, exponent)

    fig, ax1 = plt.subplots(figsize=(14, 7), dpi=150)

    ax1.plot(daily_dates, derivative, linewidth=2, label="Daylight change (min/day)")
    ax1.axhline(0, linewidth=1, alpha=0.4)

    bell_dates = pd.to_datetime(schedule_df["sample_date"])
    bell_rates = schedule_df["rate_min_per_day"].to_numpy(dtype=float)

    ax1.scatter(bell_dates, bell_rates, s=60, zorder=5, label="Bells")

    for _, row in schedule_df.iterrows():
        bell_date = pd.to_datetime(row["sample_date"])
        rate = float(row["rate_min_per_day"])
        bell_num = int(row["bell"])
        bell_time = fmt_time(float(row["time_sec"]))
        ax1.annotate(
            f"{bell_num}",
            xy=(bell_date, rate),
            xytext=(0, 8 if rate >= 0 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

    ax1.set_title(
        f"Bell Schedule from Daylight Change | latitude {latitude:.2f}°, "
        f"duration {duration:.0f}s, exponent {exponent:.2f}"
    )
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daylight change (minutes/day)")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(daily_dates, shaped, linewidth=1.5, alpha=0.35, linestyle="--", label="Weighted |change|")
    ax2.set_ylabel("Weighted absolute change")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.autofmt_xdate()
    fig.tight_layout()

    out_name = f"bell_schedule_lat{latitude:+06.2f}_dur{int(duration)}.png"
    out_path = out_dir / out_name
    fig.savefig(out_path)
    plt.close(fig)

    return out_path

# ---------------------------------------------------
# Audio helpers
# ---------------------------------------------------

def load_audio(path: str, target_sr: int | None = None):
    """
    Load an audio file as float32 numpy array.
    Returns (audio, sr), where audio shape is (frames, channels).
    """
    audio, sr = sf.read(path, always_2d=True, dtype="float32")

    if target_sr is not None and sr != target_sr:
        raise ValueError(
            f"Sample rate mismatch for {os.path.basename(path)}: "
            f"{sr} != {target_sr}. "
            "Please resample your library or add a resampler."
        )

    return audio, sr


def choose_bell_files(sound_dir: str, n: int):
    paths = sorted(glob.glob(os.path.join(sound_dir, "bell_*.aiff")))
    if not paths:
        raise FileNotFoundError(
            f"No files matching bell_*.aiff found in {os.path.abspath(sound_dir)}"
        )

    if len(paths) >= n:
        chosen = random.sample(paths, n)
    else:
        chosen = [random.choice(paths) for _ in range(n)]

    # Sort ascending by filename so lower bells play first
    chosen.sort(key=lambda p: os.path.basename(p))
    return chosen


def render_schedule_audio(schedule_df: pd.DataFrame, chosen_files: list[str], pad_tail_sec: float = 0.0):
    """
    Render the overlapping bell performance into a single master array.
    """
    if len(schedule_df) != len(chosen_files):
        raise ValueError("schedule_df and chosen_files must have the same length.")

    loaded = []
    sr = None
    max_channels = 0

    for path in chosen_files:
        audio, this_sr = load_audio(path, target_sr=sr)
        if sr is None:
            sr = this_sr
        max_channels = max(max_channels, audio.shape[1])
        loaded.append((path, audio))

    # Upmix mono -> stereo etc. if needed
    normalized_loaded = []
    max_end_frame = 0

    for (_, row), (path, audio) in zip(schedule_df.iterrows(), loaded):
        if audio.shape[1] < max_channels:
            audio = np.tile(audio, (1, max_channels))

        start_frame = int(round(float(row["time_sec"]) * sr))
        end_frame = start_frame + audio.shape[0]
        max_end_frame = max(max_end_frame, end_frame)
        normalized_loaded.append((path, audio, start_frame, end_frame))

    total_frames = max_end_frame + int(round(pad_tail_sec * sr))
    master = np.zeros((total_frames, max_channels), dtype=np.float32)

    for path, audio, start_frame, end_frame in normalized_loaded:
        master[start_frame:end_frame, :] += audio

    peak = float(np.max(np.abs(master))) if master.size else 0.0
    if peak > 0.999:
        master = master / (peak * 1.01)

    return master, sr, normalized_loaded


def write_render(render_audio: np.ndarray, sr: int, out_path: str):
    out_path = str(out_path)
    sf.write(out_path, render_audio, sr)
    return out_path


def play_render(render_audio: np.ndarray, sr: int):
    sd.play(render_audio, sr)
    sd.wait()


# ---------------------------------------------------
# Main
# ---------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate, render, and optionally play a Brighter Days bell score."
    )

    parser.add_argument(
        "--latitude",
        type=float,
        required=True,
        help="Latitude between -80 and +80"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=120.0,
        help="Total duration in seconds (default: 120)"
    )

    parser.add_argument(
        "--bells",
        type=int,
        default=24,
        help="Number of bells (default: 24)"
    )

    parser.add_argument(
        "--play",
        nargs="?",
        const=True,
        default=False,
        type=parse_bool,
        help="Render and play the output (examples: --play, --play True, --play False)"
    )

    parser.add_argument(
        "--sound-dir",
        default="../snd",
        help="Directory containing bell_*.aiff files (default: ../snd)"
    )

    parser.add_argument(
        "--out-dir",
        default="./renders",
        help="Directory for rendered wav files (default: ./renders)"
    )

    parser.add_argument(
        "--plot",
        nargs="?",
        const=True,
        default=False,
        type=parse_bool,
        help="Save a Matplotlib diagram of the bell schedule (examples: --plot, --plot True, --plot False)"
    )

    parser.add_argument(
        "--img-dir",
        default="../img",
        help="Directory for saved plot images (default: ../img)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible bell selection"
    )

    parser.add_argument(
        "--exponent",
        type=float,
        default=2.5,
        help="Contrast exponent: higher = more difference between solstice/equinox spacing (default: 2.5)"
    )

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    df = bell_schedule(
        latitude=args.latitude,
        duration=args.duration,
        bells=args.bells,
        exponent=args.exponent,
    )

    print()
    print(f"Latitude: {args.latitude:.3f}")
    print(f"Total Duration: {args.duration:.1f} sec")
    print(f"Bells: {args.bells}")
    print(f"Exponent: {args.exponent:.2f}")
    print()

    for _, row in df.iterrows():
        bell = int(row["bell"])
        t = float(row["time_sec"])
        rate = float(row["rate_min_per_day"])
        interval = row["interval_to_next_sec"]
        interval_str = f"{interval:.2f}s" if pd.notna(interval) else "—"
        print(
            f"Bell {bell:02d}   "
            f"{fmt_time(t)}   "
            f"rate={rate:+.3f} min/day   "
            f"next in {interval_str}"
        )

    if args.plot:
        plot_path = plot_bell_schedule(
            schedule_df=df,
            latitude=args.latitude,
            duration=args.duration,
            exponent=args.exponent,
            out_dir=args.img_dir,
        )
        print()
        print(f"Saved plot: {plot_path}")

    if args.play:
        sound_dir = os.path.abspath(args.sound_dir)
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        chosen_files = choose_bell_files(sound_dir, args.bells)

        print()
        print(f"Using sound library: {sound_dir}")
        print("Chosen bell files:")
        for i, path in enumerate(chosen_files, start=1):
            print(f"  Bell {i:02d} -> {os.path.basename(path)}")

        render_audio, sr, render_meta = render_schedule_audio(df, chosen_files)

        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"brighter_days_lat{args.latitude:+06.2f}_dur{int(args.duration)}_{timestamp}.wav"
        out_path = out_dir / out_name

        write_render(render_audio, sr, out_path)

        print()
        print("Rendered bell score:")
        for (_, row), (path, _, start_frame, end_frame) in zip(df.iterrows(), render_meta):
            bell = int(row["bell"])
            sched_t = float(row["time_sec"])
            end_t = end_frame / sr
            rate = float(row["rate_min_per_day"])
            print(
                f"PLAY  Bell {bell:02d}   "
                f"scheduled={fmt_time(sched_t)}   "
                f"ends={fmt_time(end_t)}   "
                f"rate={rate:+.3f} min/day   "
                f"file={os.path.basename(path)}"
            )

        total_render_dur = render_audio.shape[0] / sr
        print()
        print(f"Rendered file: {out_path}")
        print(f"Render duration: {fmt_time(total_render_dur)}")
        print("Starting playback...")
        play_render(render_audio, sr)
        print("Playback finished.")


if __name__ == "__main__":
    main()