"""Figures for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, QUIET = "#191919", "#666666", "#e4e4e4", "#b9b9b9"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlepad": 12, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
})


def _save(fig, folder: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", facecolor="white")
    plt.close(fig)


def _thousands(ax) -> None:
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")


def daily_demand(df: pd.DataFrame, test_start: pd.Timestamp, folder: Path) -> None:
    daily = df["cnt"].resample("D").sum()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(daily, color=QUIET, lw=0.8, label="Daily rentals")
    ax.plot(daily.rolling(28, center=True).mean(), color=BLUE, lw=2, label="28-day average")
    ax.axvline(test_start, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("Test period", (test_start, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -4), textcoords="offset points", va="top", color=MUTED)
    ax.set(title="Rentals per day", ylim=(0, 10_000))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left")
    _thousands(ax)
    _save(fig, folder, "daily_demand")


def hourly_profile(df: pd.DataFrame, folder: Path) -> None:
    profile = df.groupby(["workingday", "hr"])["cnt"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(profile[1], color=BLUE, lw=2, label="Working day")
    ax.plot(profile[0], color=ORANGE, lw=2, label="Weekend or holiday")
    ax.set(title="Average rentals by hour of day", xlabel="Hour", ylim=(0, None),
           xticks=range(0, 24, 3))
    ax.legend(loc="upper left")
    _save(fig, folder, "hourly_profile")


def _barh(values: pd.Series, title: str, xlabel: str, fmt: str, folder: Path, name: str,
          highlight: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(values) + 1.3))
    colors = [BLUE if highlight in (None, k) else QUIET for k in values.index]
    ax.barh(values.index, values, height=0.55, color=colors)
    for i, value in enumerate(values):
        ax.annotate(format(value, fmt), (max(value, 0), i), xytext=(5, 0),
                    textcoords="offset points", va="center")
    ax.set(title=title, xlabel=xlabel, xlim=(min(0, values.min()), values.max() * 1.1))
    ax.grid(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelcolor=INK)
    _save(fig, folder, name)


def model_comparison(test_mae: pd.Series, selected: str, folder: Path) -> None:
    _barh(test_mae.sort_values(ascending=False), "Test error by model",
          "Mean absolute error, rentals per hour (lower is better)", ".1f",
          folder, "model_comparison", selected)


def importance(values: pd.Series, folder: Path) -> None:
    _barh(values.sort_values(), "What the model relies on",
          "Rise in mean absolute error when the group is shuffled, rentals per hour",
          ".1f", folder, "feature_importance")


def forecast_window(frame: pd.DataFrame, folder: Path, name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(frame.index, frame["low"], frame["high"], color=BLUE, alpha=0.15, lw=0,
                    label="90% interval")
    ax.plot(frame["pred"], color=BLUE, lw=2, label="Forecast, 24 h ahead")
    ax.plot(frame["cnt"], color=INK, lw=1.2, label="Actual")
    ax.set(title=title, ylabel="Rentals per hour", ylim=(0, None))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    _thousands(ax)
    _save(fig, folder, name)


def error_heatmap(frame: pd.DataFrame, folder: Path) -> None:
    error = (frame["pred"] - frame["cnt"]).abs()
    table = error.groupby([frame.index.day_of_week, frame.index.hour]).mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.3))
    mesh = ax.pcolormesh(table.columns, table.index, table, cmap=BLUES, vmin=0,
                         edgecolors="white", linewidth=1.5)
    ax.set(title="Mean absolute error by weekday and hour, test period", xlabel="Hour",
           xticks=range(0, 24, 3), yticks=range(7), yticklabels=DAYS)
    ax.invert_yaxis()
    ax.grid(False)
    bar = fig.colorbar(mesh, ax=ax, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("Rentals per hour")
    _save(fig, folder, "error_heatmap")
