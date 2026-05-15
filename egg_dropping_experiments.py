#!/usr/bin/env python3
"""Experimental script for the Egg Drop Problem.

The default run produces:
1. Small-scale correctness tables.
2. Performance tables for fixed eggs and fixed floors.
3. Extreme-scale reverse-DP feasibility results.
4. CSV files, one Markdown report, and optional high-resolution PDF plots
   (time curves, two peak-memory bar charts, microbenchmark crossover).

The script is written for Python 3.11 and avoids allocating large matrices for
extreme-scale cases.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import timeit
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence


EggDropFunc = Callable[[int, int], int]


@dataclass(frozen=True)
class Algorithm:
    """Named algorithm used by the experiment driver."""

    name: str
    func: EggDropFunc


@dataclass(frozen=True)
class Measurement:
    """Timing and memory result for one algorithm/case pair."""

    result: int
    time_seconds: float
    peak_memory_bytes: int
    timeit_loops: int


def validate_case(eggs: int, floors: int) -> None:
    """Validate common egg-drop inputs."""

    if eggs < 1:
        raise ValueError("eggs must be at least 1")
    if floors < 0:
        raise ValueError("floors must be non-negative")


def egg_drop_basic_dp(eggs: int, floors: int) -> int:
    """Classic O(eggs * floors^2) dynamic programming with a 2D table.

    dp[e][f] is the minimum number of trials needed with e eggs and f floors.
    For each possible first drop floor k, the worst case is:
        1 + max(dp[e - 1][k - 1], dp[e][f - k])
    """

    validate_case(eggs, floors)
    if floors <= 1 or eggs == 1:
        return floors

    dp = [[0] * (floors + 1) for _ in range(eggs + 1)]

    for f in range(1, floors + 1):
        dp[1][f] = f

    for e in range(2, eggs + 1):
        row = dp[e]
        prev = dp[e - 1]
        row[1] = 1
        for f in range(2, floors + 1):
            best_worst = f
            for k in range(1, f + 1):
                broken = prev[k - 1]
                survived = row[f - k]
                worst = broken if broken > survived else survived
                if worst < best_worst:
                    best_worst = worst
            row[f] = best_worst + 1

    return dp[eggs][floors]


def egg_drop_binary_search_dp(eggs: int, floors: int) -> int:
    """O(eggs * floors * log floors) DP using binary search over k.

    For fixed e and f, dp[e - 1][k - 1] increases with k, while dp[e][f - k]
    decreases with k. The optimum is near their crossing point, so binary
    search finds the minimum worst-case value.
    """

    validate_case(eggs, floors)
    if floors <= 1 or eggs == 1:
        return floors

    dp = [[0] * (floors + 1) for _ in range(eggs + 1)]

    for f in range(1, floors + 1):
        dp[1][f] = f

    for e in range(2, eggs + 1):
        row = dp[e]
        prev = dp[e - 1]
        row[1] = 1
        for f in range(2, floors + 1):
            lo, hi = 1, f
            best = f

            while lo <= hi:
                k = (lo + hi) // 2
                broken = prev[k - 1]
                survived = row[f - k]
                worst = 1 + (broken if broken > survived else survived)
                if worst < best:
                    best = worst

                if broken < survived:
                    lo = k + 1
                else:
                    hi = k - 1

            row[f] = best

    return dp[eggs][floors]


def egg_drop_reverse_dp_rolling(eggs: int, floors: int) -> int:
    """Reverse DP with O(eggs) space.

    cover[t][e] is the maximum number of floors that can be checked with
    t moves and e eggs:
        cover[t][e] = cover[t - 1][e - 1] + cover[t - 1][e] + 1

    The rolling array stores the current row of cover for all egg counts.
    """

    validate_case(eggs, floors)
    if floors == 0:
        return 0

    cover = [0] * (eggs + 1)
    moves = 0

    while cover[eggs] < floors:
        moves += 1
        for e in range(eggs, 0, -1):
            cover[e] = cover[e] + cover[e - 1] + 1

    return moves


def reverse_dp_coverage_formula(moves: int, eggs: int, stop_at: int | None = None) -> int:
    """Return sum(C(moves, i), i=1..eggs), the closed form of reverse DP."""

    total = 0
    term = 1

    for i in range(1, eggs + 1):
        if i > moves:
            break
        term = term * (moves - i + 1) // i
        total += term
        if stop_at is not None and total >= stop_at:
            return total

    return total


def egg_drop_reverse_dp_formula(eggs: int, floors: int) -> int:
    """Find reverse-DP answer by binary searching the coverage formula.

    This is mathematically equivalent to reverse DP, but it avoids even the
    move-by-move loop and is useful when simulating very large floors.
    """

    validate_case(eggs, floors)
    if floors == 0:
        return 0

    lo, hi = 0, 1
    while reverse_dp_coverage_formula(hi, eggs, stop_at=floors) < floors:
        hi *= 2

    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if reverse_dp_coverage_formula(mid, eggs, stop_at=floors) >= floors:
            hi = mid
        else:
            lo = mid

    return hi


ALGORITHMS: tuple[Algorithm, ...] = (
    Algorithm("Basic DP", egg_drop_basic_dp),
    Algorithm("Binary Search DP", egg_drop_binary_search_dp),
    Algorithm("Reverse DP Rolling", egg_drop_reverse_dp_rolling),
)

TIME_PLOT_FLOORS: tuple[int, ...] = (10, 50, 100, 500, 1000, 5000)
TIME_PLOT_EGGS: tuple[int, ...] = (1, 2, 3, 4, 5, 8, 10)
MEMORY_PLOT_FLOORS: tuple[int, ...] = (1000, 5000, 10000)
# 与性能剖析 fixed f=1000 的鸡蛋取值一致，用于内存柱状图横轴
MEMORY_PLOT_EGGS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)
MICROBENCHMARK_FLOORS: tuple[int, ...] = tuple(range(2, 26))
MICROBENCHMARK_LOOPS = 1_000
MICROBENCHMARK_REPEATS = 7
REVERSE_DP_COLOR = "#8A1538"
MICRO_BASIC_COLOR = "#8FA6BF"
MICRO_BINARY_COLOR = "#0B3C75"
ALGORITHM_STYLES: dict[str, dict[str, object]] = {
    "Basic DP": {
        "color": "#3B5B92",
        "marker": "o",
        "linewidth": 2.0,
        "markersize": 6,
    },
    "Binary Search DP": {
        "color": "#607D8B",
        "marker": "s",
        "linewidth": 2.0,
        "markersize": 6,
    },
    "Reverse DP Rolling": {
        "color": REVERSE_DP_COLOR,
        "marker": "*",
        "linewidth": 3.0,
        "markersize": 11,
    },
}


def time_with_timeit(
    func: EggDropFunc,
    eggs: int,
    floors: int,
    *,
    min_seconds: float,
    max_loops: int,
) -> tuple[int, float, int]:
    """Return (result, average_seconds, loops) measured with timeit."""

    result = 0

    def runner() -> None:
        nonlocal result
        result = func(eggs, floors)

    loops = 1
    while True:
        timer = timeit.Timer(runner)
        elapsed = timer.timeit(number=loops)
        if elapsed >= min_seconds or loops >= max_loops:
            return result, elapsed / loops, loops
        loops = min(loops * 10, max_loops)


def peak_memory_with_tracemalloc(func: EggDropFunc, eggs: int, floors: int) -> tuple[int, int]:
    """Return (result, peak_memory_bytes) from a single traced execution."""

    tracemalloc.start()
    try:
        result = func(eggs, floors)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return result, peak


def measure_algorithm(
    func: EggDropFunc,
    eggs: int,
    floors: int,
    *,
    min_seconds: float = 0.03,
    max_loops: int = 10_000,
) -> Measurement:
    """Measure average execution time and peak memory for one case."""

    timed_result, average_seconds, loops = time_with_timeit(
        func,
        eggs,
        floors,
        min_seconds=min_seconds,
        max_loops=max_loops,
    )
    memory_result, peak_memory = peak_memory_with_tracemalloc(func, eggs, floors)

    if timed_result != memory_result:
        raise AssertionError(
            f"inconsistent result for eggs={eggs}, floors={floors}: "
            f"timeit={timed_result}, tracemalloc={memory_result}"
        )

    return Measurement(timed_result, average_seconds, peak_memory, loops)


def format_ms(seconds: float) -> str:
    """Format seconds as milliseconds with microsecond precision."""

    return f"{seconds * 1000:.6f}"


def format_extreme_ms(seconds: float) -> str:
    """Use compact notation for very fast extreme-scale simulations."""

    milliseconds = seconds * 1000
    if milliseconds < 5:
        return "< 5ms"
    return f"{milliseconds:.6f}"


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Create a GitHub/Word-friendly Markdown table."""

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line, *body_lines])


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Write experiment rows to a CSV file."""

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def run_correctness_experiment() -> list[list[object]]:
    """Run small-scale correctness verification for e=1..3 and f=0..15."""

    rows: list[list[object]] = []

    for eggs in (1, 2, 3):
        for floors in range(0, 16):
            results: dict[str, int] = {}
            for algorithm in ALGORITHMS:
                result = algorithm.func(eggs, floors)
                results[algorithm.name] = result
                rows.append([algorithm.name, eggs, floors, result])

            distinct = set(results.values())
            if len(distinct) != 1:
                raise AssertionError(
                    f"correctness mismatch for eggs={eggs}, floors={floors}: {results}"
                )

    return rows


def run_profile_experiment(
    cases: Sequence[tuple[int, int]],
    *,
    min_seconds: float,
    max_loops: int,
) -> list[list[object]]:
    """Profile all algorithms for the provided (eggs, floors) cases."""

    rows: list[list[object]] = []

    for eggs, floors in cases:
        for algorithm in ALGORITHMS:
            measurement = measure_algorithm(
                algorithm.func,
                eggs,
                floors,
                min_seconds=min_seconds,
                max_loops=max_loops,
            )
            rows.append(
                [
                    algorithm.name,
                    eggs,
                    floors,
                    measurement.result,
                    format_ms(measurement.time_seconds),
                    measurement.peak_memory_bytes,
                ]
            )

    return rows


def run_extreme_experiment(
    floors_values: Sequence[int],
    *,
    eggs: int,
    exact_step_limit: int,
) -> list[list[object]]:
    """Run reverse-DP-only extreme-scale tests.

    For each case, the coverage formula first estimates the move count. If the
    rolling DP would take more than exact_step_limit inner updates, the script
    records the formula-based simulation instead of doing the long loop.
    """

    rows: list[list[object]] = []

    for floors in floors_values:
        estimated_moves = egg_drop_reverse_dp_formula(eggs, floors)
        estimated_steps = estimated_moves * eggs

        if estimated_steps <= exact_step_limit:
            func = egg_drop_reverse_dp_rolling
            method = "rolling exact"
        else:
            func = egg_drop_reverse_dp_formula
            method = "formula simulation"

        try:
            measurement = measure_algorithm(
                func,
                eggs,
                floors,
                min_seconds=0.0,
                max_loops=1,
            )
            status = "OK"
            result = measurement.result
            time_ms = format_extreme_ms(measurement.time_seconds)
            peak_memory = measurement.peak_memory_bytes
        except MemoryError:
            status = "OOM/Timeout"
            result = estimated_moves
            time_ms = "OOM/Timeout"
            peak_memory = 0

        rows.append(
            [
                "Reverse DP",
                eggs,
                floors,
                result,
                method,
                estimated_steps,
                time_ms,
                peak_memory,
                status,
            ]
        )

    return rows


def rows_to_dicts(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[dict[str, object]]:
    """Convert table rows to dictionaries for plotting."""

    return [dict(zip(headers, row)) for row in rows]


def apply_academic_plot_style(plt: object) -> None:
    """Set conference-report style defaults for Matplotlib figures."""

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def despine_axes(axes: object) -> None:
    """Remove top/right borders from one Axes object or an iterable of Axes."""

    if isinstance(axes, (list, tuple)):
        axes_iterable = axes
    elif hasattr(axes, "ravel"):
        axes_iterable = axes.ravel()
    else:
        axes_iterable = [axes]

    for axis in axes_iterable:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)


def lookup_profile_time_ms(
    rows: Sequence[dict[str, object]],
    algorithm: str,
    eggs: int,
    floors: int,
) -> float | None:
    """Find a measured time from existing profile rows."""

    for row in rows:
        if (
            row["algorithm"] == algorithm
            and int(row["e"]) == eggs
            and int(row["f"]) == floors
        ):
            return float(row["time_ms"])
    return None


def collect_time_plot_data(
    fixed_e_headers: Sequence[str],
    fixed_e_rows: Sequence[Sequence[object]],
    fixed_f_headers: Sequence[str],
    fixed_f_rows: Sequence[Sequence[object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Collect exactly the time cases requested for the high-resolution plot."""

    fixed_e_profile = rows_to_dicts(fixed_e_headers, fixed_e_rows)
    fixed_f_profile = rows_to_dicts(fixed_f_headers, fixed_f_rows)
    fixed_e_plot: list[dict[str, object]] = []
    fixed_f_plot: list[dict[str, object]] = []

    for algorithm in ALGORITHMS:
        for floors in TIME_PLOT_FLOORS:
            time_ms = lookup_profile_time_ms(fixed_e_profile, algorithm.name, 2, floors)
            if time_ms is None:
                _, seconds, _ = time_with_timeit(
                    algorithm.func,
                    2,
                    floors,
                    min_seconds=0.03,
                    max_loops=10_000,
                )
                time_ms = seconds * 1000
            fixed_e_plot.append(
                {
                    "algorithm": algorithm.name,
                    "e": 2,
                    "f": floors,
                    "time_ms": max(time_ms, 0.000001),
                }
            )

        for eggs in TIME_PLOT_EGGS:
            time_ms = lookup_profile_time_ms(fixed_f_profile, algorithm.name, eggs, 1000)
            if time_ms is None:
                _, seconds, _ = time_with_timeit(
                    algorithm.func,
                    eggs,
                    1000,
                    min_seconds=0.03,
                    max_loops=10_000,
                )
                time_ms = seconds * 1000
            fixed_f_plot.append(
                {
                    "algorithm": algorithm.name,
                    "e": eggs,
                    "f": 1000,
                    "time_ms": max(time_ms, 0.000001),
                }
            )

    return fixed_e_plot, fixed_f_plot


def collect_memory_plot_data_fixed_e() -> list[dict[str, object]]:
    """Peak memory (tracemalloc): fixed eggs e=3, floors f vary."""

    rows: list[dict[str, object]] = []

    for floors in MEMORY_PLOT_FLOORS:
        for algorithm in ALGORITHMS:
            result, peak_bytes = peak_memory_with_tracemalloc(algorithm.func, 3, floors)
            rows.append(
                {
                    "algorithm": algorithm.name,
                    "e": 3,
                    "f": floors,
                    "result": result,
                    "peak_memory_bytes": peak_bytes,
                    "peak_memory_mb": peak_bytes / (1024 * 1024),
                }
            )

    return rows


def collect_memory_plot_data_fixed_f() -> list[dict[str, object]]:
    """Peak memory (tracemalloc): fixed floors f=1000, eggs e vary."""

    rows: list[dict[str, object]] = []

    for eggs in MEMORY_PLOT_EGGS:
        for algorithm in ALGORITHMS:
            result, peak_bytes = peak_memory_with_tracemalloc(algorithm.func, eggs, 1000)
            rows.append(
                {
                    "algorithm": algorithm.name,
                    "e": eggs,
                    "f": 1000,
                    "result": result,
                    "peak_memory_bytes": peak_bytes,
                    "peak_memory_mb": peak_bytes / (1024 * 1024),
                }
            )

    return rows


def format_memory_annotation(peak_bytes: int, peak_mb: float) -> str:
    """Format the reverse-DP memory label for small and regular values."""

    if peak_mb < 0.01:
        return f"{peak_bytes} B"
    return f"{peak_mb:.2f} MB"


def _draw_peak_memory_grouped_bar_chart(
    plt: object,
    memory_rows: Sequence[dict[str, object]],
    *,
    x_categories: tuple[int, ...],
    sort_key: str,
    title: str,
    xlabel: str,
    figsize: tuple[float, float],
) -> tuple[object, object]:
    """Build one grouped-bar figure for peak memory (MB, log y)."""

    fig, ax = plt.subplots(figsize=figsize)
    x_positions = list(range(len(x_categories)))
    bar_width = 0.23
    all_heights: list[float] = []

    for index, algorithm in enumerate(ALGORITHMS):
        offset = (index - 1) * bar_width
        style = ALGORITHM_STYLES[algorithm.name]
        algorithm_rows = sorted(
            (row for row in memory_rows if row["algorithm"] == algorithm.name),
            key=lambda row: int(row[sort_key]),
        )
        heights = [max(float(row["peak_memory_mb"]), 0.000001) for row in algorithm_rows]
        all_heights.extend(heights)
        bars = ax.bar(
            [position + offset for position in x_positions],
            heights,
            width=bar_width,
            color=str(style["color"]),
            label=algorithm.name,
            alpha=0.92,
        )

        if algorithm.name == "Reverse DP Rolling":
            for bar, row in zip(bars, algorithm_rows):
                label = format_memory_annotation(
                    int(row["peak_memory_bytes"]),
                    float(row["peak_memory_mb"]),
                )
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.35,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=REVERSE_DP_COLOR,
                )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Peak Memory (MB, log scale)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(value) for value in x_categories])
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.5)
    ax.legend(title="Algorithm", loc="best", frameon=False)
    if all_heights:
        ax.set_ylim(bottom=min(all_heights) / 3, top=max(all_heights) * 8)
    despine_axes(ax)

    return fig, ax


def create_split_memory_usage_plots(output_dir: Path, plt: object) -> list[Path]:
    """Create fixed-e and fixed-f peak memory bar charts (tracemalloc)."""

    saved_paths: list[Path] = []

    rows_fixed_e = collect_memory_plot_data_fixed_e()
    fig, _ = _draw_peak_memory_grouped_bar_chart(
        plt,
        rows_fixed_e,
        x_categories=MEMORY_PLOT_FLOORS,
        sort_key="f",
        title="Peak Memory Usage, e = 3",
        xlabel="Floors (f)",
        figsize=(7.2, 5.0),
    )
    fig.tight_layout()
    path_e = output_dir / "high_res_memory_fixed_e_plot.pdf"
    png_e = save_figure_as_pdf_and_png(fig, path_e)
    plt.close(fig)
    saved_paths.extend([path_e, png_e])

    rows_fixed_f = collect_memory_plot_data_fixed_f()
    fig, _ = _draw_peak_memory_grouped_bar_chart(
        plt,
        rows_fixed_f,
        x_categories=MEMORY_PLOT_EGGS,
        sort_key="e",
        title="Peak Memory Usage, f = 1000",
        xlabel="Eggs (e)",
        figsize=(7.6, 5.0),
    )
    fig.tight_layout()
    path_f = output_dir / "high_res_memory_fixed_f_plot.pdf"
    png_f = save_figure_as_pdf_and_png(fig, path_f)
    plt.close(fig)
    saved_paths.extend([path_f, png_f])

    return saved_paths


def microbenchmark_average_us(func: EggDropFunc, floors: int) -> float:
    """Measure e=2 microbenchmark time in microseconds per call."""

    def runner() -> None:
        func(2, floors)

    repeat_times = timeit.repeat(
        runner,
        repeat=MICROBENCHMARK_REPEATS,
        number=MICROBENCHMARK_LOOPS,
    )
    return sum(repeat_times) * 1_000_000 / (
        MICROBENCHMARK_REPEATS * MICROBENCHMARK_LOOPS
    )


def collect_microbenchmark_data() -> list[dict[str, float | int | str]]:
    """Collect tiny-f time data for Basic DP and Binary Search DP."""

    rows: list[dict[str, float | int | str]] = []

    for floors in MICROBENCHMARK_FLOORS:
        rows.append(
            {
                "algorithm": "Basic DP",
                "f": floors,
                "time_us": microbenchmark_average_us(egg_drop_basic_dp, floors),
            }
        )
        rows.append(
            {
                "algorithm": "Binary Search DP",
                "f": floors,
                "time_us": microbenchmark_average_us(
                    egg_drop_binary_search_dp,
                    floors,
                ),
            }
        )

    return rows


def find_crossover_point(
    floors: Sequence[int],
    basic_times: Sequence[float],
    binary_times: Sequence[float],
) -> tuple[float, float]:
    """Find the sign-switch point of binary-minus-basic time."""

    diffs = [binary - basic for basic, binary in zip(basic_times, binary_times)]

    for index in range(1, len(diffs)):
        left_diff = diffs[index - 1]
        right_diff = diffs[index]
        if left_diff == 0:
            return float(floors[index - 1]), basic_times[index - 1]
        if left_diff * right_diff <= 0:
            x0 = float(floors[index - 1])
            x1 = float(floors[index])
            if right_diff == left_diff:
                x_cross = x1
            else:
                x_cross = x0 - left_diff * (x1 - x0) / (right_diff - left_diff)
            basic_cross = basic_times[index - 1] + (
                basic_times[index] - basic_times[index - 1]
            ) * (x_cross - x0) / (x1 - x0)
            binary_cross = binary_times[index - 1] + (
                binary_times[index] - binary_times[index - 1]
            ) * (x_cross - x0) / (x1 - x0)
            return x_cross, (basic_cross + binary_cross) / 2

    nearest = min(range(len(diffs)), key=lambda index: abs(diffs[index]))
    return float(floors[nearest]), (basic_times[nearest] + binary_times[nearest]) / 2


def save_figure_as_pdf_and_png(fig: object, pdf_path: Path) -> Path:
    """Save a figure as both high-resolution PNG and PDF.

    Some local Matplotlib PDF backends can crash when fontconfig/cache paths are
    restricted. Rendering through Agg PNG and wrapping with Pillow keeps the
    final report artifact as a PDF while avoiding that backend failure. The PNG
    is intentionally kept for direct report editing and preview.
    """

    from PIL import Image

    png_path = pdf_path.with_suffix(".png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")

    with Image.open(png_path) as image:
        rgb_image = image.convert("RGB")
        rgb_image.save(pdf_path, "PDF", resolution=300.0)

    return png_path


def create_microbenchmark_crossover_plot(output_dir: Path, plt: object) -> list[Path]:
    """Create the tiny-scale crossover microbenchmark plot."""

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    rows = collect_microbenchmark_data()
    floors = list(MICROBENCHMARK_FLOORS)
    basic_times = [
        float(row["time_us"])
        for row in rows
        if row["algorithm"] == "Basic DP"
    ]
    binary_times = [
        float(row["time_us"])
        for row in rows
        if row["algorithm"] == "Binary Search DP"
    ]
    crossover_x, crossover_y = find_crossover_point(
        floors,
        basic_times,
        binary_times,
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(
        floors,
        basic_times,
        color=MICRO_BASIC_COLOR,
        linestyle="--",
        linewidth=2.2,
        marker="o",
        markersize=4.8,
        label="Basic DP $O(EF^2)$",
    )
    ax.plot(
        floors,
        binary_times,
        color=MICRO_BINARY_COLOR,
        linestyle="-",
        linewidth=2.4,
        marker="s",
        markersize=4.6,
        label="Binary-Search DP $O(EF\\log F)$",
    )
    ax.set_title("Micro-benchmark Crossover under Constant-Factor Penalty")
    ax.set_xlabel("Number of Floors (f)")
    ax.set_ylabel("Execution Time ($\\mu$s)")
    ax.set_xticks(list(range(2, 26, 2)))
    ax.grid(True, which="major", ls="--", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.43, 0.98))
    despine_axes(ax)

    inset_ax = inset_axes(
        ax,
        width="34%",
        height="32%",
        loc="upper left",
        bbox_to_anchor=(0.055, -0.08, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    inset_ax.plot(
        floors,
        basic_times,
        color=MICRO_BASIC_COLOR,
        linestyle="--",
        linewidth=2.0,
        marker="o",
        markersize=3.8,
    )
    inset_ax.plot(
        floors,
        binary_times,
        color=MICRO_BINARY_COLOR,
        linestyle="-",
        linewidth=2.1,
        marker="s",
        markersize=3.6,
    )
    inset_left = max(2.0, min(5.0, crossover_x - 1.25))
    inset_right = 15.2
    inset_ax.set_xlim(inset_left, inset_right)
    inset_floor_indices = [
        index for index, floor in enumerate(floors) if inset_left <= floor <= 15
    ]
    inset_values = [
        value
        for index in inset_floor_indices
        for value in (basic_times[index], binary_times[index])
    ]
    if inset_values:
        y_margin = max((max(inset_values) - min(inset_values)) * 0.18, 0.05)
        inset_y_min = min(inset_values) - y_margin
        inset_y_max = max(inset_values) + y_margin
        inset_ax.set_ylim(inset_y_min, inset_y_max)
    else:
        inset_y_min = min(basic_times + binary_times)
        inset_y_max = max(basic_times + binary_times)
    inset_ax.grid(True, which="major", ls="--", alpha=0.45)
    inset_ax.tick_params(labelsize=8)
    despine_axes(inset_ax)

    inset_ax.scatter(
        [crossover_x],
        [crossover_y],
        color="#B00020",
        s=38,
        zorder=5,
    )
    annotation_x = min(max(crossover_x + 1.35, inset_left + 2.0), 9.8)
    annotation_y = min(
        max(crossover_y + 0.62, inset_y_min + 0.35),
        inset_y_max - 0.45,
    )
    inset_ax.annotate(
        "Crossover Point:\nConstant Factor Penalty",
        xy=(crossover_x, crossover_y),
        xytext=(annotation_x, annotation_y),
        textcoords="data",
        arrowprops={
            "arrowstyle": "->",
            "color": "#B00020",
            "lw": 1.1,
        },
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "white",
            "ec": "none",
            "alpha": 0.86,
        },
        annotation_clip=False,
        fontsize=8.2,
        color="#222222",
        ha="left",
    )

    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.89)
    microbenchmark_path = output_dir / "microbenchmark_crossover.pdf"
    microbenchmark_png_path = save_figure_as_pdf_and_png(fig, microbenchmark_path)
    plt.close(fig)

    return [microbenchmark_path, microbenchmark_png_path]


def create_split_time_performance_plots(
    output_dir: Path,
    plt: object,
    fixed_e: Sequence[dict[str, object]],
    fixed_f: Sequence[dict[str, object]],
) -> list[Path]:
    """Create separated time-performance figures with non-overlapping legends."""

    saved_paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for algorithm in ALGORITHMS:
        style = ALGORITHM_STYLES[algorithm.name]
        e_rows = [row for row in fixed_e if row["algorithm"] == algorithm.name]
        ax.plot(
            [int(row["f"]) for row in e_rows],
            [float(row["time_ms"]) for row in e_rows],
            color=str(style["color"]),
            marker=str(style["marker"]),
            linewidth=float(style["linewidth"]),
            markersize=float(style["markersize"]),
            label=algorithm.name,
        )
    ax.set_title("Execution Time with Fixed Eggs (e = 2)")
    ax.set_xlabel("Floors (f)")
    ax.set_ylabel("Execution Time (ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(
        title="Algorithm",
        loc="upper left",
        frameon=False,
    )
    despine_axes(ax)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.14, top=0.90)
    time_fixed_e_path = output_dir / "high_res_time_fixed_e_plot.pdf"
    time_fixed_e_png_path = save_figure_as_pdf_and_png(fig, time_fixed_e_path)
    plt.close(fig)
    saved_paths.append(time_fixed_e_path)
    saved_paths.append(time_fixed_e_png_path)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for algorithm in ALGORITHMS:
        style = ALGORITHM_STYLES[algorithm.name]
        f_rows = [row for row in fixed_f if row["algorithm"] == algorithm.name]
        ax.plot(
            [int(row["e"]) for row in f_rows],
            [float(row["time_ms"]) for row in f_rows],
            color=str(style["color"]),
            marker=str(style["marker"]),
            linewidth=float(style["linewidth"]),
            markersize=float(style["markersize"]),
            label=algorithm.name,
        )
    ax.set_title("Execution Time with Fixed Floors (f = 1000)")
    ax.set_xlabel("Eggs (e)")
    ax.set_ylabel("Execution Time (ms)")
    ax.set_yscale("log")
    ax.set_xticks(TIME_PLOT_EGGS)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(
        title="Algorithm",
        loc="upper left",
        frameon=False,
    )
    despine_axes(ax)
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.14, top=0.90)
    time_fixed_f_path = output_dir / "high_res_time_fixed_f_plot.pdf"
    time_fixed_f_png_path = save_figure_as_pdf_and_png(fig, time_fixed_f_path)
    plt.close(fig)
    saved_paths.append(time_fixed_f_path)
    saved_paths.append(time_fixed_f_png_path)

    return saved_paths


def create_plots(
    output_dir: Path,
    fixed_e_headers: Sequence[str],
    fixed_e_rows: Sequence[Sequence[object]],
    fixed_f_headers: Sequence[str],
    fixed_f_rows: Sequence[Sequence[object]],
) -> list[Path]:
    """Create high-resolution academic PDF figures and return saved paths."""

    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib-cache"))

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on local install
        print(f"\nMatplotlib is unavailable; skipping plots ({exc}).")
        return []

    apply_academic_plot_style(plt)

    fixed_e, fixed_f = collect_time_plot_data(
        fixed_e_headers,
        fixed_e_rows,
        fixed_f_headers,
        fixed_f_rows,
    )
    saved_paths: list[Path] = []

    saved_paths.extend(
        create_split_time_performance_plots(output_dir, plt, fixed_e, fixed_f)
    )

    saved_paths.extend(create_split_memory_usage_plots(output_dir, plt))

    saved_paths.extend(create_microbenchmark_crossover_plot(output_dir, plt))

    return saved_paths


def write_markdown_report(
    path: Path,
    sections: Sequence[tuple[str, str]],
    output_files: Sequence[Path],
) -> None:
    """Write all Markdown tables into one report file."""

    lines = [
        "# Egg Drop Experiments",
        "",
        "Timing is reported in milliseconds. Memory is tracemalloc peak memory in bytes.",
        "",
    ]

    for title, table in sections:
        lines.extend([f"## {title}", "", table, ""])

    if output_files:
        lines.extend(["## Generated Files", ""])
        for file_path in output_files:
            lines.append(f"- {file_path.name}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(description="Run Egg Drop experiments.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="directory for CSV, Markdown, and PDF outputs",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="skip high-resolution PDF plot generation",
    )
    parser.add_argument(
        "--correctness-only",
        action="store_true",
        help="run only the small-scale correctness verification",
    )
    parser.add_argument(
        "--timeit-min-seconds",
        type=float,
        default=0.03,
        help="minimum total time for adaptive timeit loops in profiling",
    )
    parser.add_argument(
        "--timeit-max-loops",
        type=int,
        default=10_000,
        help="maximum loops for adaptive timeit profiling",
    )
    parser.add_argument(
        "--extreme-step-limit",
        type=int,
        default=10_000_000,
        help="max rolling-DP inner updates before using formula simulation",
    )
    return parser.parse_args()


def emit_section(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    sections: list[tuple[str, str]],
) -> None:
    """Print and collect a Markdown table section."""

    table = markdown_table(headers, rows)
    print(f"\n## {title}\n")
    print(table)
    sections.append((title, table))


def main() -> None:
    """Run all experiments and write outputs."""

    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sections: list[tuple[str, str]] = []
    output_files: list[Path] = []

    print("# Egg Drop Experiments")
    print(f"\nPython: {sys.version.split()[0]}")
    print("Timing: timeit average, milliseconds with microsecond precision")
    print("Memory: tracemalloc peak, bytes")

    correctness_headers = ["algorithm", "e", "f", "result"]
    correctness_rows = run_correctness_experiment()
    correctness_csv = output_dir / "egg_dropping_correctness.csv"
    write_csv(correctness_csv, correctness_headers, correctness_rows)
    output_files.append(correctness_csv)

    emit_section(
        "Small-Scale Correctness Verification",
        correctness_headers,
        correctness_rows,
        sections,
    )
    print("\nCorrectness check: PASS")

    if not args.correctness_only:
        profile_headers = [
            "algorithm",
            "e",
            "f",
            "result",
            "time_ms",
            "peak_memory_bytes",
        ]

        fixed_e_cases = [(2, floors) for floors in (10, 50, 100, 500, 1000, 5000)]
        fixed_e_rows = run_profile_experiment(
            fixed_e_cases,
            min_seconds=args.timeit_min_seconds,
            max_loops=args.timeit_max_loops,
        )
        fixed_e_csv = output_dir / "egg_dropping_profile_fixed_e.csv"
        write_csv(fixed_e_csv, profile_headers, fixed_e_rows)
        output_files.append(fixed_e_csv)

        emit_section(
            "Performance Profiling: Fixed e=2",
            profile_headers,
            fixed_e_rows,
            sections,
        )

        fixed_f_cases = [(eggs, 1000) for eggs in (1, 2, 3, 4, 5, 6, 8, 10)]
        fixed_f_rows = run_profile_experiment(
            fixed_f_cases,
            min_seconds=args.timeit_min_seconds,
            max_loops=args.timeit_max_loops,
        )
        fixed_f_csv = output_dir / "egg_dropping_profile_fixed_f.csv"
        write_csv(fixed_f_csv, profile_headers, fixed_f_rows)
        output_files.append(fixed_f_csv)

        emit_section(
            "Performance Profiling: Fixed f=1000",
            profile_headers,
            fixed_f_rows,
            sections,
        )

        extreme_headers = [
            "algorithm",
            "e",
            "f",
            "result_moves",
            "method",
            "estimated_dp_updates",
            "time_ms",
            "peak_memory_bytes",
            "status",
        ]
        extreme_rows = run_extreme_experiment(
            [10**5, 10**7, 10**10, 10**18],
            eggs=3,
            exact_step_limit=args.extreme_step_limit,
        )
        extreme_csv = output_dir / "egg_dropping_extreme_reverse_dp.csv"
        write_csv(extreme_csv, extreme_headers, extreme_rows)
        output_files.append(extreme_csv)

        emit_section(
            "Extreme-Scale Reverse DP",
            extreme_headers,
            extreme_rows,
            sections,
        )

        if not args.no_plots:
            plot_paths = create_plots(
                output_dir,
                profile_headers,
                fixed_e_rows,
                profile_headers,
                fixed_f_rows,
            )
            output_files.extend(plot_paths)
            if plot_paths:
                print("\nGenerated plots:")
                for path in plot_paths:
                    print(f"- {path}")

    report_path = output_dir / "egg_dropping_experiment_results.md"
    write_markdown_report(report_path, sections, output_files)
    output_files.append(report_path)

    print("\nGenerated data files:")
    for path in output_files:
        print(f"- {path}")


if __name__ == "__main__":
    main()
