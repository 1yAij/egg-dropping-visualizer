"""
Binomial-formula experiments for the Egg Dropping Problem.

Python 3.11 compatible. Running this script generates CSV files and figures
under results_binomial/.
"""

from __future__ import annotations

import csv
import os
from math import comb as math_comb
from pathlib import Path
from typing import Any

LOCAL_CACHE_DIR = Path(".matplotlib-cache")
LOCAL_CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))

import matplotlib.pyplot as plt


RESULT_DIR = Path("results_binomial")


def comb(n: int, r: int) -> int:
    """Return C(n, r), with out-of-range values treated as 0."""
    if r < 0 or r > n:
        return 0
    return math_comb(n, r)


def cover_by_formula(t: int, e: int) -> int:
    """cover(t, e) = sum_{i=1}^{e} C(t, i)."""
    if t <= 0 or e <= 0:
        return 0
    return sum(comb(t, i) for i in range(1, min(e, t) + 1))


def cover_by_reverse_dp(t: int, e: int) -> int:
    """Compute cover(t, e) using cover[t][e] recurrence with a rolling array."""
    if t <= 0 or e <= 0:
        return 0
    cover = [0] * (e + 1)
    for _ in range(t):
        for eggs in range(e, 0, -1):
            cover[eggs] = cover[eggs] + cover[eggs - 1] + 1
    return cover[e]


def min_trials_by_formula(e: int, f: int) -> int:
    """Smallest t such that cover_by_formula(t, e) >= f."""
    if f <= 0:
        return 0
    t = 0
    while cover_by_formula(t, e) < f:
        t += 1
    return t


def canonical_first_drop(e: int, f: int) -> tuple[int, int]:
    """
    Return (t_min, k_opt) from the canonical max-coverage construction.

    In some states there can be multiple equally optimal first drops; this
    formula gives one canonical optimal point when it is feasible for the state.
    """
    t_min = min_trials_by_formula(e, f)
    k_opt = cover_by_formula(t_min - 1, e - 1) + 1
    return t_min, k_opt


def basic_dp_with_strategy(E: int, F: int) -> tuple[list[list[int]], list[list[int]]]:
    """Basic O(E*F^2) DP table. strategy[e][f] stores the first optimal k."""
    dp = [[0] * (F + 1) for _ in range(E + 1)]
    strategy = [[0] * (F + 1) for _ in range(E + 1)]

    for f in range(1, F + 1):
        dp[1][f] = f
        strategy[1][f] = 1

    for e in range(2, E + 1):
        if F >= 1:
            dp[e][1] = 1
            strategy[e][1] = 1
        for f in range(2, F + 1):
            best = float("inf")
            best_k = 1
            for k in range(1, f + 1):
                cost = 1 + max(dp[e - 1][k - 1], dp[e][f - k])
                if cost < best:
                    best = cost
                    best_k = k
            dp[e][f] = int(best)
            strategy[e][f] = best_k
    return dp, strategy


def ensure_output_dir() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def experiment_cover_validation() -> tuple[Path, Path, bool]:
    rows: list[dict[str, Any]] = []
    for e in range(1, 5):
        for t in range(1, 11):
            reverse_value = cover_by_reverse_dp(t, e)
            formula_value = cover_by_formula(t, e)
            rows.append(
                {
                    "t": t,
                    "e": e,
                    "cover_reverse_dp": reverse_value,
                    "cover_formula": formula_value,
                    "match": reverse_value == formula_value,
                }
            )

    csv_path = RESULT_DIR / "cover_validation.csv"
    write_csv(csv_path, ["t", "e", "cover_reverse_dp", "cover_formula", "match"], rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    t_values = list(range(1, 11))
    for e in range(1, 5):
        y_values = [cover_by_formula(t, e) for t in t_values]
        ax.plot(t_values, y_values, marker="o", linewidth=1.8, label=f"e={e}")
    ax.set_title("Coverage Growth by Binomial Formula")
    ax.set_xlabel("Trials t")
    ax.set_ylabel("cover(t, e)")
    ax.legend(frameon=False)
    fig.tight_layout()

    fig_path = RESULT_DIR / "figure_cover_growth.png"
    fig.savefig(fig_path, facecolor="white")
    plt.close(fig)

    all_match = all(row["match"] for row in rows)
    return csv_path, fig_path, all_match


def experiment_trial_formula_vs_dp() -> tuple[Path, Path, list[dict[str, Any]]]:
    samples = [
        (2, 10),
        (3, 14),
        (3, 100),
        (4, 100),
        (3, 100000),
        (3, 10000000000),
    ]

    rows: list[dict[str, Any]] = []
    for e, f in samples:
        formula_trials, k_opt = canonical_first_drop(e, f)
        if f <= 500:
            dp, _ = basic_dp_with_strategy(e, f)
            dp_trials: int | str = dp[e][f]
            match: bool | str = dp_trials == formula_trials
        else:
            dp_trials = "NA"
            match = "NA"
        rows.append(
            {
                "e": e,
                "f": f,
                "dp_trials_if_available": dp_trials,
                "formula_trials": formula_trials,
                "k_opt_formula": k_opt,
                "match": match,
            }
        )

    csv_path = RESULT_DIR / "trial_formula_vs_dp.csv"
    write_csv(
        csv_path,
        ["e", "f", "dp_trials_if_available", "formula_trials", "k_opt_formula", "match"],
        rows,
    )

    labels = [f"e={row['e']}\nf={row['f']}" for row in rows]
    x_values = list(range(len(rows)))
    formula_values = [int(row["formula_trials"]) for row in rows]
    dp_values = [
        None if row["dp_trials_if_available"] == "NA" else int(row["dp_trials_if_available"])
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    width = 0.36
    ax.bar([x - width / 2 for x in x_values], formula_values, width, label="Formula trials")
    available_x = [x + width / 2 for x, value in zip(x_values, dp_values) if value is not None]
    available_dp = [value for value in dp_values if value is not None]
    ax.bar(available_x, available_dp, width, label="Basic DP trials")
    ax.set_title("Minimum Trials: Formula vs Basic DP")
    ax.set_xlabel("Test case")
    ax.set_ylabel("Minimum trials")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels)
    ax.legend(frameon=False)
    fig.tight_layout()

    fig_path = RESULT_DIR / "figure_trial_match.png"
    fig.savefig(fig_path, facecolor="white")
    plt.close(fig)
    return csv_path, fig_path, rows


def experiment_kopt_formula_validation() -> tuple[Path, Path, list[dict[str, Any]]]:
    samples = [
        (2, 10),
        (3, 14),
        (3, 50),
        (3, 100),
        (4, 100),
    ]

    rows: list[dict[str, Any]] = []
    for e, f in samples:
        t_min, k_opt = canonical_first_drop(e, f)
        dp, _ = basic_dp_with_strategy(e, f)
        if 1 <= k_opt <= f:
            cost_at_k = 1 + max(dp[e - 1][k_opt - 1], dp[e][f - k_opt])
        else:
            cost_at_k = "NA"
        optimal_cost = dp[e][f]
        rows.append(
            {
                "e": e,
                "f": f,
                "t_min": t_min,
                "k_opt_formula": k_opt,
                "dp_trial_at_k": cost_at_k,
                "dp_optimal_trial": optimal_cost,
                "is_k_formula_optimal": cost_at_k == optimal_cost,
            }
        )

    csv_path = RESULT_DIR / "kopt_formula_validation.csv"
    write_csv(
        csv_path,
        [
            "e",
            "f",
            "t_min",
            "k_opt_formula",
            "dp_trial_at_k",
            "dp_optimal_trial",
            "is_k_formula_optimal",
        ],
        rows,
    )

    e, f = 3, 100
    t_min, k_opt = canonical_first_drop(e, f)
    dp, _ = basic_dp_with_strategy(e, f)
    k_values = list(range(1, f + 1))
    costs = [1 + max(dp[e - 1][k - 1], dp[e][f - k]) for k in k_values]
    optimum = dp[e][f]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(k_values, costs, linewidth=1.8, label="cost(k)")
    ax.axhline(optimum, color="tab:green", linestyle="--", linewidth=1.4, label=f"DP optimum = {optimum}")
    ax.axvline(k_opt, color="tab:red", linestyle="--", linewidth=1.4, label=f"k_opt formula = {k_opt}")
    ax.scatter([k_opt], [costs[k_opt - 1]], color="tab:red", zorder=3)
    ax.set_title("Cost Curve for e=3, f=100")
    ax.set_xlabel("First drop floor k")
    ax.set_ylabel("Worst-case trials from k")
    ax.legend(frameon=False)
    fig.tight_layout()

    fig_path = RESULT_DIR / "figure_kopt_formula_e3_f100.png"
    fig.savefig(fig_path, facecolor="white")
    plt.close(fig)
    return csv_path, fig_path, rows


def experiment_triangular_case() -> tuple[Path, Path, bool]:
    rows: list[dict[str, Any]] = []
    for t in range(1, 21):
        cover_value = cover_by_formula(t, 2)
        triangular_value = t * (t + 1) // 2
        rows.append(
            {
                "t": t,
                "cover_formula": cover_value,
                "triangular_formula": triangular_value,
                "match": cover_value == triangular_value,
            }
        )

    csv_path = RESULT_DIR / "triangular_case_e2.csv"
    write_csv(csv_path, ["t", "cover_formula", "triangular_formula", "match"], rows)

    t_values = [row["t"] for row in rows]
    y_values = [row["cover_formula"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(t_values, y_values, marker="o", linewidth=1.8, label="triangular growth")
    ax.set_title("Triangular Coverage Growth for e=2")
    ax.set_xlabel("Trials t")
    ax.set_ylabel("cover(t, 2)")
    ax.legend(frameon=False)
    fig.tight_layout()

    fig_path = RESULT_DIR / "figure_triangular_growth_e2.png"
    fig.savefig(fig_path, facecolor="white")
    plt.close(fig)

    all_match = all(row["match"] for row in rows)
    return csv_path, fig_path, all_match


def main() -> None:
    ensure_output_dir()
    apply_plot_style()

    csv_paths: list[Path] = []
    fig_paths: list[Path] = []

    cover_csv, cover_fig, cover_all_match = experiment_cover_validation()
    csv_paths.append(cover_csv)
    fig_paths.append(cover_fig)

    trial_csv, trial_fig, trial_rows = experiment_trial_formula_vs_dp()
    csv_paths.append(trial_csv)
    fig_paths.append(trial_fig)

    kopt_csv, kopt_fig, kopt_rows = experiment_kopt_formula_validation()
    csv_paths.append(kopt_csv)
    fig_paths.append(kopt_fig)

    triangular_csv, triangular_fig, triangular_all_match = experiment_triangular_case()
    csv_paths.append(triangular_csv)
    fig_paths.append(triangular_fig)

    print("覆盖公式验证全部通过:", cover_all_match)
    print("e=2 三角数特例全部通过:", triangular_all_match)
    print("\n测试样例的 t_min 和 k_opt_formula:")
    for row in trial_rows:
        print(
            f"  e={row['e']}, f={row['f']}: "
            f"t_min={row['formula_trials']}, k_opt_formula={row['k_opt_formula']}"
        )

    print("\nk_opt 小规模验证:")
    for row in kopt_rows:
        print(
            f"  e={row['e']}, f={row['f']}: "
            f"t_min={row['t_min']}, k_opt_formula={row['k_opt_formula']}, "
            f"is_optimal={row['is_k_formula_optimal']}"
        )

    print("\nCSV 保存路径:")
    for path in csv_paths:
        print(f"  {path}")

    print("\n图表保存路径:")
    for path in fig_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
