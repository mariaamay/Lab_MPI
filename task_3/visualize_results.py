#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot benchmark results and N-body particle movement."
    )
    parser.add_argument(
        "--times", type=Path, default=base_dir / "times.csv",
        help="Benchmark CSV (default: times.csv next to this script)."
    )
    parser.add_argument(
        "--trajectory", type=Path, default=base_dir / "out.csv",
        help="N-body output CSV (default: out.csv next to this script)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=base_dir / "graphs",
        help="Directory for graphs and summary CSV files (default: graphs)."
    )
    return parser.parse_args()


def configure_plot_style() -> None:
    plt.rcParams["figure.figsize"] = (9, 5.5)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def load_benchmarks(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    # time_s is quoted in the supplied CSV but uses a decimal comma, e.g. "0,592981".
    df = pd.read_csv(path, dtype=str)
    required = {"version", "procs", "run", "time_s"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing columns: {', '.join(sorted(missing))}. "
            f"Expected: {', '.join(sorted(required))}."
        )

    df["version"] = df["version"].str.strip().str.lower()
    df["procs"] = pd.to_numeric(df["procs"], errors="raise").astype(int)
    df["run"] = pd.to_numeric(df["run"], errors="raise").astype(int)
    df["time_s"] = pd.to_numeric(
        df["time_s"].str.strip().str.replace(",", ".", regex=False),
        errors="raise"
    )

    if df.empty:
        raise ValueError(f"Benchmark file contains no measurements: {path}")
    if (df["procs"] < 1).any() or (df["time_s"] <= 0).any():
        raise ValueError("Process counts and execution times must be positive.")
    if not set(df["version"]).issubset({"pthreads", "mpi"}):
        raise ValueError("Column 'version' must contain only 'pthreads' and/or 'mpi'.")

    return df


def plot_benchmarks(df: pd.DataFrame, output_dir: Path) -> None:
    grouped = (
        df.groupby(["version", "procs"])["time_s"]
        .agg(runs="count", mean_time_s="mean", std_time_s="std", median_time_s="median")
        .reset_index()
    )
    grouped["std_time_s"] = grouped["std_time_s"].fillna(0.0)

    # Normalize each implementation to its own one-process/one-thread mean.
    grouped["speedup"] = np.nan
    grouped["efficiency_percent"] = np.nan
    for version, idx in grouped.groupby("version").groups.items():
        version_rows = grouped.loc[idx]
        baseline_rows = version_rows[version_rows["procs"] == version_rows["procs"].min()]
        baseline = float(baseline_rows.iloc[0]["mean_time_s"])
        grouped.loc[idx, "speedup"] = baseline / grouped.loc[idx, "mean_time_s"]
        grouped.loc[idx, "efficiency_percent"] = (
            grouped.loc[idx, "speedup"] / grouped.loc[idx, "procs"] * 100.0
        )

    grouped.to_csv(output_dir / "benchmark_summary.csv", index=False, float_format="%.8f")
    df.to_csv(output_dir / "benchmark_raw_clean.csv", index=False, float_format="%.8f")

    # 1. Mean runtime with standard deviation across repeated runs.
    fig, ax = plt.subplots()
    for version in ["pthreads", "mpi"]:
        subset = grouped[grouped["version"] == version].sort_values("procs")
        if subset.empty:
            continue
        ax.errorbar(
            subset["procs"], subset["mean_time_s"], yerr=subset["std_time_s"],
            marker="o", linewidth=2, capsize=4, label=version
        )
    ax.set_xlabel("Number of threads / MPI processes")
    ax.set_ylabel("Mean execution time (s)")
    ax.set_title("N-body: pthreads vs MPI execution time")
    ax.set_xticks(sorted(df["procs"].unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "01_execution_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Speedup relative to the one-thread/one-process run of each implementation.
    fig, ax = plt.subplots()
    for version in ["pthreads", "mpi"]:
        subset = grouped[grouped["version"] == version].sort_values("procs")
        if subset.empty:
            continue
        ax.plot(subset["procs"], subset["speedup"], marker="o", linewidth=2, label=version)
    process_counts = sorted(df["procs"].unique())
    ax.plot(process_counts, process_counts, linestyle="--", label="Ideal linear speedup")
    ax.set_xlabel("Number of threads / MPI processes")
    ax.set_ylabel("Speedup (baseline time / mean time)")
    ax.set_title("Parallel speedup")
    ax.set_xticks(process_counts)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "02_speedup.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Parallel efficiency relative to each implementation's own baseline.
    fig, ax = plt.subplots()
    for version in ["pthreads", "mpi"]:
        subset = grouped[grouped["version"] == version].sort_values("procs")
        if subset.empty:
            continue
        ax.plot(
            subset["procs"], subset["efficiency_percent"],
            marker="o", linewidth=2, label=version
        )
    ax.axhline(100.0, linestyle="--", label="100% efficiency")
    ax.set_xlabel("Number of threads / MPI processes")
    ax.set_ylabel("Parallel efficiency (%)")
    ax.set_title("Parallel efficiency")
    ax.set_xticks(sorted(df["procs"].unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "03_parallel_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Compare matched repetitions. Positive means MPI was slower than pthreads.
    paired = df.pivot_table(
        index=["procs", "run"], columns="version", values="time_s", aggfunc="mean"
    ).reset_index()
    if {"mpi", "pthreads"}.issubset(paired.columns):
        paired = paired.dropna(subset=["mpi", "pthreads"])
        paired["mpi_overhead_percent"] = (
            (paired["mpi"] - paired["pthreads"]) / paired["pthreads"] * 100.0
        )
        overhead = (
            paired.groupby("procs")["mpi_overhead_percent"]
            .agg(mean_overhead_percent="mean", std_overhead_percent="std", runs="count")
            .reset_index()
        )
        overhead["std_overhead_percent"] = overhead["std_overhead_percent"].fillna(0.0)
        overhead.to_csv(output_dir / "mpi_vs_pthreads.csv", index=False, float_format="%.8f")

        fig, ax = plt.subplots()
        ax.errorbar(
            overhead["procs"], overhead["mean_overhead_percent"],
            yerr=overhead["std_overhead_percent"], marker="o", linewidth=2, capsize=4
        )
        ax.axhline(0.0, linestyle="--", label="Equal execution time")
        ax.set_xlabel("Number of threads / MPI processes")
        ax.set_ylabel("MPI time difference vs pthreads (%)")
        ax.set_title("MPI overhead relative to pthreads")
        ax.set_xticks(overhead["procs"])
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "04_mpi_vs_pthreads.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {path}")

    data = pd.read_csv(path, header=None).to_numpy(dtype=float)
    if data.ndim != 2 or data.shape[1] < 3 or (data.shape[1] - 1) % 2 != 0:
        raise ValueError(
            "Trajectory CSV must have rows in the form: time, x1, y1, x2, y2, ..."
        )
    if data.shape[0] < 1:
        raise ValueError("Trajectory CSV contains no rows.")

    times_s = data[:, 0]
    x = data[:, 1::2]
    y = data[:, 2::2]
    return times_s, x, y


def plot_trajectory(times_s: np.ndarray, x: np.ndarray, y: np.ndarray, output_dir: Path) -> None:
    # out.csv contains x and y only; z is not present in the file.
    dx = x - x[0, :]
    dy = y - y[0, :]
    displacement = np.hypot(dx, dy)
    time_hours = times_s / 3600.0

    summary = pd.DataFrame({
        "time_s": times_s,
        "time_hours": time_hours,
        "mean_displacement_m": np.mean(displacement, axis=1),
        "median_displacement_m": np.median(displacement, axis=1),
        "p95_displacement_m": np.percentile(displacement, 95, axis=1),
        "max_displacement_m": np.max(displacement, axis=1),
    })
    summary.to_csv(output_dir / "trajectory_displacement_summary.csv", index=False, float_format="%.8f")

    # 5. Change from each body's initial x-y position.
    fig, ax = plt.subplots()
    ax.plot(summary["time_hours"], summary["mean_displacement_m"], marker="o", label="Mean")
    ax.plot(summary["time_hours"], summary["median_displacement_m"], marker="s", label="Median")
    ax.plot(summary["time_hours"], summary["p95_displacement_m"], marker="^", label="95th percentile")
    ax.plot(summary["time_hours"], summary["max_displacement_m"], marker="x", label="Maximum")
    ax.set_xlabel("Simulation time (hours)")
    ax.set_ylabel("2D displacement from initial position (m)")
    ax.set_title("N-body: particle displacement over time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "05_displacement_over_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6. Distribution of particle displacement at the final saved time.
    final_displacement = displacement[-1, :]
    fig, ax = plt.subplots()
    ax.hist(final_displacement, bins=40)
    ax.axvline(np.mean(final_displacement), linestyle="--", label=f"Mean: {np.mean(final_displacement):.1f} m")
    ax.axvline(np.median(final_displacement), linestyle=":", label=f"Median: {np.median(final_displacement):.1f} m")
    ax.set_xlabel("Final 2D displacement from initial position (m)")
    ax.set_ylabel("Number of bodies")
    ax.set_title("Distribution of final particle displacement")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "06_final_displacement_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7. A small sample of trajectories, centered on each body's starting position.
    body_count = x.shape[1]
    sample_count = min(8, body_count)
    sample_ids = np.unique(np.linspace(0, body_count - 1, num=sample_count, dtype=int))
    fig, ax = plt.subplots()
    for body_id in sample_ids:
        ax.plot(dx[:, body_id], dy[:, body_id], marker="o", markersize=3, label=f"Body {body_id}")
        ax.scatter(dx[0, body_id], dy[0, body_id], marker="s", s=24)
    ax.set_xlabel("Δx from initial position (m)")
    ax.set_ylabel("Δy from initial position (m)")
    ax.set_title("Selected particle trajectories (relative coordinates)")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "07_selected_particle_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Trajectory file: {path_for_report(output_dir, 'trajectory_displacement_summary.csv')}")
    print(f"Bodies: {body_count}; saved time points: {len(times_s)}; final time: {times_s[-1]:g} s")


def path_for_report(output_dir: Path, filename: str) -> str:
    return str(output_dir / filename)


def main() -> None:
    args = parse_args()
    configure_plot_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_benchmarks(args.times)
    plot_benchmarks(benchmarks, args.output_dir)

    times_s, x, y = load_trajectory(args.trajectory)
    plot_trajectory(times_s, x, y, args.output_dir)

    print("\nGraphs and summary files created:")
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file():
            print(f"  {path}")


if __name__ == "__main__":
    main()
