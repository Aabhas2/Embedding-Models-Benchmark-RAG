import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_data(dataset: str):
    result_dir = Path("results") / dataset
    scores_path = result_dir / "scores.csv"

    if not scores_path.exists():
        raise FileNotFoundError(f"Scores file not found: {scores_path}")

    scores = pd.read_csv(scores_path)
    confidence_path = result_dir / "bootstrap_ci.csv"
    if not confidence_path.exists():
        raise FileNotFoundError(f"Bootstrap intervals not found: {confidence_path}")
    confidence_intervals = pd.read_csv(confidence_path)

    result_files = sorted(result_dir.glob("*_results.json"))

    if len(result_files) != 7:
        raise ValueError(
            f"Expected results for 7 systems in {result_dir}, "
            f"found {len(result_files)}"
        )

    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in result_files
    ]

    model_names = [payload["model_name"] for payload in payloads]
    if len(set(model_names)) != len(model_names):
        raise ValueError(f"Duplicate model names in {result_dir}")

    if set(scores["model"]) != set(model_names):
        raise ValueError(
            f"Models in {scores_path} do not match the result JSON files"
        )

    for path, payload in zip(result_files, payloads):
        if "avg_latency_ms" not in payload:
            raise ValueError(f"{path} has no avg_latency_ms")

    output_dir = result_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    return scores, payloads, confidence_intervals, output_dir


def add_confidence_intervals(
    data: pd.DataFrame,
    confidence_intervals: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    model_names = set(data["model"])
    intervals = confidence_intervals[
        (confidence_intervals["metric"] == metric)
        & confidence_intervals["system"].isin(model_names)
    ].copy()

    if set(intervals["system"]) != model_names:
        raise ValueError(f"Missing {metric} confidence intervals for one or more systems")

    intervals = intervals.rename(
        columns={
            "system": "model",
            "estimate": "ci_estimate",
            "ci_lower_95": "ci_lower",
            "ci_upper_95": "ci_upper",
        }
    )
    merged = data.merge(intervals, on="model", validate="one_to_one")

    if metric in merged and not np.allclose(
        merged[metric],
        merged["ci_estimate"],
        atol=2e-5,
    ):
        raise ValueError(f"{metric} estimates do not match the scores table")

    return merged


def plot_recall_at_10(
    scores: pd.DataFrame,
    confidence_intervals: pd.DataFrame,
    dataset: str,
    output_dir: Path,
) -> None:
    plot_data = add_confidence_intervals(
        scores,
        confidence_intervals,
        "Recall@10",
    ).sort_values("ci_estimate", ascending=False)
    yerr = np.vstack(
        [
            plot_data["ci_estimate"] - plot_data["ci_lower"],
            plot_data["ci_upper"] - plot_data["ci_estimate"],
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        plot_data["model"],
        plot_data["ci_estimate"],
        yerr=yerr,
        capsize=4,
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)

    ax.set(
        title=f"{dataset.upper()} Recall@10 (95% Bootstrap CI)",
        xlabel="System",
        ylabel="Recall@10",
        ylim=(0, 1),
    )
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()

    output_path = output_dir / "recall_at_10.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved chart to {output_path}")


def plot_size_vs_ndcg10(
    scores: pd.DataFrame,
    payloads: list[dict],
    confidence_intervals: pd.DataFrame,
    dataset: str,
    output_dir: Path,
) -> None:
    model_sizes = [
        {
            "model": payload["model_name"],
            "model_size_mb": payload["model_size_mb"],
        }
        for payload in payloads
        if "model_size_mb" in payload
    ]

    if not model_sizes:
        raise ValueError("No embedding model sizes found in result files")

    plot_data = scores.merge(
        pd.DataFrame(model_sizes),
        on="model",
        validate="one_to_one",
    )
    plot_data = add_confidence_intervals(
        plot_data,
        confidence_intervals,
        "NDCG@10",
    )
    yerr = np.vstack(
        [
            plot_data["ci_estimate"] - plot_data["ci_lower"],
            plot_data["ci_upper"] - plot_data["ci_estimate"],
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(
        plot_data["model_size_mb"],
        plot_data["ci_estimate"],
        yerr=yerr,
        fmt="o",
        capsize=4,
    )

    for _, row in plot_data.iterrows():
        ax.annotate(
            row["model"],
            (row["model_size_mb"], row["ci_estimate"]),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set(
        title=f"Embedding Model Size vs. {dataset.upper()} NDCG@10 (95% CI)",
        xlabel="Model parameter size (MB)",
        ylabel="NDCG@10",
    )
    fig.tight_layout()

    output_path = output_dir / "model_size_vs_ndcg10.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved chart to {output_path}")


def plot_paired_ndcg_difference(
    confidence_intervals: pd.DataFrame,
    dataset: str,
    output_dir: Path,
) -> None:
    comparison = "BGE-base - E5-base (paired difference)"
    interval = confidence_intervals[
        (confidence_intervals["metric"] == "NDCG@10")
        & (confidence_intervals["system"] == comparison)
    ]
    if len(interval) != 1:
        raise ValueError(
            f"Expected one paired NDCG@10 interval for {dataset}"
        )

    estimate = float(interval.iloc[0]["estimate"])
    lower = float(interval.iloc[0]["ci_lower_95"])
    upper = float(interval.iloc[0]["ci_upper_95"])
    xerr = np.array([[estimate - lower], [upper - estimate]])
    margin = (max(upper, 0) - min(lower, 0)) * 0.15

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.errorbar(
        [estimate],
        [0],
        xerr=xerr,
        fmt="o",
        capsize=5,
    )
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_xlim(min(lower, 0) - margin, max(upper, 0) + margin)
    ax.set_yticks([])
    ax.set(
        title=f"{dataset.upper()} Paired NDCG@10 Difference: BGE-base - E5-base",
        xlabel="Mean difference with 95% paired bootstrap CI",
    )
    fig.tight_layout()

    output_path = output_dir / "paired_ndcg10_difference.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved chart to {output_path}")


def plot_avg_latency(dataset: str, output_dir: Path) -> None:
    latency_dir = Path("results") / dataset / "latency"
    result_files = sorted(latency_dir.glob("*_results.json"))

    if len(result_files) != 7:
        raise ValueError(
            f"Expected timing results for 7 systems in {latency_dir}, "
            f"found {len(result_files)}"
        )

    rows = []
    for path in result_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        try:
            total = payload["latency_summary_ms"]["total"]
        except KeyError as exc:
            raise ValueError(f"{path} has no total latency summary") from exc

        rows.append(
            {
                "model": payload["model_name"],
                "median_ms": total["median_ms"],
                "p95_ms": total["p95_ms"],
            }
        )

    latency = pd.DataFrame(rows).sort_values("median_ms")
    x = np.arange(len(latency))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 5))
    median_bars = ax.bar(
        x - width / 2,
        latency["median_ms"],
        width,
        label="Median",
    )
    p95_bars = ax.bar(
        x + width / 2,
        latency["p95_ms"],
        width,
        label="p95",
    )
    ax.bar_label(median_bars, fmt="%.2f", padding=3)
    ax.bar_label(p95_bars, fmt="%.2f", padding=3)
    ax.set_ylim(0, float(latency["p95_ms"].max()) * 1.15)

    ax.set(
        title=f"{dataset.upper()} Query Latency",
        xlabel="System",
        ylabel="Latency (ms)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(latency["model"], rotation=20)
    ax.legend()
    fig.tight_layout()

    output_path = output_dir / "query_latency_median_p95.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved chart to {output_path}")


def main(dataset: str) -> None:
    scores, payloads, confidence_intervals, output_dir = load_data(dataset)
    plot_recall_at_10(scores, confidence_intervals, dataset, output_dir)
    plot_size_vs_ndcg10(
        scores,
        payloads,
        confidence_intervals,
        dataset,
        output_dir,
    )
    plot_paired_ndcg_difference(confidence_intervals, dataset, output_dir)
    plot_avg_latency(dataset, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["scifact", "nfcorpus"],
        required=True,
    )
    args = parser.parse_args()
    main(args.dataset)