import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from beir.datasets.data_loader import GenericDataLoader

from src.evaluation import ndcg, recall_at_k


def ndcg_at_10_per_query(
    qrels: dict[str, dict[str, int]],
    rankings: dict[str, list[str]],
) -> np.ndarray:
    values = []

    for query_id, judgments in qrels.items():
        ideal_relevances = sorted(
            (relevance for relevance in judgments.values() if relevance > 0),
            reverse=True,
        )[:10]

        ideal_dcg = sum(
            relevance / np.log2(rank + 2)
            for rank, relevance in enumerate(ideal_relevances)
        )
        if ideal_dcg == 0:
            raise ValueError(f"No relevant documents for query {query_id!r}")

        dcg = sum(
            judgments.get(doc_id, 0) / np.log2(rank + 2)
            for rank, doc_id in enumerate(rankings[query_id][:10])
        )
        values.append(dcg / ideal_dcg)

    return np.asarray(values, dtype=float)


def recall_at_10_per_query(
    qrels: dict[str, dict[str, int]],
    rankings: dict[str, list[str]],
) -> np.ndarray:
    values = []

    for query_id, judgments in qrels.items():
        relevant = {
            doc_id for doc_id, relevance in judgments.items() if relevance > 0
        }
        if not relevant:
            raise ValueError(f"No relevant documents for query {query_id!r}")

        retrieved = set(rankings[query_id][:10])
        values.append(len(retrieved & relevant) / len(relevant))

    return np.asarray(values, dtype=float)


def summarize(
    values: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> tuple[float, float, float]:
    estimate = float(values.mean())
    bootstrap_means = values[bootstrap_indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return estimate, float(lower), float(upper)


def main(dataset: str, iterations: int, seed: int) -> None:
    _, _, qrels = GenericDataLoader(
        data_folder=f"data/beir/{dataset}"
    ).load(split="test")

    result_dir = Path("results") / dataset
    scores_path = result_dir / "scores.csv"
    scores = pd.read_csv(scores_path)

    if not scores["model"].is_unique:
        raise ValueError(f"Duplicate model names in {scores_path}")

    result_files = sorted(result_dir.glob("*_results.json"))
    if len(result_files) != 7:
        raise ValueError(
            f"Expected results for 7 systems in {result_dir}, "
            f"found {len(result_files)}"
        )

    query_ids = list(qrels)
    model_scores: dict[str, dict[str, np.ndarray]] = {}

    for path in result_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model_name = payload["model_name"]
        rankings = payload["results"]

        if set(rankings) != set(qrels):
            raise ValueError(f"Query IDs in {path} do not match test qrels")

        per_query = {
            "NDCG@10": ndcg_at_10_per_query(qrels, rankings),
            "Recall@10": recall_at_10_per_query(qrels, rankings),
        }

        # Confirm the per-query implementation matches the benchmark scores.
        score_row = scores.loc[scores["model"] == model_name]
        if len(score_row) != 1:
            raise ValueError(f"{model_name!r} is missing or duplicated in {scores_path}")

        beir_ndcg = ndcg(qrels, rankings)["NDCG@10"]
        beir_recall = recall_at_k(rankings, qrels, 10)

        if not np.isclose(per_query["NDCG@10"].mean(), beir_ndcg, atol=2e-5):
            raise ValueError(f"Per-query NDCG does not match BEIR for {model_name}")
        if not np.isclose(per_query["Recall@10"].mean(), beir_recall, atol=2e-5):
            raise ValueError(f"Per-query Recall does not match for {model_name}")

        model_scores[model_name] = per_query

    if not {"BGE-base", "E5-base"}.issubset(model_scores):
        raise ValueError("BGE-base and E5-base results are required for comparison")

    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(
        0,
        len(query_ids),
        size=(iterations, len(query_ids)),
    )

    rows = []
    for model_name, metrics in model_scores.items():
        for metric, values in metrics.items():
            estimate, lower, upper = summarize(values, bootstrap_indices)
            rows.append(
                {
                    "metric": metric,
                    "system": model_name,
                    "estimate": estimate,
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                }
            )

    for metric in ("NDCG@10", "Recall@10"):
        difference = (
            model_scores["BGE-base"][metric] - model_scores["E5-base"][metric]
        )
        estimate, lower, upper = summarize(difference, bootstrap_indices)
        rows.append(
            {
                "metric": metric,
                "system": "BGE-base - E5-base (paired difference)",
                "estimate": estimate,
                "ci_lower_95": lower,
                "ci_upper_95": upper,
            }
        )

    output_path = result_dir / "bootstrap_ci.csv"
    output = pd.DataFrame(rows)
    output.to_csv(output_path, index=False)

    print(output.round(5).to_string(index=False))
    print(f"\nSaved bootstrap intervals to {output_path}")
    print(f"Bootstrap samples: {iterations}; seed: {seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["scifact", "nfcorpus"],
        required=True,
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.dataset, args.iterations, args.seed)