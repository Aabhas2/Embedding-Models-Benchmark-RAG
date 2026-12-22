import argparse
import json
from pathlib import Path

import pandas as pd
from beir.datasets.data_loader import GenericDataLoader

from src.evaluation import (
    mrr_at_k,
    ndcg,
    precision_at_k,
    recall_at_k,
)


def main(dataset: str) -> None:
    _, _, qrels = GenericDataLoader(
        data_folder=f"data/beir/{dataset}"
    ).load(split="test")

    result_dir = Path("results") / dataset
    result_files = sorted(result_dir.glob("*_results.json"))

    if len(result_files) != 7:
        raise ValueError(
            f"Expected results for 7 systems in {result_dir}, "
            f"found {len(result_files)}"
        )

    rows = []
    for path in result_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rankings = payload["results"]
        ndcg_scores = ndcg(qrels, rankings)

        row = {"model": payload["model_name"]}
        for k in (10, 100):
            row[f"Recall@{k}"] = recall_at_k(rankings, qrels, k)
            row[f"Precision@{k}"] = precision_at_k(rankings, qrels, k)
            row[f"MRR@{k}"] = mrr_at_k(rankings, qrels, k)
            row[f"NDCG@{k}"] = ndcg_scores[f"NDCG@{k}"]
        rows.append(row)

    scores = pd.DataFrame(rows).set_index("model").round(5)
    print(f"\n{dataset.upper()} results\n")
    print(scores.to_string())

    output_path = result_dir / "scores.csv"
    scores.to_csv(output_path)
    print(f"\nSaved scores to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["scifact", "nfcorpus"],
        required=True,
    )
    args = parser.parse_args()
    main(args.dataset)