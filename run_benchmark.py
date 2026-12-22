import argparse
from pathlib import Path

from beir.datasets.data_loader import GenericDataLoader
from src.embeddings import MODELS_CONFIG, run_embedding_pipeline


def main(dataset: str = "scifact", latency_run: bool = False) -> None:
    print(f"Loading {dataset} dataset...")
    corpus, queries, qrels = GenericDataLoader(
        data_folder=f"data/beir/{dataset}"
    ).load(split="test")
    print(f"Loaded {len(corpus)} documents and {len(queries)} test queries.\n")

    eval_queries = {
        query_id: queries[query_id]
        for query_id in qrels
        if query_id in queries
    }
    print(f"Evaluating on {len(eval_queries)} queries with test ground truth.\n")

    output_dir = Path("results") / dataset
    if latency_run:
        output_dir = output_dir / "latency"

    for model_name in MODELS_CONFIG:
        result_file = output_dir / f"{model_name.lower()}_results.json"

        if result_file.exists() and not latency_run:
            print(f"[Skip] {model_name} already completed: {result_file}")
            continue

        run_embedding_pipeline(
            model_name=model_name,
            corpus=corpus,
            queries=eval_queries,
            top_k=100,
            batch_size=64,
            output_dir=str(output_dir),
        )

    print(f"\nAll 6 models benchmarked. Results are in {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["scifact", "nfcorpus"],
        default="scifact",
    )
    parser.add_argument(
        "--latency-run",
        action="store_true",
        help="Write fresh timing results under results/<dataset>/latency/",
    )
    args = parser.parse_args()
    main(args.dataset, args.latency_run)