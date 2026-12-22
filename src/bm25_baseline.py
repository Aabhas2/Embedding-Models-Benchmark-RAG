from beir.datasets.data_loader import GenericDataLoader
from rank_bm25 import BM25Okapi
import re 
import json
import time
import argparse
from pathlib import Path 
import numpy as np

def tokenize(text: str) -> list[str]: 
    return re.findall(r"\b\w+\b", text.casefold()) 

def build_index(
    corpus: dict[str, dict[str,str]], 
) -> tuple[list[str], BM25Okapi]: 
    doc_ids = list(corpus) 
    tokenized_documents = [
        tokenize(
            f"{corpus[doc_id].get('title', '')} "
            f"{corpus[doc_id].get('text', '')}"
        )
        for doc_id in doc_ids 
    ]
    return doc_ids, BM25Okapi(tokenized_documents)

def retrieve(
    query: str, 
    doc_ids: list[str], 
    bm25: BM25Okapi, 
    top_k: int = 10, 
 ) -> list[str]: 
    scores = bm25.get_scores(tokenize(query)) 
    ranked_indices = sorted(
        range(len(doc_ids)), 
        key=lambda index: (-scores[index], doc_ids[index]), 
    )
    return [doc_ids[index] for index in ranked_indices[:top_k]]

def summarize_latency_ms(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty latency series")

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def main(dataset: str = "scifact", latency_run: bool = False) -> None:
    corpus, queries, qrels = GenericDataLoader(
        data_folder=f'data/beir/{dataset}'
    ).load(split="test") 

    doc_ids, bm25 = build_index(corpus) 
    eval_queries = {qid: queries[qid] for qid in qrels if qid in queries}

    if not eval_queries:
        raise ValueError("Cannot measure latency without queries")

    first_query = next(iter(eval_queries.values()))
    retrieve(first_query, doc_ids, bm25, top_k=100)

    results = {}
    query_latencies_ms = {}
    latencies_ms = []
    for qid, query in eval_queries.items():
        start = time.perf_counter()
        results[qid] = retrieve(query, doc_ids, bm25, top_k=100)
        elapsed_ms = (time.perf_counter() - start) * 1000
        query_latencies_ms[qid] = elapsed_ms
        latencies_ms.append(elapsed_ms)

    latency_summary_ms = {
        "total": summarize_latency_ms(latencies_ms),
    }
    avg_latency_ms = latency_summary_ms["total"]["mean_ms"]
    print(
        f"BM25 query latency - median: "
        f"{latency_summary_ms['total']['median_ms']:.2f} ms; "
        f"p95: {latency_summary_ms['total']['p95_ms']:.2f} ms"
    )
    print(f"Indexed {len(doc_ids)} documents ({type(bm25).__name__})\n")

    sample_qid = next(
        qid for qid, docs in qrels.items() 
        if any(score > 0 for score in docs.values()) 
    )
    sample_query = queries[sample_qid] 

    relevant_doc_ids = {
        doc_id for doc_id, score in qrels[sample_qid].items() if score > 0 
    }

    print(f"Query ID: {sample_qid}")
    print(f"Query Text: {sample_query}") 
    print(f"Labeled Relevant Doc IDs: {relevant_doc_ids}\n")

    top_10_ids = retrieve(sample_query, doc_ids, bm25, top_k=10) 

    print("Top 10 Retrieved Documents:")
    hits = 0 
    for rank, doc_id in enumerate(top_10_ids, start=1): 
        title = corpus[doc_id].get("title", "<No Title>") 
        is_relevant = doc_id in relevant_doc_ids 
        if is_relevant: 
            hits += 1 
        status = "[RELEVANT]" if is_relevant else "" 
        print(f"{rank:2d}. [{doc_id}] {title} {status}") 

    print(f"\nSummary: Found {hits}/{len(relevant_doc_ids)} relevant documents in top 10.")

    assert set(results) == set(eval_queries) 
    assert all(len(doc_ids) == 100 for doc_ids in results.values()) 
    assert all(len(doc_ids) == len(set(doc_ids)) for doc_ids in results.values()) 
    assert all(doc_id in corpus for ids in results.values() for doc_id in ids) 

    output_dir = Path("results") / dataset
    if latency_run:
        output_dir = output_dir / "latency"
    output_path = output_dir / "bm25_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True) 

    with output_path.open("w", encoding="utf-8") as file: 
        json.dump(
            {
                "model_name": "BM25",
                "results": results,
                "avg_latency_ms": round(avg_latency_ms, 2),
                "latency_summary_ms": latency_summary_ms,
                "query_latencies_ms": query_latencies_ms,
            },
            file,
            indent=2,
        )

    print(f"Saved rankings for {len(results)} queries to {output_path}") 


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