from beir.datasets.data_loader import GenericDataLoader
from rank_bm25 import BM25Okapi
import re 
import json 
from pathlib import Path 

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

def main(): 
    corpus, queries, qrels = GenericDataLoader(
        data_folder='data/beir/scifact' 
    ).load(split="test") 

    doc_ids, bm25 = build_index(corpus) 
    eval_queries = {qid: queries[qid] for qid in qrels if qid in queries}

    results = {
        qid: retrieve(query, doc_ids, bm25, top_k=100) 
        for qid, query in eval_queries.items()
    }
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

    output_path = Path("results/scifact/bm25_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True) 

    with output_path.open("w", encoding="utf-8") as file: 
        json.dump({"model_name": "BM25", "results": results}, file, indent=2)

    print(f"Saved rankings for {len(results)} queries to {output_path}") 


if __name__ == "__main__": 
    main() 
