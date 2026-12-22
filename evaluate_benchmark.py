import json 
from pathlib import Path 

import pandas as pd 
from beir.datasets.data_loader import GenericDataLoader 

from src.evaluation import mrr_at_k, ndcg, precision_at_k, recall_at_k 

def main() -> None: 
    _, _, qrels = GenericDataLoader(
        data_folder="data/beir/scifact"
    ).load(split="test")

    result_files = sorted(Path("results/scifact").glob("*_results.json")) 
    if not result_files: 
        raise FileNotFoundError("No benchmkar result JSON files found") 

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
    print(scores.to_string()) 

    output_path = Path("results/scores.csv") 
    output_path.parent.mkdir(parents=True, exist_ok=True) 
    scores.to_csv(output_path) 
    print(f"\nSaved scores to {output_path}")

if __name__ == "__main__": 
    main() 