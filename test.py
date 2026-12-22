import json 
from pathlib import Path 

from beir.datasets.data_loader import GenericDataLoader 
from src.evaluation import (
    mrr_at_k, 
    ndcg, 
    precision_at_k, 
    recall_at_k
)

_, _, qrels = GenericDataLoader(
    data_folder="data/beir/scifact"
).load(split='test') 

payload = json.loads(
    Path("results/scifact/minilm_results.json").read_text(encoding="utf-8")
)
rankings = payload["results"] 
ndcg_scores = ndcg(qrels, rankings) 

for k in (10, 100): 
    print(
        f"K={k}: "
        f"Recall={recall_at_k(rankings, qrels, k):.5f}, "
        f"Precision={precision_at_k(rankings, qrels, k):.5f}, "
        f"MRR={mrr_at_k(rankings,qrels,k):.5f}, "
        f"NDCG={ndcg_scores[f'NDCG@{k}']:.5f}"
    )