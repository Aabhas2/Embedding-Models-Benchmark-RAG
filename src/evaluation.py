from beir.retrieval.evaluation import EvaluateRetrieval

def to_beir_results(
    rankings: dict[str, list[str]], 
) -> dict[str, dict[str, float]]: 
    return {
        query_id: {
            doc_id: float(len(doc_ids) - rank) 
            for rank, doc_id in enumerate(doc_ids) 
        }
        for query_id, doc_ids in rankings.items() 
    }

# Recall@K 
def recall_at_k(
    results: dict[str, list[str]], 
    qrels: dict[str, dict[str, int]], 
    k: int, 
) -> float: 
    if k < 1: 
        raise ValueError("k must be at least 1")
    if results.keys() != qrels.keys(): 
        raise ValueError("Results and qrels must contain the same query IDs") 

    query_recalls = [] 

    for query_id, judgments in qrels.items(): 
        relevant = {
            doc_id for doc_id, score in judgments.items() 
            if score > 0 
        } 
        if not relevant: 
            raise ValueError(f"No relevant documents for query {query_id!r}") 
        retrieved = set(results[query_id][:k]) 
        query_recalls.append(len(retrieved & relevant) / len(relevant)) 

    return sum(query_recalls) / len(query_recalls)

def precision_at_k(
    results: dict[str, list[str]], 
    qrels: dict[str, dict[str, int]], 
    k: int, 
) -> float: 
    if k < 1: 
        raise ValueError("k must be at least 1") 
    if results.keys() != qrels.keys(): 
        raise ValueError("Results and qrels must contain the same query IDs") 

    query_precisions = [] 

    for query_id, judgments in qrels.items(): 
        relevant = {
            doc_id for doc_id, score in judgments.items() 
            if score > 0 
        }

        if not relevant: 
            raise ValueError(f"No relevant documents for query {query_id!r}")

        retrieved = set(results[query_id][:k]) 
        query_precisions.append(len(retrieved & relevant) / k) 

    return sum(query_precisions) / len(query_precisions)

def mrr_at_k(
    results: dict[str, list[str]], 
    qrels: dict[str, dict[str, int]], 
    k: int, 
) -> float: 
    if k < 1: 
        raise ValueError("k must be at least 1") 
    if results.keys() != qrels.keys(): 
        raise ValueError("Results and qrels must contain the same query IDs") 

    reciprocal_ranks = [] 

    for query_id, judgments in qrels.items(): 
        relevant = {
            doc_id for doc_id, score in judgments.items() 
            if score > 0 
        }
        if not relevant: 
            raise ValueError(f"No relevant documents for query {query_id!r}") 

        reciprocal_rank = 0.0 
        for rank, doc_id in enumerate(results[query_id][:k], start=1): 
            if doc_id in relevant: 
                reciprocal_rank = 1 / rank 
                break 
        reciprocal_ranks.append(reciprocal_rank) 

    return sum(reciprocal_ranks) / len(reciprocal_ranks)

def ndcg(
    qrels: dict[str, dict[str, int]], 
    rankings: dict[str, list[str]], 
) -> dict[str, float]:
    if rankings.keys() != qrels.keys(): 
        raise ValueError("Rankings and qrels must contain the same query IDs") 
    
    ndcg_scores, _, _, _ = EvaluateRetrieval.evaluate(
        qrels, 
        to_beir_results(rankings), 
        k_values=[10, 100], 
        ignore_identical_ids=False,
    ) 
    return ndcg_scores 

# toy_qrels = {
#     "q1": {"d1": 1, "d2": 1},
#     "q2": {"d3": 1},
# }
# toy_results = {
#     "q1": ["x", "d2"],
#     "q2": ["d3", "x"],
# }

# assert recall_at_k(toy_results, toy_qrels, 1) == 0.5 
# assert recall_at_k(toy_results, toy_qrels, 2) == 0.75 
# assert precision_at_k(toy_results, toy_qrels, 1) == 0.5 
# assert precision_at_k(toy_results, toy_qrels, 2) == 0.5 

# assert mrr_at_k(toy_results, toy_qrels, 1) == 0.5
# assert mrr_at_k(toy_results, toy_qrels, 2) == 0.75
# print("Toy metric checks passed")