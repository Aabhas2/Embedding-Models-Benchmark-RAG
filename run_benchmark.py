# Runner script to benchmark all 6 models on SciFact. 
from pathlib import Path 
from beir.datasets.data_loader import GenericDataLoader 
from src.embeddings import MODELS_CONFIG, run_embedding_pipeline 

def main(): 
    print("Loading SciFact dataset...") 
    corpus, queries, qrels = GenericDataLoader(
        data_folder="data/beir/scifact" 
    ).load(split="test") 
    print(f"Loaded {len(corpus)} documents and {len(queries)} test queries.\n") 

    # Filter to only queries that have relevance judgments in qrels 
    eval_queries = {qid: queries[qid] for qid in qrels if qid in queries} 
    print(f"Evaluating on {len(eval_queries)} queries with test ground truth.\n") 

    output_dir = Path("results/scifact") 

    for model_name in MODELS_CONFIG.keys(): 
        result_file = output_dir / f"{model_name.lower()}_results.json"

        if result_file.exists(): 
            print(f"[Skip] {model_name} already completed: {result_file}")
            continue

        run_embedding_pipeline(
            model_name=model_name, 
            corpus=corpus, 
            queries=eval_queries, 
            top_k=100, 
            batch_size=64, 
            output_dir="results/scifact", 
        )

    print("\n" + "=" * 70) 
    print("All 6 models successfully benchmarked! Results are in results/scifact/")
    print("=" * 70) 

if __name__ == "__main__": 
    main() 