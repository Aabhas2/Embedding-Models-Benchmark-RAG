"""
Embedding pipeline for benchmarking embedding models on BEIR datasets with ChromaDB. 

Handles: 
- Loading SentenceTransformer models 
- Tracking model RAM footprint (psutil) 
- Adding model-specific query and passage prefixes 
- Batch embedding corpus documents into ChromaDB 
- Querying ChromaDB for top-K results with latency tracking 
- Saving output rankings to results/ for Phase 6 evaluation
"""

from chromadb.execution.expression import Val
from nltk.corpus import reuters
from datasets.naming import filepattern_for_dataset_split
from sys import getprofile
import json 
import os 
import time 
from pathlib import Path 
from typing import Any, Dict, List 

import chromadb 
import psutil 
import torch 
import numpy as np
from transformers import PreTrainedModel
from sentence_transformers import SentenceTransformer 
from tqdm import tqdm 

def _get_extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None): 
    if attention_mask.dim() == 3: 
        extended = attention_mask[:, None, :, :] 
    elif attention_mask.dim() == 2: 
        extended = attention_mask[:, None, None, :] 
    else: 
        raise ValueError(f"Wrong shape for attention mask: {attention_mask.shape}") 
    extended = extended.to(dtype=self.dtype) 
    return (1.0 - extended) * torch.finfo(self.dtype).min 

PreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask 

# Model configuration with HuggingFace identifiers and required prefixes 
MODELS_CONFIG: Dict[str, Dict[str, Any]] = {
    "MiniLM": {
        "hf_id": "sentence-transformers/all-MiniLM-L6-v2", 
        "query_prefix": "", 
        "doc_prefix": "", 
        "trust_remote_code": False, 
    }, 
    "BGE-small": {
        "hf_id": "BAAI/bge-small-en-v1.5", 
        "query_prefix": "Represent this sentence for searching relevant passages: ", 
        "doc_prefix": "", 
        "trust_remote_code": False, 
    }, 
    "BGE-base": {
        "hf_id": "BAAI/bge-base-en-v1.5", 
        "query_prefix": "Represent this sentence for searching relevant passages: ", 
        "doc_prefix": "", 
        "trust_remote_code": False, 
    }, 
    "E5-small": {
        "hf_id": "intfloat/e5-small-v2", 
        "query_prefix": "query: ", 
        "doc_prefix": "passage: ", 
        "trust_remote_code": False, 
    }, 
    "E5-base": {
        "hf_id": "intfloat/e5-base-v2", 
        "query_prefix": "query: ", 
        "doc_prefix": "passage: ", 
        "trust_remote_code": False, 
    }, 
    "Nomic": {
        "hf_id": "nomic-ai/nomic-embed-text-v1", 
        "query_prefix": "search_query: ", 
        "doc_prefix": "search_document: ", 
        "trust_remote_code": True, 
    }, 
}

def get_process_memory_mb() -> float: 
    # Returns current process RAM usage in Megabytes. 
    process = psutil.Process(os.getpid()) 
    return process.memory_info().rss / (1024*1024) 

def summarize_latency_ms(values: List[float]) -> Dict[str, float]:
    if not values:
        raise ValueError("Cannot summarize an empty latency series")

    return {
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }

def get_model_size_mb(model: SentenceTransformer) -> float: 
    # Calculates exact model parameter size in Megabytes from tensor buffers. 
    param_size = sum(p.numel() * p.element_size() for p in model.parameters()) 
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers()) 
    return (param_size + buffer_size) / (1024 * 1024) 

def run_embedding_pipeline(
    model_name: str, 
    corpus: Dict[str, Dict[str, str]], 
    queries: Dict[str, str], 
    top_k: int = 100, 
    batch_size: int = 64, 
    output_dir: str = "results/scifact", 
) -> Dict[str, Any]: 
    """
    Runs the full embed-index-retrieve pipeline for a single model. 

    Parameters 
    ---------- 
    model_name : str 
        Key from MODELS_CONFIG (e.g., "MiniLM', 'BGE-small) 
    corpus : dict 
        {doc_id: {"title": str, "text": str}} 
    queries : dict 
        {query_id: query_text} 
    top_k : int 
        Number of top documents to retrieve per query (default 100) 
    batch_size : int 
        Batch size for document encoding (default 64) 
    output_dir : str 
        Directory to save results JSON 

    Returns 
    -------- 
    dict containing: 
        - "model_name": str 
        - "memory_mb": float (RAM consumed by model) 
        - "avg_latency_ms": float (average query time in ms) 
        - "latency_summary_ms": mean, median, and p95 for query encoding,
          vector search, and total query latency
        - "query_latencies_ms": per-query encoding, search, and total times
        - "results": {query_id: [doc_id_1, doc_id_2, ...]}
    """
    config = MODELS_CONFIG[model_name]
    print(f"\n{'='*70}")
    print(f"Starting Pipeline for: {model_name} ({config['hf_id']})") 
    print(f"\n{'='*70}")

    # 1. Track memory before & after loading model 
    mem_before = get_process_memory_mb() 
    model = SentenceTransformer(
        config["hf_id"], 
        trust_remote_code=config["trust_remote_code"] 
    )
    # Warm up forward pass so PyTorch initializes MPS / buffers 
    _ = model.encode(["warmup"], show_progress_bar=False) 
    mem_after = get_process_memory_mb() 

    model_param_size_mb = get_model_size_mb(model) 
    ram_delta_mb = max(0.0, mem_after - mem_before)  
    print(f"[Model Size] Parameter size: {model_param_size_mb:.2f} MB") 
    print(f"[Process RAM] RSS increase: {ram_delta_mb:2f} MB")

    # 2. Prepare Corpus documents with prefixes 
    doc_ids = list(corpus.keys()) 
    prefix = config["doc_prefix"] 
    # Combine title and text (standard BEIR format), prepending prefix 
    formatted_docs = [
        f"{prefix}{corpus[did].get('title', '')} {corpus[did].get('text', '')}".strip()  
        for did in doc_ids 
    ]

    # 3. Initialize Ephemeral ChromaDB Client & Collection 
    chroma_client = chromadb.Client() 
    # Unique collection name per run 
    collection_name = f"{model_name.lower().replace('-', '_')}_benchmark" 
    try: 
        chroma_client.delete_collection(collection_name) 
    except Exception: 
        pass 

    collection = chroma_client.create_collection(
        name=collection_name, 
        metadata={"hnsw:space": "cosine"} 
    )

    # 4. Batch Embed Documents and Add to ChromaDB 

    print(f"[Indexing] Embedding {len(formatted_docs)} documents (batch size {batch_size})...") 
    for i in tqdm(range(0, len(formatted_docs), batch_size), desc="Indexing Corpus"): 
        batch_docs = formatted_docs[i : i + batch_size] 
        batch_ids = doc_ids[i : i + batch_size]

        batch_embeddings = model.encode(
            batch_docs, 
            batch_size=batch_size, 
            show_progress_bar=False, 
            normalize_embeddings=True, 
        ).tolist() 

        collection.add(
            ids=batch_ids, 
            embeddings=batch_embeddings,
        )

    # 5. Query Embedding & Retrieval with Latency Tracking 
    if not queries:
        raise ValueError("Cannot measure latency without queries")

    q_prefix = config["query_prefix"]
    warmup_query = f"{q_prefix}{next(iter(queries.values()))}"
    warmup_embedding = model.encode(
        [warmup_query],
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()
    collection.query(query_embeddings=warmup_embedding, n_results=top_k)

    results: Dict[str, List[str]] = {}
    query_latencies_ms: Dict[str, Dict[str, float]] = {}
    query_encoding_times: List[float] = []
    vector_search_times: List[float] = []
    total_latencies: List[float] = []

    for qid, qtext in tqdm(queries.items(), desc="Evaluating Queries"):
        formatted_query = f"{q_prefix}{qtext}"

        encode_start = time.perf_counter()
        query_embedding = model.encode(
            [formatted_query],
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()
        query_encoding_ms = (time.perf_counter() - encode_start) * 1000

        search_start = time.perf_counter()
        query_res = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
        )
        vector_search_ms = (time.perf_counter() - search_start) * 1000

        total_ms = query_encoding_ms + vector_search_ms
        query_encoding_times.append(query_encoding_ms)
        vector_search_times.append(vector_search_ms)
        total_latencies.append(total_ms)

        query_latencies_ms[qid] = {
            "query_encoding_ms": query_encoding_ms,
            "vector_search_ms": vector_search_ms,
            "total_ms": total_ms,
        }

        retrieved_ids = query_res["ids"][0] if query_res["ids"] else []
        results[qid] = retrieved_ids

    latency_summary_ms = {
        "query_encoding": summarize_latency_ms(query_encoding_times),
        "vector_search": summarize_latency_ms(vector_search_times),
        "total": summarize_latency_ms(total_latencies),
    }

    avg_latency_ms = latency_summary_ms["total"]["mean_ms"]
    print(
        f"[Latency] Total median: "
        f"{latency_summary_ms['total']['median_ms']:.2f} ms; "
        f"p95: {latency_summary_ms['total']['p95_ms']:.2f} ms"
    )

    # 6. Save Pipeline Output 
    output_path = Path(output_dir) 
    output_path.mkdir(parents=True, exist_ok=True) 
    file_path = output_path / f"{model_name.lower()}_results.json" 

    payload = {
        "model_name": model_name, 
        "hf_id": config["hf_id"], 
        "model_size_mb": round(model_param_size_mb, 2), 
        "ram_delta_mb": round(ram_delta_mb, 2), 
        "avg_latency_ms": round(avg_latency_ms, 2), 
        "latency_summary_ms": latency_summary_ms,
        "query_latencies_ms": query_latencies_ms,
        "results": results, 
    }

    with open(file_path, "w", encoding="utf-8") as f: 
        json.dump(payload, f, indent=2) 

    print(f"[Done] Saved results to: {file_path}") 
    return payload 