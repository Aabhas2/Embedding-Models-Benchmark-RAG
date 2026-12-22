# Embedding Models for Retrieval: A Benchmark on SciFact and NFCorpus

A reproducible comparison of six open-source embedding models and a BM25 baseline for the retrieval step of a Retrieval-Augmented Generation (RAG) system. All systems are evaluated on two [BEIR](https://github.com/beir-cellar/beir) datasets from different domains, with bootstrap 95% confidence intervals, a controlled latency measurement, and a small end-to-end RAG demo on top of the best model.

- **Systems:** BGE-small, BGE-base, E5-small, E5-base, MiniLM, Nomic, BM25
- **Datasets:** SciFact (scientific claim verification), NFCorpus (medical and nutrition)
- **Metrics:** NDCG@10, Recall@K, Precision@K, MRR@K, query latency (median, p95), loaded model tensor size

> **Try it:** See [RAG demo](#rag-demo) for setup and run instructions.

---

## Key findings

1. **BGE-base has the highest NDCG@10 point estimate on both datasets** (0.740 on SciFact and 0.369 on NFCorpus). Its lead over E5-base is small: the paired 95% CI for the difference includes zero on SciFact and only just excludes zero on NFCorpus (see [Statistical comparison](#statistical-comparison-bge-base-vs-e5-base)).
2. **BGE-small gives the best quality for its cost.** Compared with BGE-base it is 70% smaller and about 35% faster at the median, while NDCG@10 drops by 3.7% (SciFact) and 7.7% (NFCorpus) in relative terms.
3. **Base models beat small models of the same family on both datasets.** The NDCG@10 gaps are 0.028 to 0.032 in every case. These are point estimates; paired intervals were computed only for BGE-base vs E5-base.
4. **MiniLM is the fastest and lowest-scoring dense model.** On SciFact it does not beat BM25 on NDCG@10 or MRR@10, so a 2.5x median-latency advantage over BGE-base comes with a clear quality cost.
5. **BM25 is a strong baseline at the top of the ranking, and weaker at depth.** On NFCorpus its Recall@100 (0.233) is far below every dense model (0.296 to 0.328). On SciFact it is within reach of the weaker dense models at rank 10 but trails at rank 100 (0.873 vs 0.921 to 0.967).
6. **Bigger is not always better.** Nomic is the largest (522 MB) and slowest dense model, yet it ranks fourth on SciFact and third on NFCorpus.

---

## Contents

- [Embedding Models for Retrieval: A Benchmark on SciFact and NFCorpus](#embedding-models-for-retrieval-a-benchmark-on-scifact-and-nfcorpus)
  - [Key findings](#key-findings)
  - [Contents](#contents)
  - [Systems compared](#systems-compared)
  - [Datasets](#datasets)
  - [Results](#results)
    - [SciFact (300 queries)](#scifact-300-queries)
    - [NFCorpus (323 queries)](#nfcorpus-323-queries)
    - [Reading the confidence intervals](#reading-the-confidence-intervals)
    - [Statistical comparison: BGE-base vs E5-base](#statistical-comparison-bge-base-vs-e5-base)
    - [Figures](#figures)
  - [Latency](#latency)
    - [Results](#results-1)
    - [Methodology](#methodology)
    - [Limitation: each latency figure is from a single run](#limitation-each-latency-figure-is-from-a-single-run)
  - [Practical recommendations](#practical-recommendations)
  - [RAG demo](#rag-demo)
  - [Architecture and methodology](#architecture-and-methodology)
  - [Setup and reproduction](#setup-and-reproduction)
  - [Repository structure](#repository-structure)
  - [Scope and limitations](#scope-and-limitations)
  - [Possible extensions](#possible-extensions)
  - [Acknowledgements](#acknowledgements)
  - [License](#license)

---

## Systems compared

| System | Hugging Face ID | Loaded tensor size (MB) | Query prefix | Document prefix |
| --- | --- | --- | --- | --- |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2` | 86.7 | none | none |
| BGE-small | `BAAI/bge-small-en-v1.5` | 127.3 | `Represent this sentence for searching relevant passages: ` | none |
| BGE-base | `BAAI/bge-base-en-v1.5` | 417.7 | `Represent this sentence for searching relevant passages: ` | none |
| E5-small | `intfloat/e5-small-v2` | 127.3 | `query: ` | `passage: ` |
| E5-base | `intfloat/e5-base-v2` | 417.7 | `query: ` | `passage: ` |
| Nomic | `nomic-ai/nomic-embed-text-v1` | 521.6 | `search_query: ` | `search_document: ` |
| BM25 | `rank_bm25.BM25Okapi` | not applicable | not applicable | not applicable |

Each model gets the prefixes recommended on its model card, since omitting them silently lowers scores for E5 and Nomic. Tensor size is the sum of the loaded model's parameter and buffer tensor bytes; it is not the download size or peak process memory.

BM25 uses `rank_bm25` with default parameters, a lower-cased regex tokenizer (`\b\w+\b`), and no stemming or stop-word removal. Its numbers can therefore differ from BM25 results reported with Elasticsearch or Pyserini.

---

## Datasets

Both datasets come from BEIR and use the official test split. Only queries that have test relevance judgments are evaluated.

| | SciFact | NFCorpus |
| --- | --- | --- |
| Domain | Scientific claim verification | Medical and nutrition |
| Corpus size | 5,183 documents | 3,633 documents |
| Evaluated queries | 300 | 323 |
| Relevance labels | Binary (0/1) | Graded (0/1/2) |
| Avg. relevant docs per query | 1.13 (max 5) | 38.19 (max 475) |
| Avg. document length | 201.8 words | 221.0 words |
| Query style | Full-sentence claims (about 12.5 words) | Short keyword-style queries (about 3.3 words, averaged over all NFCorpus queries) |

The two datasets stress different things. SciFact has almost one correct answer per query, so Recall@10 is high and Precision@10 is capped near 0.11. NFCorpus has dozens of relevant documents per query, so Recall@10 is naturally low and Precision@10 is much higher. **NDCG@10 is the headline metric for both**, because it accounts for rank and graded relevance.

---

## Results

All values below come from `results/<dataset>/scores.csv` and `results/<dataset>/bootstrap_ci.csv`. Brackets show the bootstrap 95% confidence interval (10,000 resamples over queries, seed 42). Rows are sorted by NDCG@10. The full tables, including Precision@10/100 and NDCG@100, are in the CSV files.

### SciFact (300 queries)

| System | NDCG@10 [95% CI] | Recall@10 [95% CI] | MRR@10 | Recall@100 |
| --- | --- | --- | --- | --- |
| **BGE-base** | **0.740** [0.700, 0.780] | **0.874** [0.837, 0.910] | **0.703** | **0.967** |
| E5-base | 0.719 [0.677, 0.761] | 0.846 [0.806, 0.885] | 0.684 | 0.963 |
| BGE-small | 0.713 [0.669, 0.756] | 0.836 [0.794, 0.877] | 0.682 | 0.942 |
| Nomic | 0.701 [0.657, 0.744] | 0.828 [0.785, 0.869] | 0.670 | 0.921 |
| E5-small | 0.688 [0.643, 0.732] | 0.806 [0.761, 0.849] | 0.658 | 0.928 |
| BM25 | 0.652 [0.606, 0.696] | 0.774 [0.727, 0.818] | 0.619 | 0.873 |
| MiniLM | 0.642 [0.596, 0.688] | 0.780 [0.733, 0.826] | 0.601 | 0.922 |

### NFCorpus (323 queries)

| System | NDCG@10 [95% CI] | Recall@10 [95% CI] | MRR@10 | Recall@100 |
| --- | --- | --- | --- | --- |
| **BGE-base** | **0.369** [0.334, 0.405] | **0.173** [0.148, 0.199] | **0.562** | **0.328** |
| E5-base | 0.355 [0.320, 0.389] | 0.168 [0.143, 0.195] | 0.558 | 0.316 |
| Nomic | 0.349 [0.313, 0.385] | 0.166 [0.141, 0.194] | 0.534 | 0.302 |
| BGE-small | 0.341 [0.306, 0.376] | 0.159 [0.134, 0.185] | 0.529 | 0.310 |
| E5-small | 0.323 [0.289, 0.357] | 0.157 [0.132, 0.184] | 0.521 | 0.296 |
| MiniLM | 0.315 [0.282, 0.348] | 0.153 [0.129, 0.179] | 0.505 | 0.314 |
| BM25 | 0.306 [0.273, 0.341] | 0.152 [0.127, 0.180] | 0.509 | 0.233 |

### Reading the confidence intervals

With only 300 to 323 queries, the intervals are wide (about ±0.04 for NDCG@10 on SciFact and ±0.035 on NFCorpus), and **most neighbouring systems overlap**. Concretely:

- The ordering of the top few systems is suggestive, not conclusive. For example, E5-base, BGE-small and Nomic have overlapping intervals on both datasets.
- Overlapping intervals are only a rough guide. The correct test is a paired comparison on the same queries, which this project computed for one pair only (below).
- The larger gaps, such as BGE-base against MiniLM or BM25, are more likely to be real. They were not formally tested with a paired interval.

### Statistical comparison: BGE-base vs E5-base

Paired bootstrap over queries (same resampled queries for both systems). Difference is BGE-base minus E5-base.

| Dataset | Metric | Difference | 95% CI | Excludes zero? |
| --- | --- | --- | --- | --- |
| SciFact | NDCG@10 | +0.021 | [-0.003, +0.045] | No |
| SciFact | Recall@10 | +0.028 | [-0.002, +0.059] | No |
| NFCorpus | NDCG@10 | +0.015 | [+0.001, +0.028] | Barely |
| NFCorpus | Recall@10 | +0.005 | [-0.006, +0.015] | No |

BGE-base is ahead in every case, but the evidence that it is truly better than E5-base is weak on SciFact and marginal on NFCorpus.

### Figures

Charts are generated per dataset in `results/<dataset>/figures/`.

| | SciFact | NFCorpus |
| --- | --- | --- |
| Recall@10 with 95% CI | ![SciFact Recall@10 with confidence intervals](results/scifact/figures/recall_at_10.png) | ![NFCorpus Recall@10 with confidence intervals](results/nfcorpus/figures/recall_at_10.png) |
| Model size vs NDCG@10 | ![SciFact model size vs NDCG@10](results/scifact/figures/model_size_vs_ndcg10.png) | ![NFCorpus model size vs NDCG@10](results/nfcorpus/figures/model_size_vs_ndcg10.png) |
| Query latency (median and p95) | ![SciFact query latency](results/scifact/figures/query_latency_median_p95.png) | ![NFCorpus query latency](results/nfcorpus/figures/query_latency_median_p95.png) |
| Paired NDCG@10 difference | ![SciFact paired NDCG@10 difference](results/scifact/figures/paired_ndcg10_difference.png) | ![NFCorpus paired NDCG@10 difference](results/nfcorpus/figures/paired_ndcg10_difference.png) |

---

## Latency

### Results

Per-query latency from a dedicated timing run (`--latency-run`), 300 queries on SciFact and 323 on NFCorpus, one query at a time. Median and p95 are of the total per-query time. For embedding models, total = query encoding + vector search.

| System | SciFact median / p95 (ms) | NFCorpus median / p95 (ms) | Encode median (ms, SciFact) | Search median (ms, SciFact) |
| --- | --- | --- | --- | --- |
| BM25 | 6.08 / 10.63 | 1.21 / 2.98 | not applicable | not applicable |
| MiniLM | 3.99 / 4.87 | 4.25 / 4.85 | 3.15 | 0.84 |
| BGE-small | 6.37 / 7.09 | 5.91 / 6.37 | 5.57 | 0.81 |
| E5-small | 6.40 / 7.03 | 6.51 / 6.99 | 5.55 | 0.86 |
| E5-base | 9.79 / 11.10 | 8.83 / 10.06 | 8.52 | 1.27 |
| BGE-base | 9.97 / 11.24 | 9.06 / 10.41 | 8.77 | 1.18 |
| Nomic | 10.95 / 13.78 | 10.68 / 15.45 | 9.62 | 1.32 |

Query encoding dominates: vector search over a few thousand documents takes about 1 ms for every model, so latency is almost entirely determined by model size.

### Methodology

- **Separate timing run.** Accuracy and latency come from different runs of the pipeline. Timing results are written to `results/<dataset>/latency/` so they never overwrite the accuracy rankings.
- **Warm-up.** One untimed query (encoding plus search) runs before timing starts, so model initialisation and first-call overhead are excluded.
- **Single-query mode.** Queries are issued one at a time with `time.perf_counter()`, mimicking an interactive RAG request, not batched throughput.
- **What is timed.** For embedding models: query encoding, then a ChromaDB top-100 search, timed separately and summed. For BM25: tokenisation, scoring all documents, and sorting to the top 100, as one block.
- **Statistics.** Median and p95 are reported because they are robust to occasional slow queries. The mean is also stored in the JSON files.
- **Hardware.** Hardware details were not recorded for these runs, which limits exact latency reproducibility. Rerun the timing commands on your target machine before comparing absolute latency.

### Limitation: each latency figure is from a single run

Every latency number comes from **one run per system per dataset**. There are no repeated runs, so there is no run-to-run confidence interval, and small differences should not be over-read.

The project's own data shows how much a single run can move. Mean latency from the original accuracy run versus the dedicated latency run:

| System | Dataset | Accuracy-run mean (ms) | Latency-run mean (ms) |
| --- | --- | --- | --- |
| Nomic | SciFact | 23.78 | 11.59 |
| MiniLM | NFCorpus | 7.93 | 4.27 |
| BGE-base | SciFact | 9.97 | 10.16 |
| MiniLM | SciFact | 4.19 | 4.20 |

Some systems are stable between runs and others differ by up to about 2x, which is why the latency table uses the dedicated run only and why these numbers are best read as **rough tiers** (MiniLM, then small models, then base models, then Nomic), not precise rankings. Treat gaps under roughly 1 to 2 ms, such as BGE-small vs E5-small or E5-base vs BGE-base, as ties.

Two further caveats:

- **BM25 is not comparable like-for-like.** `rank_bm25` is a pure-Python implementation and the ranking step sorts all documents in Python. The number reflects this specific implementation, and its cost scales with corpus size (hence 6.08 ms on SciFact vs 1.21 ms on NFCorpus). A production BM25 engine would be much faster.
- **Index size is small.** With 3.6k to 5.2k documents, vector search is nearly free. On a corpus orders of magnitude larger, search time would matter more and the ranking of systems could change.

Memory: loaded tensor size (above) is the size metric used in the table; it does not represent peak inference memory. The per-process RSS delta recorded in the JSON files (`ram_delta_mb`) is **not reliable for comparing models**, because all models are loaded one after another in the same Python process and allocator reuse makes the deltas inconsistent (for example, MiniLM shows about 146 MB while the larger BGE-base shows about 9 MB). It is not used in any conclusion.

---

## Practical recommendations

These follow from the two datasets above and should be re-checked on your own data.

| If you need | Consider | Why |
| --- | --- | --- |
| Best retrieval quality point estimate | **BGE-base** | Highest NDCG@10 and Recall@10 point estimates on both datasets, though its edge over E5-base is not conclusive on SciFact |
| Best quality/size/latency trade-off in this benchmark | **BGE-small** | About 70% smaller and 35% faster than BGE-base for a 3.7% to 7.7% relative NDCG@10 drop |
| Lowest dense-model latency or tensor size | MiniLM | Fastest and smallest dense model, but the lowest-scoring dense model; compare against BM25 first |
| No GPU, tiny index, keyword-heavy queries | BM25 | Competitive at rank 10 and needs no model, but recall at depth is clearly lower |
| A re-ranking pipeline that needs high recall at rank 100 | BGE-base or E5-base | Highest Recall@100 on both datasets |

Nomic did not justify its size and latency on these datasets, though this result may not carry over to long documents, which it is designed to handle.

---

## RAG demo

`src/rag_demo.py` is a small command-line RAG system built on the best-performing model.

1. A persistent ChromaDB index holds the 5,183 SciFact documents embedded with BGE-base (built on first run, stored in `data/chroma_bge_base`).
2. Your question is embedded with the BGE query prefix and the top 3 documents are retrieved.
3. The documents are passed as context to a **local LLM through Ollama** (`qwen2.5vl:7b`), with a system prompt that tells it to answer only from the context, cite document IDs, say when the evidence is insufficient, and **flag when the context contradicts the question's premise**.
4. The answer is printed together with the retrieved sources.

```bash
ollama pull qwen2.5vl:7b
uv run python -m src.rag_demo
```

Install [Ollama](https://ollama.com/download) and start its local service before running the demo. Inference runs locally and needs no API key; initial dataset and model downloads require internet access. The model name is set in `src/rag_demo.py` and can be changed to another chat model available in your Ollama install.

---

## Architecture and methodology

```mermaid
flowchart LR
    A["BEIR dataset: corpus, queries, relevance labels"] --> B["Embed corpus (6 models, normalised vectors)"]
    B --> C[("ChromaDB, cosine HNSW index")]
    A --> D["BM25 index (rank_bm25)"]
    Q["Test queries"] --> E["Encode query with model-specific prefix"]
    E --> C
    Q --> D
    C --> F["Top-100 ranking per query"]
    D --> F
    F --> G["Metrics: NDCG, Recall, Precision, MRR"]
    G --> H["Bootstrap 95% CIs"]
    G --> I["Charts"]
    C -. best model .-> J["RAG demo: retrieve top 3, answer with local LLM"]
```

**Pipeline per model.** Documents are formed as `title + text` (plus the model's document prefix) and embedded in batches of 64 with L2-normalised outputs. Vectors are stored in a fresh in-memory ChromaDB collection configured with cosine distance (`hnsw:space = cosine`), using default HNSW settings. Each test query is encoded with the model's query prefix and the top 100 results are saved to `results/<dataset>/<model>_results.json`.

**Metrics** (`src/evaluation.py`).
- Recall@K, Precision@K and MRR@K are implemented from scratch. A document counts as relevant if its label is greater than 0. Recall@K is the fraction of a query's relevant documents found in the top K, and Precision@K divides hits by K. MRR is the reciprocal rank of the first relevant result, or 0 if none appears in the top K.
- NDCG@K uses BEIR's `EvaluateRetrieval`, so graded NFCorpus labels (0/1/2) are respected and the numbers follow the standard BEIR definition.
- Scores are averaged over queries.

**Confidence intervals** (`src/bootstrap_ci.py`). Queries are resampled with replacement 10,000 times (seed 42), and the 2.5th and 97.5th percentiles of the resampled mean give the interval. The same resampled query indices are used for every system, which also makes the paired BGE-base vs E5-base difference valid. The script checks that per-query NDCG@10 means match BEIR's aggregate NDCG and that per-query Recall@10 means match this project's aggregate Recall calculation within `2e-5`. It also checks that each system has exactly one row in the score table.

**Chunking.** `src/chunking.py` provides fixed-size (with overlap) and sentence-based chunking. The BEIR corpora are not chunked in the benchmark; see [Scope and limitations](#scope-and-limitations).

---

## Setup and reproduction

**Requirements:** Python 3.13 or newer and [uv](https://docs.astral.sh/uv/). Ollama is needed only for the RAG demo. The first run downloads the embedding models from Hugging Face, and the Nomic model runs custom code (`trust_remote_code=True`), so review it if that matters to you.

```bash
git clone https://github.com/Aabhas2/Embedding-Models-Benchmark-RAG.git
cd Embedding-Models-Benchmark-RAG
uv sync
```

**1. Download the datasets** into `data/beir/`:

```bash
uv run python -c "from beir import util; util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip', 'data/beir')"
uv run python -c "from beir import util; util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip', 'data/beir')"
```

**2. Run the full benchmark for each dataset.** Replace `scifact` with `nfcorpus` to repeat for the second dataset. Run everything from the repository root.

```bash
# Accuracy runs: top-100 rankings for six embedding models and BM25
uv run python run_benchmark.py --dataset scifact
uv run python -m src.bm25_baseline --dataset scifact

# Metrics (writes results/scifact/scores.csv)
uv run python evaluate_benchmark.py --dataset scifact

# Bootstrap confidence intervals (writes results/scifact/bootstrap_ci.csv)
uv run python -m src.bootstrap_ci --dataset scifact

# Dedicated latency runs (writes results/scifact/latency/)
uv run python run_benchmark.py --dataset scifact --latency-run
uv run python -m src.bm25_baseline --dataset scifact --latency-run

# Charts (writes results/scifact/figures/)
uv run python -m src.visualizations --dataset scifact
```

Notes:
- `run_benchmark.py` skips models whose result file already exists, so an interrupted run can be resumed. Delete a result file to recompute it.
- The evaluation, bootstrap and chart steps need all seven systems present and will stop with a clear error otherwise.
- Charts need the latency runs to exist first.
- Use the same model and dependency versions for comparable ranking results; latency varies with hardware.

**3. (Optional) Run the RAG demo**, as described [above](#rag-demo).

---

## Repository structure

```
.
├── run_benchmark.py          # embed corpus + retrieve, for all six models
├── evaluate_benchmark.py     # compute Recall, Precision, MRR, NDCG -> scores.csv
├── src/
│   ├── embeddings.py         # model configs, prefixes, ChromaDB pipeline, timing
│   ├── bm25_baseline.py      # BM25 baseline and timing
│   ├── evaluation.py         # metric implementations
│   ├── bootstrap_ci.py       # bootstrap and paired confidence intervals
│   ├── visualizations.py     # figures
│   ├── chunking.py           # fixed-size and sentence-based chunkers
│   └── rag_demo.py           # CLI RAG demo (ChromaDB + Ollama)
├── notebooks/                # dataset exploration (SciFact, NFCorpus)
├── results/
│   ├── scifact/              # scores.csv, bootstrap_ci.csv, *_results.json,
│   │   ├── latency/          #   latency/ timing runs, figures/
│   │   └── figures/
│   └── nfcorpus/             # same layout
└── data/                     # downloaded datasets and Chroma index (not tracked)
```

After running the benchmark, the `*_results.json` files hold the full top-100 rankings for every query, so metrics and charts can be recomputed without re-embedding. These generated ranking and latency JSON files are ignored by Git; the score tables, bootstrap intervals, and figures shown above are tracked.

---

## Scope and limitations

**What this study covers.** Seven retrieval systems on two English BEIR datasets, evaluated at the document level with standard ranking metrics, plus a demo that shows the best model inside a working RAG loop.

**What it does not cover.**

- **Two datasets only.** SciFact and NFCorpus are small and domain-specific. Rankings may differ on other domains, longer documents, other languages, or your own data.
- **Chunking is not part of the benchmark.** BEIR documents (about 200 words on average) are embedded whole, so chunking could not influence the results. The chunking module is implemented but not evaluated here. Many real RAG corpora need chunking, and the best model can change once documents exceed the model's input length.
- **Retrieval quality, not answer quality.** The RAG demo is a qualitative demonstration. Generation quality, faithfulness and citation accuracy were not measured.
- **Statistical power is limited.** With about 300 queries per dataset the intervals are wide. Only BGE-base vs E5-base was tested with a paired interval, so other pairwise differences are not formally tested.
- **Latency is single-run and hardware-specific.** See [Latency](#limitation-each-latency-figure-is-from-a-single-run). The numbers describe CPU/accelerator query encoding of one query at a time on one machine, not production throughput, GPU batching or a networked vector database.
- **Small indexes.** Approximate-nearest-neighbour behaviour at millions of vectors is not tested.
- **Default hyperparameters.** No tuning of BM25 parameters, HNSW settings, prefixes or batch size was done. Embedding models were used as published, at their default maximum sequence lengths and in fp32.
- **BM25 implementation.** A simple pure-Python BM25 without stemming or stop-word handling, so it is a floor for lexical retrieval, not a ceiling.
- **Memory.** Loaded tensor size is reported; it is not peak inference memory. Process memory measurements were not comparable across models (see [Latency](#latency)).
- **Randomness and reproducibility.** The bootstrap uses seed 42 for resampling. That seed does not control hardware- or library-level variation in model inference or vector indexing.

---

## Possible extensions

- Add paired bootstrap tests for every system pair, and report significance in the main tables.
- Repeat the latency runs several times (and on a second machine) to report run-to-run variation.
- Evaluate on a chunked corpus of longer documents, for example API or technical documentation, comparing chunk sizes and strategies.
- Add a reranker stage and a hybrid BM25 plus dense retrieval baseline.
- Measure end-to-end answer quality for the RAG demo.

---

## Acknowledgements

- Datasets and evaluation tooling: [BEIR](https://github.com/beir-cellar/beir) (Thakur et al., 2021).
- Models: [BGE](https://huggingface.co/BAAI/bge-base-en-v1.5), [E5](https://huggingface.co/intfloat/e5-base-v2), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Nomic Embed](https://huggingface.co/nomic-ai/nomic-embed-text-v1).
- Libraries: Sentence-Transformers, ChromaDB, rank_bm25, Ollama.

## License

No `LICENSE` file is currently included, so this repository does not specify reuse terms. Add a license before publishing or redistributing the project.