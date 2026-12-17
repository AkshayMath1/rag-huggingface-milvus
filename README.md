# Domain-Specific RAG over HuggingFace Documentation

A question-answering assistant for support engineers. It finds the right HuggingFace documentation snippets **by meaning**, answers **only from those snippets**, says *"I don't have enough information"* when the docs don't cover a question, and is **measured** with retrieval metrics and an LLM-as-a-judge (Opik).

**Stack:** Milvus Lite (vector DB) · BGE-small-en-v1.5 (embeddings) · Qwen2-1.5B-Instruct (LLM) · Opik + Gemini 2.5 Flash (evaluation) · runs locally on a 6 GB laptop GPU.

## Results

| Area | Result |
|---|---|
| Retrieval (18 labelled questions) | hit@1 **0.833** · hit@3 **0.944** · MRR@10 **0.87** |
| Guardrails | **6 / 6** out-of-scope questions refused · **0 / 18** in-scope questions wrongly refused |
| Opik, in-scope answers | Answer Relevance **0.878** (higher is better) · Hallucination **0.111** (lower is better) |
| Failure diagnosis | 14 good · 6 correct refusals · 3 generation hallucinations · 1 retrieval miss |
| Latency | retrieval ≈ 25 ms · answer ≈ 4 s |
| Hardware | 3.55 GB peak GPU memory (RTX 3050 6 GB laptop) |

## Pipeline

```
INDEXING (once)
500 HF docs ─▶ sliding-window chunks ─▶ BGE-small vectors ─▶ Milvus collection
               1000 chars, 200 overlap   384-d, normalized     id | vector | text | source

QUERYING (every question)
question ─▶ BGE vector ─▶ Milvus top-3 search (IP) ─▶ guardrail 1: best score < 0.65? ─▶ refuse
                                                            │ no
                                                            ▼
             answer ◀── Qwen2-1.5B-Instruct ◀── prompt = rules + numbered sources + question
                         (guardrail 2: the prompt tells the LLM to refuse if the context is insufficient)
EVALUATION
(question, answer, retrieved context) ─▶ Opik AnswerRelevance + Hallucination (Gemini judge)
```

## What the notebook covers

1. **Data loading:** profile of the 500 pages (length, source repositories).
2. **Chunking:** sliding window (1000 / 200) with edge-case tests and full source lineage (`chunk_id`, `source`).
3. **Embeddings:** batched, normalized BGE vectors (inner product = cosine); token-length check against the 512-token limit.
4. **Milvus:** explicit schema, FLAT index with IP metric, Strong consistency, batched insert, `flush()` (search 984 ms → 12 ms), round-trip and persistence tests, comparison with FAISS / ChromaDB / pgvector.
5. **Retrieval evaluation:** labelled set of 24 questions (18 in scope, 6 out of scope), hit@k and MRR, score-threshold tuning, and a chunk-size experiment (500 / 1000 / 1500).
6. **Grounded generation:** chat template, greedy decoding, two guardrails, out-of-scope tests.
7. **Opik evaluation:** Answer Relevance and Hallucination for every answer, then a rule-based diagnosis that separates **retrieval** failures from **generation** failures.
8. **Latency and trade-offs:** per-stage timing, GPU memory, design-decision table, conclusion and next steps.

## Key findings

- **Retrieval is strong; the small LLM is the weak link.** 3 of the 4 problem answers came from generation (the 1.5B model filling in general knowledge or following the wrong chunk).
- **The one retrieval miss came from dirty data.** The "Create an Endpoint" page ranked 60th because 38–63 % of each chunk was image markup and URLs, which diluted its embedding.
- **Chunk size was chosen with an experiment.** 1500-character chunks had a higher MRR, but 27.7 % of them exceed BGE's 512-token input (their ends are never embedded), compared with 3.6 % at 1000.
- **Two guardrails are needed.** The score threshold stops clearly unrelated questions for free. Technical out-of-scope questions (NGINX, TRL) score above it, so the prompt rule catches them.

## How to run

```bash
# 1. Create an environment (Python 3.11) and install the dependencies
python -m venv venv
venv\Scripts\activate                # Linux / macOS: source venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # GPU build
pip install -r requirements.txt

# 2. Add your keys
copy .env.example .env               # Linux / macOS: cp .env.example .env
#    then edit .env (only GOOGLE_API_KEY is needed for the Opik judge)

# 3. Open the notebook and run all cells
jupyter notebook RAG_HuggingFace_Milvus_Akshay_Math.ipynb
```

- A full run takes about 15 minutes on an RTX 3050. The first run also downloads the dataset and models (about 3.5 GB).
- The Milvus database (`hf_docs_milvus.db/`) is created by the notebook and is not stored in the repo.
- Opik judge scores can vary slightly between runs, because the judge is itself an LLM. Retrieval and greedy generation are deterministic.

## Repository contents

| File | Purpose |
|---|---|
| `RAG_HuggingFace_Milvus_Akshay_Math.ipynb` | the full pipeline, with saved outputs and an interpretation after every step |
| `rag_eval_results.csv` | per-question answers, judge scores and timings from the saved run |
| `requirements.txt` | package versions used for the saved run |
| `.env.example` | template for the API keys (never commit `.env`) |

## Next steps

Strip HTML and image markup before embedding · heading-aware chunking · cross-encoder re-ranker · hybrid BM25 + vector search · a stronger or quantized LLM · index all 2,647 pages · a larger test set with reference answers.

## Dataset

[`m-ric/huggingface_doc`](https://huggingface.co/datasets/m-ric/huggingface_doc): HuggingFace documentation pages (the first 500 of 2,647 are indexed).
