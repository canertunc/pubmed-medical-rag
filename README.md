# Medical RAG System

A source-cited medical question-answering system running on a corpus of PubMed articles.

---

## 📁 Folder Structure

```
.
├── medical_terms.csv
├── main.py
├── requirements.txt
├── .env
├── .env.example
│
├── config/
│   └── settings.py
│
├── models/
│   └── article.py
│
├── utils/
│   ├── rate_limiter.py
│   └── logger.py
│
├── data_pipeline/
│   ├── interfaces.py
│   ├── pubmed_client.py
│   ├── article_parser.py
│   ├── deduplicator.py
│   ├── corpus_exporter.py
│   └── pipeline.py
│
├── rag/
│   ├── interfaces.py
│   ├── context_builder.py
│   ├── gemini_generator.py
│   ├── rag_pipeline.py
│   ├── judge_interfaces.py
│   ├── groundedness_judge.py
│   ├── retrieval_judge.py
│   └── judged_rag_pipeline.py
│
├── retrieval/
│   ├── interfaces.py
│   ├── corpus_loader.py
│   ├── bm25_retriever.py
│   ├── semantic_retriever.py
│   ├── rrf_retriever.py
│   ├── reranker.py
│   ├── queries.py
│   └── evaluator.py
│
└── output/
    ├── corpus.json
    ├── evaluation_results.json
    ├── rag_results.json
    ├── bonus_evaluation_results.json
    └── bonus_rag_results.json
```

---

## ⚙️ Setup & Usage

### Requirements

- Python 3.9+
- Disk space: ~3 GB (for the BGE-M3 model)

### Installation

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Optional: add PUBMED_API_KEY to .env
```

### Run

```bash
python main.py pipeline    # Part 1: Fetch data from PubMed -> output/corpus.json
python main.py retrieval   # Part 2: Evaluate retrieval -> output/evaluation_results.json
python main.py rag         # Part 3: Integrated RAG (rerank + judge) -> output/rag_results.json
python main.py all         # Run all parts sequentially
```

> During the first `retrieval` run, embedding models are downloaded (E5-small ~470 MB, BGE-M3 ~2.3 GB).

#### .env Options

| Variable | Default | Description |
|---|---|---|
| `PUBMED_API_KEY` | *(empty)* | 3 req/s without API key, 10 req/s with API key |
| `MAX_RESULTS_PER_TERM` | `5` | Maximum number of articles to fetch per term |
| `OUTPUT_PATH` | `output/corpus.json` | Corpus output file |
| `TERMS_FILE` | `medical_terms.csv` | Query terms file |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `GEMINI_API_KEY` | *(empty)* | API key from Google AI Studio |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Gemini model to use |
| `RAG_TOP_K` | `5` | Number of documents retrieved for RAG |
| `JUDGE_ENABLED` | `true` | Enable/disable groundedness judge layer |
| `RETRIEVAL_JUDGE_ENABLED` | `false` | Enable/disable retrieval judge filter |
| `JUDGE_ACCEPT_THRESHOLD` | `85` | If judge score is above this threshold -> `accept` |
| `JUDGE_REVISE_THRESHOLD` | `50` | If judge score is above this threshold -> at least `revise` |
| `MAX_UNSUPPORTED_CLAIMS_BEFORE_REJECT` | `3` | Upper limit for unsupported claim count |

---

## 🧠 Approach

### Part 1 — Data Pipeline

At this stage, my goal was to build a clean and structured medical corpus that can reliably feed the later retrieval and generation stages.

While designing the system, the most important principle for me was a **modular architecture aligned with SOLID principles**. Each component has a single responsibility; they communicate through abstract interfaces (`interfaces.py`) instead of concrete classes. This makes it possible, for example, to replace the PubMed client with another database client without touching pipeline code.

The data flow works as follows:

1. 10 medical terms are read from `medical_terms.csv`.
2. For each term, PubMed **esearch** endpoint is queried; the latest 15 PMIDs are fetched.
3. These PMIDs are sent in batch to **efetch** endpoint; full XML records are fetched.
4. XML is parsed: title, abstract, first author, journal, year, and DOI are extracted. Articles without abstract are skipped — an abstractless article cannot be used at any stage of the RAG pipeline.
5. After all terms are processed, PMID-based **deduplication** is applied. If the same article arrives via multiple terms, it is not discarded; both terms are added to the `terms` list.
6. The corpus is written to `output/corpus.json` for direct use in the next stage.

To avoid exceeding PubMed API rate limits, I used a **token bucket rate limiter** that computes wait time per request. For temporary network errors, automatic retries are applied with exponential backoff.

The `text` field in corpus JSON format (`"Title: ...\n\nAbstract: ..."`) is prepared in advance so retrieval methods in Part 2 can consume it directly.

**Pipeline results:**

| Metric | Value |
|---|---|
| Processed terms | 10 / 10 |
| Total fetched articles | 137 |
| Unique articles | 132 |
| Removed duplicates | **5** |
| Errors | 0 |

To observe deduplication in action, `MAX_RESULTS_PER_TERM=15` was used. It was observed that 5 articles matched multiple terms; the `terms` field of these articles contains both terms:

| PMID | Matched Terms |
|---|---|
| 41985406 | atrial fibrillation + community acquired pneumonia |
| 41988357 | type 2 diabetes mellitus + chronic kidney disease |
| 41987895 | type 2 diabetes mellitus + chronic kidney disease |
| 41968360 | pediatric asthma management + allergic rhinitis treatment |
| 41957649 | iron deficiency anemia + celiac disease diagnosis |

---

### Part 2 — Retrieval System

#### A. BM25

I implemented BM25Okapi using the `rank_bm25` library. It indexes documents and queries by splitting them into alphanumeric tokens.

**What do k1 and b control?**

- **k1** — Controls term-frequency saturation. The more a term appears in a document, the more it contributes to score — but this increase is not infinite; it is bounded by k1. Low k1 (e.g., 1.0): small difference between appearing once vs many times. High k1 (e.g., 2.0): high frequency is rewarded much more.
- **b** — Controls document length normalization. If b=0, long documents have full advantage (no normalization); if b=1, every document is fully normalized against corpus average.

**What changes when these values are changed?**

With default values `k1=1.5, b=0.75`, I obtained reasonable results for medical abstracts. For example, when `k1=0.5, b=0.0` is tested, documents where highly specific terms like "Celiac" appear frequently are rewarded less, and precision drops. With `k1=2.0, b=1.0`, long abstracts are normalized more aggressively; specific terms in short abstracts become more prominent.

> Note: BM25 completely failed on Turkish queries because it does pure keyword matching ("Çölyak hastalığı tanı kriterleri" -> P@5=0.00). When a Turkish query is run over an English corpus, BM25 cannot find meaningful matching tokens.

---

#### B. Semantic Search

The task expected selecting one model; I decided to test both to compare speed and accuracy.

**If I had to choose only one: `intfloat/multilingual-e5-small`**

470 MB, sufficient quality for this corpus size, and much faster encoding. In a scenario where medical literature is mostly English and queries are also mostly English, the practical difference can be negligible.

| Model | Size | Embedding Dim | Description |
|---|---|---|---|
| `intfloat/multilingual-e5-small` | ~470 MB | 384 | Speed/accuracy balance, multilingual |
| `BAAI/bge-m3` | ~2.3 GB | 1024 | Strongest option, dense + sparse support |

Both models could respond semantically to Turkish queries. Important: E5-small requires `"query: "` and `"passage: "` prefixes — without them, embedding quality drops.

---

#### C. Hybrid — Reciprocal Rank Fusion (RRF)

I examined the Cormack, Clarke & Butt (2009) paper and implemented RRF from scratch.

**Formula:**

```
RRF_score(d) = Σᵢ  1 / (k + rankᵢ(d))
```

Each sub-retriever returns its own list; a document’s score is the sum of the inverse values of its ranks across all lists (k + rank).

**What does k (default: 60) do?**

k is a smoothing constant for rank impact. If a document is rank 1, its contribution is `1/(60+1) ≈ 0.016`; if rank 10, `1/(60+10) ≈ 0.014`. The difference is small but present.

- **k=0:** rank 1 -> `1/1=1.0`, rank 2 -> `1/2=0.5` — rank differences are very large, first rank dominates.
- **k=1000:** rank 1 `≈0.001`, rank 10 `≈0.001` — ranks are almost equal, all lists get nearly equal weight.
- **k=60 (original paper):** Balanced: gives slightly more weight to top ranks but does not over-amplify.

**Why use rank instead of raw score?**

BM25 and cosine similarity operate on completely different scales: BM25 score is `[0, ∞)`, cosine similarity is `[-1, 1]`. Directly summing these scores is invalid — `2.7 (BM25) + 0.85 (cosine)` is mathematically meaningless for fusion. Ranking is scale-independent; "rank 3" has the same meaning in both lists. Thanks to this abstraction, RRF can combine any two retrievers without parameter tuning.

---

## 📊 Evaluation

### Metrics and Selection Rationale

There were no ground-truth labels; therefore, I created a simple binary relevance signal via **term matching**: if an article’s `terms` field overlaps with the query’s expected terms, it is accepted as relevant.

> **Limitation:** This approach carries a circular evaluation risk — articles were indexed by these terms, and ground truth also relies on the same terms. In a real evaluation, domain expert annotation or ready medical benchmarks such as TREC-COVID should be used. Although this setup is the most reasonable proxy here, results should be interpreted with this limitation in mind.

Selected metrics:

| Metric | What it measures | Why I selected it |
|---|---|---|
| **Precision@5** | Ratio of relevant articles in top-5 | Quality of results shown to the user |
| **Recall@5** | How many relevant articles are captured | Coverage breadth; critical especially for rare terms |
| **MRR@5** | Average rank of first correct result | How quickly the user reaches the first relevant result |

### Results

| Retriever | P@5 | R@5 | MRR@5 |
|---|---|---|---|
| BM25 | 0.68 | 0.22 | 0.67 |
| E5-small | 0.88 | 0.29 | **1.00** |
| **BGE-M3** | **1.00** | **0.33** | **1.00** |
| RRF (BM25+E5) | 0.88 | 0.29 | 0.90 |
| RRF (BM25+BGE) | 0.84 | 0.28 | 0.85 |

**Best performance: `BGE-M3`** — outperformed all methods with P@5=1.00 and MRR=1.00.

**Most critical observation:** On the Turkish query "Çölyak hastalığı tanı kriterleri nelerdir?", BM25 again scored P@5=0.00 — pure keyword matching fully collapses when Turkish query is run over English corpus. Semantic models (E5-small and BGE-M3) solved this query perfectly with P@5=1.00. RRF combinations dropped because BM25’s poor results polluted the candidate pool (RRF(BM25+BGE): 0.20).

**Numeric evidence:** BGE-M3 achieved full precision (5/5 correct) on 4 out of 5 queries. The only weak point is T2DM query with R@5=0.33 — there are 15 relevant articles in corpus, but top-5 can only capture 5 (natural ceiling).

**Why R@5 looks low:** In a 132-article corpus, each term has ~12-15 relevant articles. Top-5 can cover at most ~33% of them — this is a structural limit of P@5 setting, not a retriever bug.

---

### Part 3 — RAG Generation (Integrated Rerank + Judge Results)

#### Retriever Choice

Based on Part 2 evaluation, **BGE-M3** clearly ranked first with P@5=1.00 and MRR=1.00. Precision is critical for RAG — if wrong documents are sent to LLM, the answer may hallucinate. In the integrated flow, reranking and judge validation run together after `RRF(BM25 + BGE-M3)`.

#### LLM Choice

In this type of medical project, I would normally prefer **open-source models in the 7B-10B range** (Mistral, LLaMA, Qwen, etc.). In healthcare projects where privacy matters, keeping data local is critical; open models can run locally and avoid third-party API dependency. Normally I would benchmark several models and decide — but that requires GPU, which was not available in this test environment.

I had a ready **Google Gemini API key**, and it was convenient for fast and free testing. For this reason, Gemini was selected. Target model was set to `gemini-2.5-flash`; however, due to 503 errors under heavy load during testing, runs were executed with `gemini-2.5-flash-lite`.

#### System Prompt

```
You are a medical research assistant. Your task is to answer questions
based SOLELY on the PubMed abstracts provided in the context.

Rules:
1. Use ONLY the information from the provided context.
2. Cite every claim with [Source N], article title, or [PMID: XXXXX].
3. If context is insufficient, say so explicitly.
4. Answer in the same language as the question.
5. Be concise, accurate, and medically precise.
```

`temperature=0.1` — in a medically sensitive domain, consistency is more important than creativity.

#### Demo — 3 Queries

---

**Query 1 (EN):** *What are the latest treatment guidelines for managing type 2 diabetes mellitus?*

Retrieved: `PMID:41987878` (real-world pharmacological patterns), `PMID:41987548` (metformin), `PMID:41987895` (novel antidiabetics + CKD), `PMID:41987893` (gait variability), `PMID:41966038` (GLP-1 RA case series)

**Answer:** `"This answer is not sufficiently supported by the retrieved context."`

---

**Query 2 (TR):** *Çocuklarda akut otitis media tedavisi nasıl yapılır?*

Retrieved: `PMID:41850731` (telehealth AOM outcomes), `PMID:41885580` (antibiotic prescription CDS), `PMID:41910391` (deep learning otoscopy), `PMID:41862086` (nirsevimab), `PMID:41844554` (atypical pathogens)

**Answer:** `"This answer is not sufficiently supported by the retrieved context."`

---

**Query 3 (EN):** *What are the antibiotic resistance patterns in community acquired pneumonia?*

Retrieved: `PMID:41987840` (Iraq CAP resistance), `PMID:41974005` (antibiotic duration), `PMID:41985983` (personalised CAP management), `PMID:41979618` (CA-MRSA CAP case), `PMID:41978579` (vaccine study)

**Answer (summary):** Based on Iraq data, resistance patterns were reported for *S. pneumoniae* and *S. sanguinis* (azithromycin/clindamycin/ciprofloxacin), *S. aureus* (vancomycin-linezolid), and very high resistance for *A. baumannii* [Source 1]. The increase in AMR was emphasized as a major challenge in CAP management [Source 1, Source 3].

---

#### Part 3 Evaluation

Evaluating generation quality in a RAG system requires a different approach than retrieval. Since there is no ground-truth answer text, standard text similarity metrics (BLEU, ROUGE) are not meaningful. At this stage, evaluation was done against three qualitative criteria:

| Criterion | Definition | Observation |
|---|---|---|
| **Faithfulness** | Does the answer only use information from context? | ✓ Safe fallback answer produced when context was insufficient |
| **Citation Accuracy** | Do citations point to correct sources? | ✓ In CAP answer, citations aligned with correct PMIDs |
| **Relevance** | Does the answer address the question? | ✓ Strong for CAP query, context limits clearly stated for the other two |

Judge outputs (this demo run):

| Query | Judge Action | Judge Score |
|---|---|---|
| T2DM guidelines | `reject` | `0` |
| Pediatric AOM treatment | `reject` | `40` |
| CAP resistance patterns | `accept` | `100` |

Judge ratios (3 queries):

| Metric | Value |
|---|---|
| `accept` ratio | `1/3` (`33.3%`) |
| `reject` ratio | `2/3` (`66.7%`) |
| `revise` ratio | `0/3` (`0%`) |
| Average judge score | `46.7/100` |
| Retrieval judge filtered documents | `0` (`retrieval_judge_enabled=false`) |

Note: In this run, `RETRIEVAL_JUDGE_ENABLED=false` was kept because retrieval was already strong with `RRF + reranker`, and the goal was to first observe base judge behavior before adding extra retrieval-judge latency/cost.

In production, a framework such as [RAGAS](https://docs.ragas.io) would be used to automatically measure faithfulness, answer relevancy, and context precision.

---

## ✨ Bonus Note

Additionally, `Cross-Encoder Reranking` and `Judge Validation` are integrated into this project; Part 3 results belong to this integrated version.

- `Cross-Encoder Reranking`: Reranks initial retrieval candidates; goal is to push irrelevant documents down and provide cleaner context.
- `Judge Validation`: Validates the generated draft answer against source context (`accept/reject`); goal is to block unsupported claims and reduce hallucination risk.
- Why added: improve retrieval quality and increase answer reliability.

---

## 🔍 Review — Approach, Trade-offs, and Future Improvements

### Model Choice and Trade-off

- Gemini API was used on the generation side due to short development time and accessibility.
- With more GPU resources and time, production priority would be fully open-source models.
- The approach would be: first determine model size range based on available hardware, then benchmark candidates.
- Final selection would consider not only quality but also deployment metrics: latency, throughput, cost, and operational stability.
- On the serving side, `vLLM` would be used to improve KV cache efficiency and optimize throughput/latency.

### If More Time on Retrieval Side

- A comparative experiment plan would be built for medical retrieval across both newer and older literature.
- Embedding model selection would additionally test alternatives with strong multilingual (Turkish-English) medical performance.
- On reranker side, `BAAI/bge-reranker-v2-m3` was chosen as a strong baseline; with more time, domain-specific (medical) reranker alternatives would also be benchmarked.
- On BM25 side, a medical term/synonym dictionary (TR-EN) could be used for lexical expansion to strengthen hybrid retrieval.

### Context Filtering (FILCO-style) — Layer to Add If More Time

- Based on `Retrieval-Augmented Generation: A Comprehensive Survey of Architectures, Enhancements, and Robustness Frontiers` (https://arxiv.org/abs/2506.00054), an extra `context filtering` layer could be added after retrieval.
- Position in flow: `retrieve -> rerank -> FILCO-style filter -> context build -> generate`.
- Logic: eliminate low-utility content via passage/sentence-level `STRINC` (string inclusion/coverage) and `CXMI` (conditioning gain approach) scores.
- Why valuable: reduce unnecessary/noisy context to improve answer correctness and lower prompt cost.
- Implementation approach: feature-flag-enabled, config-driven, diagnostics-producing design with fallback to original context if all content is dropped.

### Chunking and Data Representation

- In the current version, data is mostly abstract-based, so each article is used as a single block.
- In full-text scenarios, chunking becomes mandatory; `chunk_size` and `overlap` parameters should be optimized experimentally.
- Since chunk strategy directly affects quality, it should be tuned together with retrieval and judge scores.

### Production Route

- In production, a suitable vector index/DB architecture would be selected (e.g., HNSW or IVF-based structure).
- Goal: lower query latency, better scalability, and higher recall/precision balance.
- This would make the retrieval layer more sustainable with an offline/online separation.

### Additional R&D for Security and Evaluation

- As suggested in `Retrieval-Augmented Generation: A Comprehensive Survey of Architectures, Enhancements, and Robustness Frontiers` (https://arxiv.org/abs/2506.00054), an `eRAG Evaluator + Corpus Guard` style layer could be added.
- Goal: chunk-level quality scoring, corpus anomaly detection, prompt-injection pattern checks, data integrity verification, and continuous quality monitoring.
- In scenarios with open external access, `DRAGIN` approach could be tested to reduce unnecessary retrieval calls and improve accuracy via dynamic retrieval (https://arxiv.org/abs/2403.10081).

---

## 🧭 Scenario Question

**Question:**  
The team wants to benchmark a 70B open-source LLM for medical QA.  
However, there is no L40S on the default GPU provider today, the manager is busy all day, and results are needed by the weekend.  
What would you do? (Be specific: platforms, alternatives, trade-offs)

### My Answer

In this case, my goal is not to "wait for ideal hardware" but to produce reliable and reportable benchmark output by the weekend.

**1) First choice: alternative GPU marketplace (fastest path)**  
I would rent hourly GPUs from data-center providers via `Vast.ai` (if needed `RunPod` / `Lambda Labs`).

- Why: fastest access, practical option to proceed without waiting for manager approval, and meet the deadline.
- Trade-off: provider quality can vary; security and isolation checks are required. If privacy is not critical, this is the fastest option.
- Implementation note: choose only high-score machines from data-center providers with clean/isolated environments.

**2) Second choice: benchmark by running the 70B model in quantized form**  
I would run the 70B model in 4-bit quantized form (e.g., AWQ/GPTQ or GGUF `Q4_K_M`) and produce a "directional" benchmark.

- Why: significantly reduces memory footprint and enables testing on lower GPU tiers (e.g., L4 / A10 / RTX 4090 class).
- Trade-off: due to quantization, accuracy may drop slightly; for medical QA this must be explicitly documented in the report.
- Implementation note: first try lower-tier GPUs on the provider side; if unavailable, run local inference on my Mac with `llama.cpp`.

**3) Additional option: if quantization is not possible, use multi-GPU + Mac fallback**  
If quantization is not technically possible (e.g., model format/tooling mismatch), I would switch to an alternative execution plan.

- Path A: provider-side multi-GPU sharding (tensor/pipeline parallel) for 70B inference.
- Path B: local fallback tests on two Mac device types: `Mac Studio (M2/M3 Ultra, high unified memory)` and `MacBook Pro (M3 Max)` for pipeline/smoke benchmarking.
- Trade-off: setup complexity and runtime increase; Mac-side results are labeled as "temporary validation," not "final production benchmark."

### Prioritization Strategy

1. Fast GPU rental from alternatives like `Vast.ai` / `RunPod` / `Lambda Labs`  
2. Quantized 70B directional benchmark on lower-tier GPUs or local Mac  
3. If quantization is not possible, multi-GPU sharding + fallback validation on two Mac device types

This way, deadline is protected and benchmark conditions are transparently documented in the technical report.

---

## 🤖 AI Usage Statement

In this project, AI tools were used for the following purposes:

- Rapidly setting up the project root structure and targeted architecture.
- Editing my own answers for grammar and narrative consistency.
- Preparing README content in a more readable and better-formatted way.

My development approach:

- Architectural decisions, what to add, and how to position components were determined by me.
- Implementation steps were executed iteratively with an AI agent.

---

## 📚 References

| Source | Why It Was Used | Status |
|---|---|---|
| Retrieval-Augmented Generation: A Comprehensive Survey of Architectures, Enhancements, and Robustness Frontiers (https://arxiv.org/abs/2506.00054) | Reference for improvement ideas in Review section (FILCO-style filtering, eRAG Evaluator + Corpus Guard, etc.) | Used for Bonus/Future R&D |
| DRAGIN: Dynamic Retrieval Augmented Generation based on the Information Needs of Large Language Models (https://arxiv.org/abs/2403.10081) | To position dynamic retrieval as a "if more time" improvement | Used for Bonus/Future R&D |
| Judge as A Judge: Improving the Evaluation of Retrieval-Augmented Generation through the Judge-Consistency of Large Language Models (https://arxiv.org/abs/2502.18817) | Additional reference for improving judge layer (consistency-based judge idea) | Used as reference for Bonus/Judge improvement |
| RAGAS Documentation (https://docs.ragas.io) | Suggested source for automatic production RAG evaluation metrics | Documentation reference; not directly integrated into current code |
