# DocuMind AI --- 14-Day Build Guide

> **An evidence-grounded knowledge assistant for technical
> documentation.**\
> Ask questions across a company's documents and receive answers
> supported by verifiable source citations.

## 1. Product brief

### The problem

Engineering teams keep knowledge in Markdown guides, PDFs, HTML pages,
text files and Q&A archives. Keyword search can miss paraphrases, while
semantic/vector search can miss exact identifiers such as
`MAX_POOL_SIZE`, `HTTP 422` or `Depends()`.

A normal LLM can also produce a plausible answer that is not supported
by the company's documents.

### The solution

DocuMind AI ingests documentation, splits it into searchable chunks,
indexes each chunk in two ways (semantic vectors and exact keywords),
retrieves and reranks relevant evidence, and asks an LLM to answer only
from that evidence. It attaches source references, checks whether
citations support claims, measures answer quality, and abstains when
evidence is insufficient.

**It is not just a chatbot.** The core product is a document ingestion,
information retrieval, evidence verification and evaluation system with
a chat interface.

### Intended users

-   **Primary:** software engineers, IT support and internal technical
    teams.
-   **Secondary:** hiring managers and interviewers evaluating a
    reproducible AI engineering portfolio project.

### Product areas

1.  **Knowledge Library** --- upload, inspect, index and manage
    documents.
2.  **AI Assistant** --- ask questions, inspect answers, open cited
    source passages and see confidence/evidence.
3.  **Analytics & Evaluation** --- inspect usage, retrieval quality,
    citation checks, abstentions and benchmark results.

------------------------------------------------------------------------

## 2. Dataset choice: what to use from Kaggle

### Recommended Kaggle corpus: StackSample --- 10% of Stack Overflow Q&A

Dataset: https://www.kaggle.com/datasets/stackoverflow/stacksample

Why it is useful: - It contains programming questions and answers, which
make realistic technical knowledge examples. - Its documented structure
includes Questions, Answers and Tags. - Question and answer text gives
you natural-language questions, technical vocabulary, error descriptions
and code-related content. - It lets you test both semantic retrieval
(paraphrased questions) and exact keyword retrieval (function names,
error codes, configuration keys).

**Important limitation:** StackSample is a Q&A corpus, not a collection
of company manuals. Treat it as a *public technical knowledge corpus*
for development and demonstration. Do not claim it represents a real
company's private internal documentation. For a more realistic product
demo, add a small curated set of official technical docs in
Markdown/HTML/PDF (for example, Python, FastAPI, Docker and Git
documentation) and keep their source URLs and section metadata.

**License:** the Kaggle dataset page states Stack Overflow user
contributions are licensed under CC BY-SA 3.0 and attribution is
required. Review the dataset page and applicable license before
redistributing the corpus or publishing derived material. Include
attribution in your repository's `DATA_SOURCES.md`.

### Do not choose StackLite for the main RAG corpus

StackLite is primarily questions and tags without the question text, so
it is not suitable as the main searchable document corpus.

### A note about "database"

Kaggle supplies the *content/corpus*. It is not the vector database for
your application. Use: - **ChromaDB** as the local vector store for
embeddings. - **BM25** as the sparse keyword index. - **SQLite** for
document records, ingestion status, query logs and evaluation records in
the MVP.

Start with a small, manageable subset of StackSample. Do not load the
entire dataset on day one. Inspect its files, columns, size and license
first; create a reproducible sample such as 2,000--10,000
question/answer records, then expand after the pipeline works.

### Suggested corpus layout

``` text
data/
  raw/
    kaggle_stacksample/       # downloaded source files; do not edit
    official_docs/            # downloaded/copied public docs
  processed/
    documents.jsonl           # normalized source documents
    chunks.jsonl              # chunk text + metadata
  indexes/
    chroma/                   # persistent vector store
    bm25/                     # serialized sparse index
  eval/
    golden_questions.jsonl    # 50+ hand-checked evaluation cases
```

Keep large raw datasets out of Git. Add `data/raw/`, `data/processed/`
and index folders to `.gitignore`. Commit a small sample or a
script/instructions to obtain it, not a multi-gigabyte data dump.

------------------------------------------------------------------------

## 3. Free-first technology choices

The original project brief names OpenAI embeddings and GPT-4o/Claude.
Those are not guaranteed to be free. For a genuinely free-first local
build, use this stack:

  ----------------------------------------------------------------------------------------
  Layer                   Free-first choice                        Purpose
  ----------------------- ---------------------------------------- -----------------------
  Language                Python 3.11+                             Application code

  Embeddings              `sentence-transformers` with             Local embeddings; no
                          `all-MiniLM-L6-v2`                       paid embedding API

  Vector store            ChromaDB                                 Store and search
                                                                   vectors locally

  Sparse retrieval        `rank-bm25`                              Exact-term / keyword
                                                                   retrieval

  Fusion                  Your own small RRF implementation        Merge ranked result
                                                                   lists

  Reranker                Optional local                           Re-score retrieved
                          `cross-encoder/ms-marco-MiniLM-L-6-v2`   passages

  LLM                     Ollama with a locally runnable           Local generation; no
                          instruction model                        per-request API bill

  PDF                     PyMuPDF (`pymupdf`)                      Extract PDF text and
                                                                   page numbers

  HTML                    BeautifulSoup (`beautifulsoup4`)         Extract readable HTML
                                                                   text

  API                     FastAPI + Uvicorn                        REST API

  Dashboard               Streamlit                                Product UI and
                                                                   analytics

  Metadata/logs           SQLite                                   Documents, queries,
                                                                   evaluation results

  Tests                   pytest                                   Automated checks

  Packaging               Docker + Docker Compose                  Reproducible local run

  Version control         Git + GitHub                             Source control and
                                                                   portfolio
  ----------------------------------------------------------------------------------------

Local models are free to run as software, but require sufficient
RAM/disk/CPU (and may run faster with a supported GPU). Model licences
differ: check the exact model licence before commercial use. A hosted
LLM free tier can change its limits; do not make the project dependent
on one.

### Free learning/reference resources

-   Python tutorial: https://docs.python.org/3/tutorial/
-   FastAPI tutorial: https://fastapi.tiangolo.com/tutorial/
-   Chroma documentation: https://docs.trychroma.com/
-   Sentence Transformers documentation: https://www.sbert.net/
-   Ollama documentation: https://ollama.com/
-   Streamlit documentation: https://docs.streamlit.io/
-   Docker getting started: https://docs.docker.com/get-started/
-   pytest documentation: https://docs.pytest.org/
-   Kaggle datasets documentation: https://www.kaggle.com/docs/datasets
-   Free RAG learning path (community resource):
    https://github.com/SIGILIPELLI/rag-mastery-path

Use official documentation as the source of truth. The community RAG
course is supplementary, not a substitute for understanding the code you
ship.

------------------------------------------------------------------------

## 4. MVP scope and non-goals

### Must ship by Day 14

-   Load `.md`, `.txt`, `.html`, `.pdf` documents.
-   Preserve source, heading and page metadata where available.
-   Keep raw and normalized document records.
-   Provide three switchable chunking strategies:
    1.  fixed-size chunks with overlap;
    2.  structure-aware recursive splitting;
    3.  semantic splitting using embedding similarity.
-   Generate local embeddings and persist them in ChromaDB.
-   Build a BM25 index over the same chunks.
-   Keep vector and BM25 indexes in sync.
-   Skip or flag near-duplicates using cosine similarity \> 0.95 (make
    the threshold configurable).
-   Retrieve dense top 10 and sparse top 10; fuse using configurable
    Reciprocal Rank Fusion (RRF).
-   Rerank the top 20 and retain the best 5.
-   Generate context-grounded answers with `[1]`, `[2]` citations.
-   Verify citation-to-claim support; return an explicit abstention if
    evidence is weak.
-   Create 50+ hand-checked golden evaluation questions.
-   Measure retrieval relevance, answer correctness, faithfulness and
    citation accuracy.
-   Compare all three chunking strategies.
-   FastAPI endpoints: `POST /v1/ask`, `GET /v1/documents`,
    `POST /v1/ingest`.
-   Streamlit dashboard with hybrid vs dense-only toggle.
-   Docker Compose setup and a seed-data script.
-   Demo video under four minutes and a short case study.

### Stretch only after the MVP works

Cross-encoder alternatives, Qdrant adapter, HyDE/query rewriting,
incremental re-indexing, SSE streaming, GitHub Actions evaluation, Redis
caching and authentication/multi-tenancy. Do not start these early.

------------------------------------------------------------------------

## 5. System architecture

``` text
              ┌──────────────────────────────┐
              │ Knowledge Library UI         │
              │ upload / list / inspect       │
              └──────────────┬───────────────┘
                             │
                             ▼
┌────────────────────────────────────────────────────────┐
│ INGESTION                                                │
│ loaders → clean text → metadata → chunking → dedupe     │
└──────────────────────────────┬─────────────────────────┘
                               │ chunks
                 ┌─────────────┴──────────────┐
                 ▼                            ▼
          ┌──────────────┐             ┌──────────────┐
          │ Embeddings   │             │ BM25 index   │
          │ ChromaDB     │             │ rank_bm25    │
          └──────┬───────┘             └──────┬───────┘
                 └─────────────┬──────────────┘
                               ▼
                       Hybrid retrieval
                               ▼
                         RRF fusion
                               ▼
                         Reranking
                               ▼
                    Context + source IDs
                               ▼
                         Local LLM
                               ▼
                  Answer + inline citations
                               ▼
                  Citation/evidence checker
                               ▼
                  Answer + confidence/abstain
                               │
             ┌─────────────────┴────────────────┐
             ▼                                  ▼
       AI Assistant UI                 Logs + evaluation
                                        Analytics dashboard
```

### Key data model

Every chunk should carry enough metadata to trace it to its original
source:

``` json
{
  "chunk_id": "stable-id",
  "document_id": "doc-id",
  "text": "The extracted chunk text...",
  "source_name": "fastapi_tutorial.md",
  "source_uri": "https://fastapi.tiangolo.com/tutorial/",
  "section_heading": "First Steps",
  "page_number": null,
  "chunk_index": 4,
  "chunking_strategy": "recursive",
  "content_hash": "sha256...",
  "char_count": 820
}
```

For PDF chunks, populate `page_number`. For Markdown/HTML, preserve
headings/section names. Do not fabricate page numbers or headings when
unavailable.

------------------------------------------------------------------------

## 6. Repository structure

Create this structure progressively; do not create empty files just to
make the tree look complete.

``` text
documind-ai/
├── README.md
├── DATA_SOURCES.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── configs/
│   └── settings.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── indexes/
│   └── eval/
├── src/
│   └── documind/
│       ├── config.py
│       ├── ingestion/
│       │   ├── loaders.py
│       │   ├── normalizer.py
│       │   └── pipeline.py
│       ├── chunking/
│       │   ├── base.py
│       │   ├── fixed.py
│       │   ├── recursive.py
│       │   └── semantic.py
│       ├── indexing/
│       │   ├── embeddings.py
│       │   ├── vector_store.py
│       │   ├── bm25_store.py
│       │   └── deduplication.py
│       ├── retrieval/
│       │   ├── dense.py
│       │   ├── sparse.py
│       │   ├── fusion.py
│       │   └── reranker.py
│       ├── generation/
│       │   ├── llm_client.py
│       │   ├── prompts.py
│       │   ├── citations.py
│       │   └── confidence.py
│       ├── evaluation/
│       │   ├── dataset.py
│       │   ├── metrics.py
│       │   └── runner.py
│       ├── api/
│       │   └── main.py
│       └── database/
│           └── sqlite.py
├── app/
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_Knowledge_Library.py
│       ├── 2_AI_Assistant.py
│       └── 3_Analytics.py
├── scripts/
│   ├── download_sample_data.py
│   ├── seed_demo.py
│   └── run_evaluation.py
└── tests/
    ├── unit/
    └── integration/
```

------------------------------------------------------------------------

## 7. The 14-day development plan

**Daily rule:** first understand the concept, then ask an AI coding
assistant to implement one small task, inspect every changed file, run
the tests, and commit only when the acceptance criteria pass. Never
paste a whole phase prompt and accept a giant unreviewed code dump.

For each day, the prompt below is designed to be pasted into your coding
assistant. Give it your current repository state and ask it to work only
on that day's scope.

### Day 1 --- Project setup and document loaders

**Goal:** create the Python project and load four document formats.

Build: - virtual environment and dependency file; - Markdown/TXT
loader; - HTML loader; - PDF loader with page-aware extraction; -
normalized `Document` model with metadata; - unit tests with tiny sample
files.

**Prompt to generate code:**

> Act as a senior Python engineer mentoring me. Implement Day 1 of
> DocuMind AI only. Set up a clean Python 3.11 project and a typed
> normalized Document model. Implement loaders for .md, .txt, .html and
> .pdf. Each loader must return extracted text plus source name, source
> URI/path, headings when available and page number for PDF pages.
> Preserve raw files and do not silently discard extraction errors. Add
> pytest tests and a short explanation of every file. Do not implement
> embeddings, a vector database, an API or UI yet. Before coding, show
> the proposed files and assumptions; then implement the smallest
> working version.

**Acceptance checklist:** - \[ \] All four formats load. - \[ \] PDF
page numbers are preserved. - \[ \] Metadata is consistent. - \[ \]
Tests cover empty, malformed and valid files. - \[ \] Raw source files
remain unchanged.

### Day 2 --- Chunking strategies

**Goal:** implement three interchangeable chunkers.

Build: - fixed-size chunker with overlap; - recursive/structure-aware
chunker; - semantic chunker based on local embedding similarity; -
shared chunk model and configuration; - tests for boundaries, overlap
and metadata preservation.

**Prompt:**

> Implement Day 2 only. Create a common Chunker interface and three
> implementations: fixed-size with overlap, structure-aware recursive
> splitting that respects headings/paragraphs where possible, and
> semantic splitting based on similarity between adjacent sentence
> embeddings. Make chunk size, overlap and semantic threshold
> configurable. Every output chunk must preserve document ID, source,
> heading/page metadata, chunk index and strategy name. Add tests
> proving chunks are non-empty, traceable to their source and correctly
> labelled. Explain trade-offs and do not add retrieval or generation.

**Acceptance checklist:** - \[ \] All three strategies can be selected
through configuration. - \[ \] Chunk metadata links back to the original
document. - \[ \] No empty chunks. - \[ \] Chunk counts and average
lengths can be reported.

### Day 3 --- Embeddings and ChromaDB

**Goal:** create a persistent semantic index.

Build: - local Sentence Transformers embedding adapter; - ChromaDB
vector-store wrapper; - stable chunk IDs and metadata; - add, search,
delete and count operations; - tests using a tiny corpus.

**Prompt:**

> Implement Day 3 only. Use sentence-transformers with all-MiniLM-L6-v2
> locally and ChromaDB as a persistent vector store. Create an
> EmbeddingService and a VectorStore interface so model/database details
> are not spread throughout the code. Index chunk text with stable IDs
> and filterable metadata. Implement add, query, delete-by-document and
> count. Add tests for persistence and metadata retrieval. Avoid paid
> APIs and never hard-code secrets.

**Acceptance checklist:** - \[ \] Embeddings run locally. - \[ \]
ChromaDB persists across restarts. - \[ \] Search returns chunk text,
ID, distance and metadata. - \[ \] A document can be deleted from the
vector index.

### Day 4 --- BM25 and deduplication

**Goal:** build the exact-keyword index and prevent duplicate chunks.

Build: - `rank_bm25` index over the same chunk collection; - stable
mapping from BM25 row to chunk ID; - cosine-similarity near-duplicate
check; - configurable threshold (initially \> 0.95); - index rebuild and
consistency tests.

**Prompt:**

> Implement Day 4 only. Add BM25 sparse retrieval using rank_bm25 over
> exactly the same active chunks stored in ChromaDB. Maintain a stable
> mapping from BM25 positions to chunk IDs. Add near-duplicate detection
> using embedding cosine similarity with a configurable threshold
> defaulting to 0.95. Flag duplicates and skip indexing redundant
> chunks, but retain an audit record. Implement a safe rebuild method so
> the sparse index can be reconstructed from canonical stored chunks.
> Add tests for exact identifiers, duplicate detection and vector/BM25
> consistency. Explain that BM25 is an in-memory index in this MVP and
> how it is rebuilt after restart.

**Acceptance checklist:** - \[ \] Exact terms such as `HTTP 422` and
`Depends()` can be found. - \[ \] BM25 results map to real chunk IDs. -
\[ \] Duplicate decisions are logged. - \[ \] BM25 can be rebuilt after
restart.

### Day 5 --- Dense, sparse and RRF hybrid retrieval

**Goal:** combine the two retrieval methods.

Build: - dense top-k retrieval (default 10); - sparse top-k retrieval
(default 10); - Reciprocal Rank Fusion; - configurable weights and `k`
parameter; - retrieval trace showing each source rank.

**Prompt:**

> Implement Day 5 only. Create separate dense and sparse retrievers and
> combine their ranked results using Reciprocal Rank Fusion. Make
> dense/sparse weights and the RRF constant configurable. Deduplicate
> merged results by chunk ID and return a transparent trace containing
> dense rank, sparse rank, individual contributions and final fused
> score. Add tests where semantic paraphrases favour dense retrieval and
> exact identifiers favour BM25. Do not call an LLM yet.

**Acceptance checklist:** - \[ \] Dense-only, sparse-only and hybrid
modes work. - \[ \] RRF is tested with known rankings. - \[ \] Result
trace explains why each chunk ranked. - \[ \] Duplicate chunks are not
returned twice.

### Day 6 --- Reranking

**Goal:** improve the ordering of retrieved evidence.

Build: - reranker interface; - optional local cross-encoder; - rerank
top 20 candidates; - retain top 5; - fallback if model unavailable.

**Prompt:**

> Implement Day 6 only. Add a Reranker interface and a local
> cross-encoder implementation using a suitable Sentence Transformers
> cross-encoder model. It should score question/chunk pairs, rerank the
> top 20 fused candidates and retain the best 5. Keep the original
> retrieval scores and add a reranker score for inspection. Include a
> deterministic test with a mocked reranker and a graceful fallback if
> the model cannot load. Explain CPU/RAM implications.

**Acceptance checklist:** - \[ \] Reranking changes order based on query
relevance. - \[ \] Original and reranker scores remain visible. - \[ \]
Top five chunks include complete source metadata. - \[ \] Failure to
load reranker does not crash ingestion.

### Day 7 --- Grounded LLM answers

**Goal:** generate answers from retrieved evidence using a local LLM.

Build: - Ollama client adapter; - prompt requiring context-only
answers; - numbered source blocks; - structured response schema; -
explicit insufficient-evidence response.

**Prompt:**

> Implement Day 7 only. Integrate a local Ollama model through a small
> LLMClient interface. Build a grounded answer prompt that tells the
> model to use only the supplied context, cite factual claims with
> \[1\], \[2\] and say when the context is insufficient. Pass the five
> reranked chunks as numbered evidence blocks. Return a structured
> response with answer text, citations, retrieved chunk IDs and an
> abstained flag. Do not claim that prompting alone prevents
> hallucinations. Add tests using a fake LLM client.

**Acceptance checklist:** - \[ \] No retrieved context means the model
is not asked to invent an answer. - \[ \] Citations map to supplied
chunk IDs. - \[ \] Response schema is stable. - \[ \] LLM can be swapped
without rewriting retrieval.

### Day 8 --- Citation verification and confidence

**Goal:** check whether the answer is supported by its cited sources.

Build: - split answer into factual claims; - map citations to claims; -
verifier/judge interface; - claim support labels: supported,
unsupported, unclear; - confidence components and abstention threshold.

**Prompt:**

> Implement Day 8 only. Build citation parsing and a CitationVerifier
> interface. For each factual claim, identify its cited evidence and
> classify support as supported, unsupported or unclear. Use a separate
> verifier prompt through the local LLM adapter, but make the verifier
> replaceable and testable with a fake implementation. Calculate a
> transparent confidence breakdown from retrieval relevance, citation
> coverage/support and answer completeness. Do not present an LLM judge
> as ground truth; store its verdict and make clear it is an estimate.
> If evidence fails the configured threshold, return an abstention with
> an explanation.

**Acceptance checklist:** - \[ \] Every citation refers to an actual
retrieved chunk. - \[ \] Unsupported citations are flagged. - \[ \]
Confidence components are returned separately. - \[ \] Weak evidence
produces an abstention.

### Day 9 --- Golden evaluation set

**Goal:** create at least 50 questions and measure the pipeline.

Build: - `golden_questions.jsonl`; - expected answer facts and relevant
source IDs; - answerable, unanswerable, ambiguous and multi-hop cases; -
evaluation runner; - metrics report.

**Prompt:**

> Implement Day 9 only. Create an evaluation data format and runner for
> at least 50 manually reviewed questions based on the corpus. Include
> direct lookup, paraphrase, exact identifier, multi-hop, ambiguous and
> unanswerable questions. Each case must record expected facts and
> relevant source/chunk IDs where possible. Measure retrieval
> relevance/Recall@k, answer correctness against expected facts,
> faithfulness/support, citation accuracy and abstention behaviour. Keep
> metric definitions explicit and save machine-readable JSON plus a
> human-readable report. Do not invent evaluation scores; run the tests
> and report actual results.

**Acceptance checklist:** - \[ \] 50+ reviewed test cases exist. - \[ \]
Unanswerable questions are included. - \[ \] Metrics have documented
definitions. - \[ \] Evaluation can be rerun from one command.

### Day 10 --- Chunking comparison experiment

**Goal:** compare fixed, recursive and semantic chunking fairly.

Build: - same corpus and questions for all strategies; - identical
retrieval/generation settings; - report metrics, latency and chunk
statistics; - documented limitations.

**Prompt:**

> Implement Day 10 only. Build an experiment runner that indexes the
> same source corpus separately with fixed, recursive and semantic
> chunking, then evaluates each using the same golden questions and
> identical retrieval settings. Report chunk count, average chunk
> length, retrieval Recall@k, answer correctness, faithfulness, citation
> accuracy, abstention rate and latency. Save results as CSV/JSON and
> generate a concise Markdown comparison report. Do not assume one
> strategy wins; explain results based on measured evidence.

**Acceptance checklist:** - \[ \] All strategies use the same source
corpus. - \[ \] The same golden set is used for each run. - \[ \]
Metrics are comparable. - \[ \] Results and configuration are saved.

### Day 11 --- FastAPI service

**Goal:** expose the system through a documented API.

Build: - `POST /v1/ask`; - `GET /v1/documents`; - `POST /v1/ingest`; -
Pydantic request/response schemas; - validation and error handling; -
API tests.

**Prompt:**

> Implement Day 11 only. Create a FastAPI application exposing POST
> /v1/ask, GET /v1/documents and POST /v1/ingest. Use Pydantic schemas,
> dependency injection for the RAG pipeline, clear HTTP errors and
> OpenAPI descriptions. The ask response must include answer, citations,
> source metadata, confidence breakdown and abstained status. Add API
> tests with mocked services so tests do not require a running LLM. Do
> not add authentication or multi-tenancy in this MVP.

**Acceptance checklist:** - \[ \] All three endpoints work. - \[ \]
OpenAPI docs load at `/docs`. - \[ \] Invalid input returns useful
errors. - \[ \] API tests run without paid services.

### Day 12 --- Streamlit dashboard

**Goal:** make the product understandable and demonstrable.

Build three pages:

**A. Knowledge Library** - upload documents; - show filename, type,
upload/index status, chunk count and ingestion time; - show errors and
allow re-indexing/deletion; - preview extracted text and metadata.

**B. AI Assistant** - chat-style question input; - hybrid vs dense-only
toggle; - answer with clickable citations; - expand source passages and
scores; - show confidence and abstention explanation.

**C. Analytics & Evaluation** - total documents and chunks; - questions
asked; - answer/abstention counts; - evaluation metrics from the latest
run; - retrieval and citation accuracy trends; - chunking comparison
chart; - filters by date, retrieval mode and chunking strategy.

**Prompt:**

> Implement Day 12 only. Build a Streamlit dashboard with three clear
> pages: Knowledge Library, AI Assistant, and Analytics & Evaluation.
> Call the FastAPI service rather than duplicating backend logic. The
> library must upload/list/preview documents and show indexing status.
> The assistant must show citations, expandable source evidence,
> confidence and an explicit hybrid-versus-dense-only control. Analytics
> must display real persisted query/evaluation data, not hard-coded demo
> numbers. Use empty states when there is no data. Keep the interface
> clean and professional.

**Acceptance checklist:** - \[ \] All three sections are navigable. - \[
\] Uploads call the API. - \[ \] Citations reveal source evidence. - \[
\] Analytics are computed from persisted records. - \[ \]
Hybrid/dense-only comparison is visible.

### Day 13 --- Persistence, Docker and reproducibility

**Goal:** make the project easy for another person to run.

Build: - SQLite persistence for documents/query logs/evaluations; -
Dockerfile and Compose services; - persistent Chroma volume; - seed
script; - `.env.example`; - setup and troubleshooting documentation.

**Prompt:**

> Implement Day 13 only. Persist document metadata, query logs and
> evaluation runs in SQLite. Create Docker and Docker Compose
> configuration for the API, Streamlit UI and persistent Chroma storage.
> Add a seed script that ingests a small sample corpus and a health
> check. Include `.env.example` with non-secret defaults and ensure
> secrets are never committed. Document local and Docker startup
> commands. Test that data survives container restart.

**Acceptance checklist:** - \[ \] A clean clone can be started using
documented commands. - \[ \] Chroma data survives restart. - \[ \] Seed
script is repeatable. - \[ \] No API keys or credentials are committed.

### Day 14 --- Quality pass, demo and case study

**Goal:** prove what works and communicate it honestly.

Build: - run full test suite and golden evaluation; - fix high-impact
bugs; - record a demo under four minutes; - write a case study with
actual measured results; - final architecture diagram and limitations.

**Prompt:**

> Act as a strict staff-level reviewer. Audit the completed DocuMind AI
> repository against the MVP requirements. Run or identify tests for
> ingestion, chunking, index consistency, retrieval, citations,
> abstention, API and dashboard. Find correctness, security, reliability
> and documentation gaps. Prioritize fixes; do not rewrite working code
> unnecessarily. Then help prepare a sub-four-minute demo script and a
> case study using only actual evaluation results. Clearly state
> limitations and do not fabricate accuracy percentages or
> production-readiness claims.

**Acceptance checklist:** - \[ \] Full tests pass or known failures are
documented. - \[ \] Golden evaluation report is committed. - \[ \]
Chunking comparison is committed. - \[ \] Demo shows ingestion, question
answering, citations, an abstention and hybrid-vs-dense comparison. - \[
\] Case study reports real metrics and limitations.

------------------------------------------------------------------------

## 8. Prompting rules for AI-generated code

Use these rules every day:

1.  **One task at a time.** Ask for one module or a small connected set
    of files, not the entire application.
2.  **Ask for a plan first.** Have the assistant list files, interfaces,
    assumptions and tests before implementation.
3.  **Keep architecture consistent.** Tell it to inspect the existing
    repository and reuse current interfaces rather than inventing
    parallel implementations.
4.  **Demand tests.** Every new behaviour needs unit tests; important
    workflows need integration tests.
5.  **Review the code.** You must be able to explain every function,
    dependency and data flow.
6.  **Run it locally.** Do not accept "it should work" as evidence.
7.  **Do not fabricate metrics.** Evaluation numbers must come from
    actual runs.
8.  **Commit daily.** Use meaningful Git commits after tests pass.
9.  **Protect secrets and data.** Never paste credentials into prompts
    or commit private company documents.
10. **Ask for debugging, not blind rewrites.** Share the traceback and
    relevant files; ask for the root cause and smallest safe fix.

A useful instruction to prepend to every coding prompt:

> Before changing code, inspect the current repository and explain the
> intended changes. Preserve existing working behaviour. Use type hints,
> clear names, small functions and tests. Do not invent APIs or claim
> tests passed unless you ran them. After implementation, summarize
> changed files, commands run, test results and remaining risks.

------------------------------------------------------------------------

## 9. Golden evaluation dataset design

Create at least 50 questions across these categories:

  --------------------------------------------------------------------------
  Category                             Suggested count Example
  ----------------------- ---------------------------- ---------------------
  Direct factual lookup                             10 What is the default
                                                       connection timeout?

  Paraphrased/semantic                              10 How can I stop the
                                                       service from opening
                                                       too many connections?

  Exact identifier                                  10 Where is
                                                       `MAX_POOL_SIZE`
                                                       configured?

  Multi-hop                                          5 Which setting
                                                       controls retries, and
                                                       what is its default?

  Unanswerable                                       5 What is the CEO's
                                                       personal phone
                                                       number? (Should
                                                       abstain if absent.)

  Ambiguous                                          5 What is the timeout?
                                                       (Multiple possible
                                                       timeouts.)

  Error/troubleshooting                              5 What does HTTP 422
                                                       mean in this API?
  --------------------------------------------------------------------------

For each case, store: - question ID and question; - category; - expected
answer facts; - relevant source/document IDs; - whether the corpus
contains enough evidence; - acceptable abstention behaviour.

Have a human inspect the expected answers and source references. An
LLM-generated test set without review can contain incorrect "ground
truth".

### Metrics: define them before reporting

-   **Retrieval Recall@k:** proportion of known relevant evidence items
    found in the top k retrieved results.
-   **Retrieval relevance:** whether retrieved passages are actually
    useful for the question; report a defined human/judge scoring
    method.
-   **Answer correctness:** whether the answer contains the expected
    facts.
-   **Faithfulness:** whether answer claims are supported by retrieved
    context.
-   **Citation accuracy:** whether each citation points to evidence that
    supports the claim it accompanies.
-   **Abstention quality:** whether the system abstains on
    unanswerable/underspecified questions and answers when sufficient
    evidence exists.
-   **Latency:** time spent in retrieval, reranking, generation and
    verification.

Do not collapse every metric into one unexplained "accuracy" number.
Show the components and how they were calculated.

------------------------------------------------------------------------

## 10. Dashboard product specification

### Knowledge Library

The user should be able to: - upload one or multiple supported files; -
see ingestion status: queued, processing, indexed or failed; - inspect
source, type, size, upload time and chunk count; - preview extracted
text and chunk boundaries; - re-index or remove a document; - see
duplicate warnings and extraction errors.

### AI Assistant

The user should be able to: - ask a natural-language question; - choose
hybrid or dense-only retrieval; - read the answer and inline
citations; - expand each citation to inspect the original passage; -
view retrieval/reranker scores and confidence components; - understand
why the system abstained; - provide feedback (helpful/not helpful) for
later analysis.

### Analytics & Evaluation

Show only metrics you actually collect: - document count and indexed
chunk count; - total questions and questions over time; - answer vs
abstention count; - latest golden-set evaluation results; - retrieval
relevance/Recall@k; - faithfulness and citation accuracy; - latency
breakdown; - chunking strategy comparison; - hybrid vs dense-only
comparison.

Keep **operational analytics** (what users asked) separate from
**offline evaluation** (how the system performed on the fixed golden
set). They answer different questions.

------------------------------------------------------------------------

## 11. Important engineering cautions

-   **Do not call an LLM judge a guarantee.** It is another model and
    can be wrong. Keep evidence visible and evaluate the verifier.
-   **Confidence is not automatically calibrated probability.** Label it
    as a heuristic score until calibration is tested.
-   **Deduplication must be careful.** Similarity \> 0.95 can flag
    useful repeated content. Preserve source records and make duplicate
    decisions reversible.
-   **BM25 persistence matters.** `rank_bm25` is commonly used as an
    in-memory index; save the canonical chunk corpus and rebuild the
    index on startup, or implement explicit persistence.
-   **Keep indexes consistent.** Ingestion, deletion and re-indexing
    must update both dense and sparse retrieval.
-   **PDF extraction can fail.** Scanned PDFs may need OCR, which is
    outside the initial MVP. Show an extraction warning rather than
    silently indexing empty text.
-   **Security is not optional for real companies.** This MVP is a
    portfolio demo, not a production multi-tenant service. Do not upload
    confidential company documents. Before real deployment, add
    authentication, authorization, tenant isolation, audit logs,
    retention controls, prompt-injection defenses and secure secret
    management.
-   **Do not overbuild.** Finish a working end-to-end vertical slice
    before adding optional infrastructure.

------------------------------------------------------------------------

## 12. Definition of done

The project is complete when a reviewer can:

1.  Clone the repository and start it using the README.
2.  Ingest the included sample technical corpus.
3.  See documents and chunks in the Knowledge Library.
4.  Ask a semantic question and an exact-identifier question.
5.  Compare hybrid retrieval with dense-only retrieval.
6.  Inspect citations and the exact supporting passages.
7.  Ask a question not answered by the corpus and see a safe abstention.
8.  Run the 50+ question evaluation.
9.  Inspect the chunking comparison report.
10. See dashboard analytics derived from real persisted data.

### Portfolio case-study template

**Title:** Building DocuMind AI: A Hybrid RAG System for
Evidence-Grounded Technical Knowledge Retrieval

**Problem:** Explain the cost of scattered documentation and unreliable
answers.

**Architecture:** Explain ingestion, chunking, local embeddings,
ChromaDB, BM25, RRF, reranking, grounded generation and citation
verification.

**Experiments:** Compare chunking strategies and hybrid vs dense-only
retrieval using the same golden dataset.

**Results:** Report actual Recall@k, correctness, faithfulness, citation
accuracy, abstention behaviour and latency.

**Trade-offs:** Explain local model quality/speed, chunking choices,
index synchronisation and limitations.

**Demo:** Show ingestion, search, evidence citations, abstention and
analytics.

------------------------------------------------------------------------

## 13. Source and licensing notes

-   StackSample dataset page:
    https://www.kaggle.com/datasets/stackoverflow/stacksample
-   Kaggle dataset guidance and supported formats:
    https://www.kaggle.com/docs/datasets
-   Kaggle API / download guidance: https://www.kaggle.com/docs/api
-   StackSample page states CC BY-SA 3.0 for Stack Overflow
    contributions. Preserve attribution and check the terms before
    redistribution.
-   Public technical documentation also has source-specific licences.
    Record each source, version/date accessed and licence in
    `DATA_SOURCES.md`.

**Final principle:** build a system whose claims can be inspected. A
small, tested RAG pipeline with honest measurements is a stronger
portfolio project than a large chatbot with impressive-looking but
unverified features.
