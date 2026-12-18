# Architecture & Design: Financial Document Intelligence Assistant

This document explains **what** each part of the system does, **how** it does it, and **why** it was built
that way.

---

## 1. The problem

Financial reports are long (a 10-K is often 100+ pages), dense with numbers, and full of exact terms like
"diluted EPS", "FY2024" and "Note 7". An LLM on its own has two problems with them:

1. **It hasn't seen your document.** Its training data doesn't include your PDF, and the whole report
   rarely fits in a prompt cheaply.
2. **It hallucinates numbers.** A plausible but wrong figure is worse than no answer in finance.

**Retrieval-Augmented Generation (RAG)** solves both. At question time we *retrieve* the few passages that
matter, put them in the prompt, and instruct the model to answer *only* from them, citing each one.

### Design goals

| Goal | How the design meets it |
|---|---|
| Accurate retrieval of numbers and terms | Hybrid search: BM25 for exact tokens + FAISS for meaning, fused with RRF |
| Verifiable answers | Every passage carries `source` + `page`; the model must cite `[n]`; citations are parsed and checked |
| No unsupported answers | Strict grounding prompt, a fixed "not found" sentence, no LLM call when nothing is retrieved, faithfulness evaluation |
| Measurable quality | Labelled eval set; Hit@k / Recall@k / MRR per retriever; LLM-judge faithfulness; abstention rates |
| Cheap and private indexing | Embeddings run locally (Sentence Transformers); only the final prompt goes to Gemini |

---

## 2. System overview

There are two flows: an **offline indexing flow** (run once per document) and an **online query flow**
(run per question).

```
                       OFFLINE  (scripts/ingest.py or the sidebar upload)
 ┌──────────┐   ┌──────────────┐   ┌───────────────┐   ┌──────────────────────┐
 │ PDF file │──►│ PyPDFLoader  │──►│ clean_text()  │──►│ split per page       │
 └──────────┘   │ 1 doc / page │   │ de-hyphenate  │   │ 800 chars / 120 ovl. │
                └──────────────┘   └───────────────┘   └──────────┬───────────┘
                                                                  │ chunks + {source, page, chunk_id}
                                       ┌──────────────────────────┴───────────────────┐
                                       ▼                                              ▼
                        ┌──────────────────────────────┐              ┌───────────────────────────┐
                        │ Sentence Transformers        │              │ BM25Okapi                 │
                        │ all-MiniLM-L6-v2 (384-dim)   │              │ finance-aware tokenizer   │
                        │ L2-normalised vectors        │              │ rebuilt from chunks.json  │
                        └──────────────┬───────────────┘              └─────────────┬─────────────┘
                                       ▼                                            ▼
                             index/faiss/ (FAISS IP)                      index/chunks.json

                       ONLINE  (app.py / scripts/ask.py)
 question ──┬──► FAISS top-20 (by meaning) ──┐
            │                                ├──► RRF fuse ──► top-5 ──► numbered prompt ──► Gemini
            └──► BM25  top-20 (by keywords) ─┘                                                  │
                                                                                                ▼
            UI ◄── answer + [n]→(file, page) citations + invalid-citation check + abstention flag
```

### Component map

| Layer | Module | Technology | Responsibility |
|---|---|---|---|
| Ingestion | `src/ingestion.py` | LangChain `PyPDFLoader`, `RecursiveCharacterTextSplitter` | Text extraction, cleaning, page-bounded chunking, metadata |
| Embedding | `src/embeddings.py` | `langchain-huggingface` + Sentence Transformers | Text → 384-dim unit vectors |
| Dense index | `src/vector_store.py` | LangChain `FAISS` wrapper | Vector similarity search, persistence, add/delete |
| Sparse index | `src/bm25_index.py` | `rank_bm25` | Keyword relevance scoring |
| Fusion | `src/fusion.py` | pure Python | Reciprocal Rank Fusion |
| Retrieval | `src/retriever.py` | – | Runs both retrievers, fuses, returns `RetrievedChunk`s |
| Generation | `src/generator.py` | `google-genai` (Gemini) | Grounding prompt, API call, retries |
| Post-processing | `src/citations.py` | pure Python | Citation extraction, abstention detection, coverage |
| Orchestration | `src/pipeline.py` | – | Owns indexes, persistence, `ingest()` / `ask()` |
| Evaluation | `src/evaluation.py` | Gemini as judge | Retrieval and generation metrics |
| UI | `app.py` | Streamlit | Upload, chat, citations, retrieval debug view |

---

## 3. Component deep dive

### 3.1 Ingestion (`src/ingestion.py`)

**Loading.** `PyPDFLoader` returns one `Document` per page. We convert its 0-based `page` to a 1-based page
number, because that's what a reader sees in a PDF viewer and what a citation should say.

**Cleaning** (`clean_text`). PDF text extraction produces artefacts. We fix the ones that hurt retrieval:

- `reve-\nnue` → `revenue`: words hyphenated across lines would otherwise become two meaningless tokens.
- Runs of spaces, tabs and non-breaking spaces are collapsed.
- More than one blank line is squeezed to one.

We deliberately **don't** lowercase, strip punctuation or remove numbers. `$4,812.5` must survive intact so
the LLM can quote it exactly.

Pages with fewer than 20 characters are skipped. These are blank pages or scanned images with no text
layer, and indexing them would only add noise. The pipeline reports such files to the user as "no text".

**Chunking.** We split **each page separately**, so a chunk never spans two pages. That guarantees every
citation points at exactly one page. Settings:

- `chunk_size=800` characters. The embedding model `all-MiniLM-L6-v2` truncates input at 256 tokens
  (~1,000 characters). An 800-character chunk is fully "seen" by the model, so no text is silently ignored.
- `chunk_overlap=120`. A fact that straddles a boundary (e.g. "Revenue was … | … $4.8 billion") still
  appears whole in at least one chunk.
- Separators `["\n\n", "\n", ". ", "; ", " ", ""]`. The splitter tries paragraph breaks first, then line
  breaks (which keeps **table rows** intact), then sentences, then words.

**Metadata.** Every chunk gets `source`, `page` and a deterministic `chunk_id = "<file>::p<page>::c<n>"`.
The `chunk_id` is the join key that lets fusion recognise that FAISS and BM25 returned the *same* chunk.

### 3.1b Reading text inside images (`src/vision.py`)

Many financial PDFs paste statements in as **screenshots**, and scanned filings are nothing but images.
Text extraction only reads the text layer, so those numbers would be invisible to search. The fix is
simple and needs no OCR software:

1. **Detect.** PyMuPDF measures how much of each page is covered by images (`image_coverage`). Pages at or
   above `VISION_MIN_COVERAGE` (10%) are selected. Text-only pages are skipped, so they cost no API calls.
2. **Render.** Each selected page is rendered to a PNG at 2x zoom, sharp enough for small table digits.
3. **Read.** Gemini (multimodal) receives the image plus the text already extracted from that page, and is
   asked to transcribe only the text that is *missing*. Tables come back one row per line (`Revenue | 24,544,049 | 28,412,414`)
   with titles and year headers, so each number keeps its meaning. Photos of people get the reply `NONE`,
   which is discarded.
4. **Index.** The text becomes extra chunks for the same page, tagged `origin="image"` (chunk id
   `<file>::p<page>::img::c<n>`). It flows through BM25, FAISS, RRF and citations exactly like normal text.
   The UI marks these passages **📷 from image**.

Failures (rate limits, network) are logged and the page keeps its normal text, so ingestion never breaks.
On the PwC "financial statements" deck, 18 pages were checked and 8 yielded table text. Questions like
"What was revenue in 2019?" are now answered from the screenshot on page 19 with a correct citation.

### 3.2 Embeddings (`src/embeddings.py`)

`sentence-transformers/all-MiniLM-L6-v2` produces 384-dimensional vectors. It is small (~90 MB), fast on a
CPU and strong for semantic search. It runs **locally**: no per-token cost, and document text never leaves
the machine during indexing.

`normalize_embeddings=True` makes every vector unit length. Then **inner product = cosine similarity**, so
FAISS uses `MAX_INNER_PRODUCT` and higher scores mean more similar. Any Sentence Transformers model can be
swapped in via `EMBEDDING_MODEL` (e.g. `BAAI/bge-base-en-v1.5` for higher quality).

### 3.3 Dense retrieval: FAISS (`src/vector_store.py`)

FAISS (Facebook AI Similarity Search) stores the vectors and finds the nearest ones to the query vector. We
use LangChain's FAISS wrapper, which adds a docstore (chunk text + metadata) next to the raw index.

- `add()` builds the index the first time, then appends incrementally, using `chunk_id`s as document ids.
- `delete()` removes a document's chunks by id, which supports the UI's "✕ remove" button.
- `save()` / `load()` persist the index to `index/faiss/`, so a restart doesn't re-embed anything.

At this scale (thousands to hundreds of thousands of chunks) FAISS's default *flat* index does exact search
in milliseconds. For millions of chunks you'd switch to an approximate index (IVF / HNSW).

**What dense retrieval is good at:** paraphrase and meaning. "How profitable was the company?" finds a
chunk about "operating margin expanded to 21.2%" even though no words overlap.

**What it is bad at:** exact identifiers and numbers. To an embedding model, "FY2023" and "FY2024" are
nearly the same vector.

### 3.4 Sparse retrieval: BM25 (`src/bm25_index.py`)

BM25 is the classic search-engine ranking function. It scores a chunk by how often the query terms appear
in it, weighted by how *rare* each term is across all chunks (IDF), with saturation and length
normalisation.

The **tokenizer** is tuned for finance: the regex `[a-z0-9]+(?:[.,][0-9]+)*` keeps `4,812.5`, `21.2` and
`fy2024` as single tokens instead of splitting them into fragments. A short stopword list removes words
like "the", "what" and "was" that carry no signal.

BM25 isn't persisted separately. It is rebuilt from `chunks.json` at start-up and after each ingest, which
takes milliseconds.

**What BM25 is good at:** exact terms ("EBITDA", "Note 7", "FY2024", "$812.3"). **What it is bad at:**
synonyms ("profit" vs "net income").

### 3.5 Hybrid fusion: Reciprocal Rank Fusion (`src/fusion.py`, `src/retriever.py`)

The two retrievers fail in different ways, so combining them covers both. The difficulty is that their
scores aren't comparable: BM25 scores are unbounded (0 to 30+), while cosine similarity is in [-1, 1].
Adding or averaging them would let one dominate arbitrarily.

**RRF uses ranks instead of scores:**

```
RRF(chunk) = Σ over retrievers r of   1 / (k + rank_r(chunk))      with k = 60
```

Worked example (k = 60):

| chunk | FAISS rank | BM25 rank | RRF score |
|---|---|---|---|
| A | 1 | – | 1/61 = 0.01639 |
| B | 2 | 1 | 1/62 + 1/61 = **0.03252** |
| C | – | 2 | 1/62 = 0.01613 |

B ranks first because *both* retrievers think it's relevant, even though neither has it alone at the top
of both lists. That kind of agreement is a strong relevance signal. The constant `k` flattens the curve so
that being #1 instead of #2 in one list doesn't outweigh appearing in both lists.

**Candidate pool vs. final k.** Each retriever returns `candidate_k = 20` results, and after fusion we keep
`top_k = 5`. The wider pool lets a chunk that is #8 for BM25 and #6 for FAISS rise into the final five.

`HybridRetriever.retrieve(mode=...)` also supports `"dense"` and `"bm25"` alone. The evaluation uses these
to *measure* how much hybrid search helps, and the UI exposes them for comparison. Each `RetrievedChunk`
keeps its per-retriever ranks and raw scores, so the UI can show *why* a passage was chosen.

### 3.6 Grounded generation: Gemini (`src/generator.py`)

The retrieved chunks are formatted as **numbered passages with their provenance**:

```
[1] (source: northwind_annual_report_fy2024.pdf, page 4)
Cash flow from operating activities was $1,156.3 million. Capital expenditures ...
[2] (source: ..., page 1)
...
Question: How much free cash flow did the company generate?
```

The **system prompt** enforces the grounding contract:

1. Use only the passages. No outside knowledge.
2. Cite `[n]` after every factual sentence.
3. Copy figures exactly, with units and periods. Don't round or convert.
4. Show the formula and cited inputs for any calculation.
5. If the answer isn't there, reply with one fixed sentence:
   *"I could not find this information in the provided documents."*
6. If the context only partly answers, say what is missing.

Why each rule matters: (1) and (5) reduce hallucination, and the *fixed* sentence makes abstention
machine-detectable. (2) makes every claim verifiable. (3) prevents "≈ $4.8B" drifting into a wrong number.
(4) makes derived numbers auditable.

`temperature = 0.1` keeps answers factual and repeatable. `GeminiGenerator.complete()` retries transient
errors (rate limits, 5xx) with exponential backoff, and supports a JSON mode, which the evaluator's judge
uses.

### 3.7 Citation post-processing (`src/citations.py`, `src/pipeline.py`)

The model's text isn't trusted blindly. After generation:

- `extract_citation_numbers()` parses `[1]`, `[2, 3]` and `[3][1]`, but not `$4,812.5`.
- Each valid `n` is mapped back to `retrieved[n-1]` and becomes a `Citation(source, page, chunk_id)` that the
  UI shows as "[1] file.pdf, p. 4".
- Numbers outside `1..len(passages)` are **invalid citations**. They're a sign of a hallucinated reference,
  so the UI shows a warning and the evaluation counts them.
- `is_abstention()` detects the fixed "not found" sentence.
- `citation_coverage()` is the share of factual sentences that carry a citation.

There's also a **guard before the LLM**: if retrieval returns nothing, `ask()` returns the "not found"
message without calling Gemini, so the model never gets the chance to improvise from an empty context.

### 3.8 Pipeline and persistence (`src/pipeline.py`)

`RAGPipeline` is the single entry point used by the UI, the CLI scripts and the evaluator:

```
ingest(paths)        -> parse/chunk new PDFs, add to FAISS, rebuild BM25, save
remove_source(name)  -> delete one document from both indexes
reset()              -> wipe index/
retrieve(q, k, mode) -> list[RetrievedChunk]
ask(q, k, mode)      -> RAGResponse(answer, citations, invalid_citations, abstained, coverage, latency)
```

On-disk layout:

```
index/
├── faiss/index.faiss   vectors
├── faiss/index.pkl     LangChain docstore (written by this app; loaded with allow_dangerous_deserialization)
└── chunks.json         chunk text + metadata, the source of truth for BM25 and the document list
```

Files are de-duplicated by name. Re-uploading an indexed file is skipped rather than double-indexed, which
would otherwise duplicate every passage in the results.

The Gemini client is created **lazily**, so indexing, retrieval and retrieval evaluation all work without an
API key.

### 3.9 UI (`app.py`)

The Streamlit app has:

- **Sidebar:** multi-file PDF upload → "Index", a list of indexed documents with chunk counts and a remove
  button, a retrieval-mode selector (hybrid / dense / BM25), a top-k slider, and a toggle for retrieved
  passages.
- **Chat:** the answer, a source line (`[1] file.pdf, p. 4`), an invalid-citation warning if needed, and an
  expandable panel. The panel shows each retrieved passage with its RRF score and **BM25 rank vs FAISS
  rank**, which makes the hybrid behaviour visible.
- `@st.cache_resource` loads the embedding model and index **once per server**, not on every rerun.

---

## 4. Evaluation methodology (`src/evaluation.py`, `scripts/evaluate.py`)

"It looks right" isn't a metric. The eval set (`data/eval/eval_set.json`) labels each question with its
relevant pages, the key figures a correct answer must contain, and whether it is answerable at all.

### 4.1 Retrieval metrics (no LLM, cheap, deterministic)

Run for **bm25**, **dense** and **hybrid** on the same questions:

| Metric | Definition | Question it answers |
|---|---|---|
| **Hit@k** | share of questions with ≥1 relevant page in top k | "Did the LLM get the evidence at all?" |
| **Recall@k** | share of all relevant pages found in top k | "Did it get *all* the evidence?" |
| **MRR** | mean of 1/rank of the first relevant hit | "Was the evidence near the top?" |

This is how we *show* that hybrid retrieval improves relevance, rather than just claiming it. Typically
BM25 wins on number- and term-heavy questions, dense wins on paraphrased ones, and hybrid matches or beats
the better of the two across the set.

### 4.2 Generation metrics

| Metric | How it's computed | What it catches |
|---|---|---|
| **Faithfulness** | Gemini as a judge splits the answer into atomic claims and labels each supported or not by the retrieved context; score = supported / total | Hallucinated or distorted facts |
| **Answer accuracy** | expected figures (`answer_contains`) found in the answer, ignoring `$`, commas and spaces | Wrong or missing numbers |
| **Citation coverage** | share of factual sentences carrying `[n]` | Uncited claims |
| **Invalid citations** | `[n]` pointing at no passage | Fabricated references |
| **Correct abstention rate** | unanswerable questions answered with the "not found" sentence | Making things up when the data isn't there |
| **False abstention rate** | answerable questions wrongly declined | Over-cautious prompt or poor retrieval |

Claims the judge marks as unsupported are printed. Reading them is how you tune the system: tightening the
prompt, adjusting chunk size, raising `top_k` and so on, then re-running the eval to confirm the change
helped. That loop is how responses become more relevant and unsupported answers become rarer.

The judge runs at temperature 0 with JSON output. It is a model judgement, so it should be spot-checked.
Correct and false abstention are fully deterministic, though.

---

## 5. Key design decisions and trade-offs

| Decision | Alternative | Why this choice |
|---|---|---|
| Page-bounded chunks | Chunk across the whole document | Exact page citations; slight loss of context at page breaks (mitigated by overlap and top-k = 5) |
| 800-char chunks | Larger (2,000+) | Fits the embedding model's 256-token window; precise passages; more chunks to fuse |
| Local embeddings | Gemini / OpenAI embedding API | Free, private, offline indexing; slightly lower quality than the largest API models |
| RRF | Weighted score sum, learned re-ranker | No score calibration needed, robust, zero training; a cross-encoder re-ranker is a good next step |
| FAISS flat index | HNSW / IVF, hosted vector DB | Exact results, zero ops at this scale |
| Fixed abstention sentence | Free-form "I don't know" | Machine-detectable → measurable abstention rate |
| LLM-as-judge faithfulness | Human labelling only | Scales to every eval run; spot-check for calibration |

---

## 6. Extending the project

- **Cross-encoder re-ranking** (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) on the fused top 20 for
  higher precision.
- **Table-aware parsing** (`pdfplumber` / `camelot`), storing tables as Markdown chunks.
- **Metadata filters**: company, fiscal year and document type, so a question can say "only the 2023 10-K".
- **Query rewriting**: expand "FCF" to "free cash flow" and split multi-part questions.
- **Conversation memory**: rewrite follow-ups ("and in 2023?") into standalone questions before retrieval.
- **Streaming responses** in the UI.

---

## 7. Request lifecycle: one question end to end

1. The user types *"How much free cash flow did the company generate?"* in Streamlit.
2. `RAGPipeline.ask()` → `HybridRetriever.retrieve(mode="hybrid", top_k=5)`.
3. FAISS embeds the question and returns the 20 nearest chunks. BM25 tokenizes it to
   `["much", "free", "cash", "flow", "company", "generate"]` and returns its top 20.
4. RRF merges them. The page 4 chunk ("…free cash flow of $812.3 million") is ranked highly by both and
   comes first.
5. The top 5 chunks become numbered passages `[1]..[5]` with file and page.
6. Gemini answers: *"Free cash flow was $812.3 million, calculated as operating cash flow of
   $1,156.3 million minus capital expenditures of $344.0 million [1]."*
7. The citation parser maps `[1]` to `northwind_annual_report_fy2024.pdf, page 4`, finds no invalid
   citations, and sets coverage to 1.0.
8. The UI shows the answer, the source line, and (if expanded) the passages with their BM25 and FAISS ranks.
