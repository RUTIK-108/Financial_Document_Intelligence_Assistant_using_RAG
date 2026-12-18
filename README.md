# 📊 Financial Document Intelligence Assistant (RAG)

Ask natural-language questions about financial reports (annual reports, 10-Ks, earnings releases) and get
answers that are **grounded in the documents** and **cite the source file and page**.

**Stack:** Python · LangChain · FAISS · Sentence Transformers · BM25 · Reciprocal Rank Fusion · Gemini API · Streamlit

> For the full design, the reasoning behind each decision and a module-by-module code walkthrough,
> see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Architecture at a glance

```mermaid
flowchart LR
    subgraph Ingestion["① Ingestion (offline, once per PDF)"]
        A[PDF files] --> B[PyPDFLoader<br/>page-by-page text]
        B --> C[Clean text<br/>de-hyphenate, whitespace]
        C --> D[RecursiveCharacterTextSplitter<br/>800 chars, 120 overlap,<br/>never crosses a page]
        D --> E[Chunks + metadata<br/>source, page, chunk_id]
    end

    subgraph Indexes["② Indexes (persisted in index/)"]
        E --> F[Sentence Transformers<br/>all-MiniLM-L6-v2]
        F --> G[(FAISS<br/>cosine / inner product)]
        E --> H[(BM25<br/>keyword index)]
    end

    subgraph Query["③ Query time"]
        Q[User question] --> G
        Q --> H
        G -- top 20 by meaning --> R[Reciprocal Rank Fusion]
        H -- top 20 by keywords --> R
        R -- top 5 passages --> P[Prompt builder<br/>numbered passages]
        P --> L[Gemini API<br/>grounded answer + citation rules]
        L --> V[Citation parser<br/>maps n to file + page,<br/>flags invalid ones]
        V --> UI[Streamlit chat UI]
    end

    subgraph Eval["④ Evaluation"]
        ES[eval_set.json] --> M1[Retrieval: Hit@k, Recall@k, MRR<br/>BM25 vs FAISS vs Hybrid]
        ES --> M2[Generation: faithfulness LLM-judge,<br/>accuracy, citation coverage, abstention]
    end
```

## Project structure

```
├── app.py                      Streamlit chat UI
├── src/
│   ├── config.py               all settings (overridable via .env)
│   ├── ingestion.py            PDF -> clean pages -> page-bounded chunks
│   ├── vision.py               reads text inside screenshots / scanned pages (PyMuPDF + Gemini)
│   ├── embeddings.py           Sentence Transformers embedding model
│   ├── vector_store.py         FAISS dense index (save / load / add / delete)
│   ├── bm25_index.py           BM25 keyword index with finance-aware tokenizer
│   ├── fusion.py               Reciprocal Rank Fusion
│   ├── retriever.py            Hybrid retriever (dense + BM25 -> RRF)
│   ├── generator.py            Gemini prompt + call (grounding rules)
│   ├── citations.py            citation parsing, abstention, coverage
│   ├── pipeline.py             orchestrates everything; persistence
│   └── evaluation.py           retrieval + faithfulness metrics
├── scripts/
│   ├── make_sample_report.py   builds a sample annual report PDF (fictional company)
│   ├── ingest.py               index PDFs from the CLI
│   ├── ask.py                  ask one question from the CLI
│   └── evaluate.py             run the evaluation suite
├── data/
│   ├── sample/                 sample PDF
│   └── eval/eval_set.json      labelled questions (relevant pages + expected figures)
├── tests/                      unit tests (no model / API needed)
└── docs/ARCHITECTURE.md        detailed design + explanations
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env          # macOS/Linux: cp .env.example .env
# then edit .env and set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
```

The first run downloads the embedding model (~90 MB) from Hugging Face.

## Run it

```bash
# 1. Create the sample report and index it
python scripts/make_sample_report.py
python scripts/ingest.py data/sample

# 2. Ask from the CLI...
python scripts/ask.py "What was free cash flow in fiscal 2024 and how was it calculated?"

# ...or launch the web app (upload your own PDFs from the sidebar)
streamlit run app.py

# 3. Evaluate
python scripts/evaluate.py --retrieval-only   # BM25 vs FAISS vs Hybrid, no API calls
python scripts/evaluate.py                    # + answer faithfulness, accuracy, abstention

# 4. Unit tests
pytest
```

## Example

**Q:** *How much revenue did the Cloud Services segment generate in FY2024 and how fast did it grow?*

> Cloud Services revenue was $2,905.3 million in fiscal 2024, up from $2,498.1 million in fiscal 2023 [1].
> This was growth of 16.3% year over year, driven by new enterprise customers and higher consumption of the
> data platform [1].
>
> Sources: **[1]** northwind_annual_report_fy2024.pdf, p. 2

**Q:** *What was Northwind's revenue in fiscal 2019?*

> I could not find this information in the provided documents.

## Using your own documents

1. Drop PDFs into the app's sidebar (or `python scripts/ingest.py path/to/folder`).
2. To evaluate on them, write questions in `data/eval/eval_set.json` in this format:

```json
{
  "question": "What was total revenue in fiscal 2024?",
  "relevant": [{"source": "your_file.pdf", "page": 42}],
  "answer_contains": ["4,812.5"]
}
```

Add `"answerable": false` for questions the documents cannot answer. These check that the model declines
instead of making up an answer.

## Configuration (.env)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | required for answering |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | any Gemini text model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | any Sentence Transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 120 | characters |
| `TOP_K` | 5 | passages sent to the LLM |
| `CANDIDATE_K` | 20 | candidates per retriever before fusion |
| `RRF_K` | 60 | RRF smoothing constant |

If you change `EMBEDDING_MODEL` or the chunk settings, rebuild the index: `python scripts/ingest.py <folder> --reset`.

## Limitations

- Text inside screenshots, charts and scanned pages is read with Gemini vision while indexing (`VISION_OCR=true`).
  Only pages where images cover at least 10% of the page are sent, so text-only PDFs cost nothing extra.
  Indexing image-heavy PDFs is slower (about 5 s per image page).
- Complex tables are extracted as text rows. That works for most statements, but merged cells can lose structure.
- The LLM-as-judge faithfulness score is itself a model judgement. Treat it as a signal and spot-check the flagged claims.
