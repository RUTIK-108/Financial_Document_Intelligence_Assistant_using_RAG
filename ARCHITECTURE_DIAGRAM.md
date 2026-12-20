# Architecture and Tech Stack

The Financial Document Intelligence Assistant answers questions about financial PDFs. It finds the relevant
passages with hybrid search, asks Gemini to answer from those passages only, and cites the source file and page.

## Architecture diagram

```mermaid
flowchart TB
    USER(["User"])
    UI["Streamlit UI<br/>app.py"]
    USER --> UI

    subgraph INGEST["1. Indexing: once per PDF"]
        PDF["Uploaded PDF"]
        TEXT["Extract and clean text<br/>PyPDFLoader"]
        VISION["Read images and scanned pages<br/>PyMuPDF + Gemini vision"]
        CHUNK["Split into chunks<br/>800 characters, 120 overlap"]
        EMBED["Create embeddings<br/>all-MiniLM-L6-v2"]
        PDF --> TEXT --> CHUNK
        PDF --> VISION --> CHUNK
        CHUNK --> EMBED
    end

    subgraph STORE["2. Storage: index folder"]
        FAISS[("FAISS index<br/>vectors")]
        JSON[("chunks.json<br/>text, file, page")]
    end

    subgraph QUERY["3. Question answering"]
        Q["User question"]
        DENSE["Semantic search<br/>MiniLM + FAISS, top 20"]
        SPARSE["Keyword search<br/>BM25, top 20"]
        RRF["Reciprocal Rank Fusion<br/>keeps top 5 passages"]
        LLM["Gemini API<br/>answers from the passages"]
        CITE["Citation check<br/>maps each number to file and page"]
        ANSWER["Answer with page citations"]
        Q --> DENSE --> RRF
        Q --> SPARSE --> RRF
        RRF --> LLM --> CITE --> ANSWER
    end

    UI -->|"upload"| PDF
    UI -->|"ask"| Q
    EMBED --> FAISS
    CHUNK --> JSON
    FAISS --> DENSE
    JSON -->|"BM25 rebuilt in memory"| SPARSE
    ANSWER -->|"shown in chat"| USER

    classDef ui fill:#8A2D1F,stroke:#5E1C12,color:#FFFFFF
    classDef step fill:#FBF8F2,stroke:#8A2D1F,color:#1F1B16
    classDef store fill:#E9DDBF,stroke:#9A6A12,color:#1F1B16
    classDef model fill:#DDE2C6,stroke:#56602A,color:#1F1B16
    class USER,UI ui
    class PDF,TEXT,CHUNK,Q,SPARSE,RRF,CITE,ANSWER step
    class FAISS,JSON store
    class VISION,EMBED,DENSE,LLM model
```

Green boxes use a pretrained AI model, and yellow boxes are saved to disk.

## How it works

1. **Indexing:** each PDF is read page by page and split into chunks. A chunk never crosses a page, so every
   citation points to exactly one page.
2. **Storage:** the vectors are saved in FAISS, and the chunk text with its file name and page in `chunks.json`.
3. **Search:** each question runs through semantic search and keyword search. Reciprocal Rank Fusion combines
   the two ranked lists.
4. **Answer:** Gemini receives the top passages and writes a cited answer. Citations that match no passage are
   flagged.

The numbers shown are the defaults. They can be changed in `.env`, and the search mode and number of passages
can also be changed in the sidebar.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Language | Python | Whole project |
| User interface | Streamlit | Uploads, chat, evidence panel |
| RAG components | LangChain | PDF loading, text splitting, FAISS and embedding wrappers |
| PDF text | pypdf | Extracting page text |
| PDF images | PyMuPDF | Finding and rendering pages that contain images |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Turning text into vectors |
| Vector search | FAISS | Finding passages by meaning |
| Keyword search | BM25 (`rank-bm25`) | Finding exact terms and figures |
| Rank fusion | Reciprocal Rank Fusion (custom code) | Combining both searches |
| LLM | Google Gemini API (`google-genai`) | Writing answers and reading images |
| Configuration | python-dotenv | Settings and API key |
| Testing | pytest | Unit tests |
| Hosting | Streamlit Community Cloud | Live app |
