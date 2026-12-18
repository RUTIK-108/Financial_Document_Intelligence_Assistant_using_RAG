"""Streamlit UI: upload financial PDFs and chat with them, with page-level citations.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import settings
from src.pipeline import RAGPipeline, RAGResponse

st.set_page_config(page_title="FinDoc Intelligence", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

MODE_LABELS = {"hybrid": "Hybrid", "dense": "Semantic", "bm25": "Keyword"}
MODE_CAPTIONS = ["BM25 + FAISS fused with RRF", "FAISS vector search only", "BM25 keyword search only"]
SUGGESTIONS = [
    "What was total revenue in fiscal 2024 and how did it change?",
    "Break down revenue by segment with growth rates.",
    "How much free cash flow was generated, and how was it calculated?",
    "What are the main risk factors?",
    "What is the guidance for fiscal 2025?",
    "What was revenue in fiscal 2019?",
]
_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# A rising "stock chart" line + soft fill, drawn along the bottom of the page.
_CHART_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 300' preserveAspectRatio='none'>"
    "<path d='M0 270 L70 255 L140 262 L210 228 L280 238 L350 200 L420 214 L490 172 L560 186 L630 140 "
    "L700 156 L770 112 L840 126 L910 84 L980 98 L1050 58 L1120 70 L1200 30 L1200 300 L0 300 Z' "
    "fill='rgba(52,211,153,0.07)'/>"
    "<path d='M0 270 L70 255 L140 262 L210 228 L280 238 L350 200 L420 214 L490 172 L560 186 L630 140 "
    "L700 156 L770 112 L840 126 L910 84 L980 98 L1050 58 L1120 70 L1200 30' fill='none' "
    "stroke='rgba(52,211,153,0.28)' stroke-width='2.5'/></svg>"
)

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1150px;}

/* Green background with a design: glows + chart line + faint grid */
.stApp {
  background-color: #04170F;
  background-image:
    radial-gradient(circle at 12% 8%, rgba(16,185,129,.28), transparent 38%),
    radial-gradient(circle at 92% 30%, rgba(132,204,22,.12), transparent 35%),
    radial-gradient(circle at 70% 95%, rgba(52,211,153,.16), transparent 45%),
    url("CHART_SVG"),
    linear-gradient(rgba(52,211,153,.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(52,211,153,.06) 1px, transparent 1px);
  background-size: auto, auto, auto, 100% 38vh, 44px 44px, 44px 44px;
  background-position: 0 0, 0 0, 0 0, bottom, 0 0, 0 0;
  background-repeat: no-repeat, no-repeat, no-repeat, no-repeat, repeat, repeat;
  background-attachment: fixed;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #073222 0%, #041C13 100%);
  border-right: 1px solid rgba(52,211,153,.18);
}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {background: transparent;}

.hero {padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
       background: linear-gradient(135deg, rgba(16,185,129,.30), rgba(6,78,59,.45) 60%, rgba(132,204,22,.14));
       border: 1px solid rgba(52,211,153,.30); box-shadow: 0 8px 30px rgba(0,0,0,.25);}
.hero h1 {font-size: 1.7rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {margin: 0; color: #A7C4B5; font-size: .95rem;}
.badges {margin-top: .8rem; display: flex; gap: .4rem; flex-wrap: wrap;}
.badge {font-size: .72rem; padding: .2rem .6rem; border-radius: 999px; color: #D1FAE5;
        background: rgba(4,23,15,.45); border: 1px solid rgba(52,211,153,.30);}

.stat {border-radius: 12px; padding: .75rem 1rem; background: rgba(10,42,29,.82);
       border: 1px solid rgba(52,211,153,.20); border-left: 3px solid #34D399; margin-bottom: .6rem;}
.stat .label {font-size: .7rem; text-transform: uppercase; letter-spacing: .06em; color: #8FB8A3;}
.stat .value {font-size: 1.35rem; font-weight: 700; color: #ECFDF5; margin-top: .1rem;}

.cite {display: inline-block; min-width: 1.2rem; padding: 0 .3rem; margin: 0 .08rem;
       border-radius: 6px; background: rgba(16,185,129,.18); color: #34D399; font-size: .7rem;
       font-weight: 700; text-align: center; vertical-align: super; line-height: 1.15rem;}
.chips {display: flex; gap: .4rem; flex-wrap: wrap; margin: .7rem 0 .2rem;}
.chip {font-size: .78rem; padding: .25rem .7rem; border-radius: 999px; color: #D1FAE5;
       background: rgba(16,185,129,.12); border: 1px solid rgba(52,211,153,.35);}
.chip b {color: #FDE68A; margin-right: .3rem;}
.meta {font-size: .75rem; color: #7FA592; margin-top: .45rem;}

.passage {border: 1px solid rgba(52,211,153,.16); border-radius: 12px; padding: .8rem 1rem;
          margin-bottom: .6rem; background: rgba(5,30,20,.85);}
.passage.cited {border-color: rgba(52,211,153,.6);}
.passage-head {display: flex; justify-content: space-between; align-items: center; gap: .5rem;
               margin-bottom: .45rem; flex-wrap: wrap;}
.passage-title {font-weight: 600; font-size: .85rem; color: #ECFDF5;}
.passage-body {font-size: .82rem; color: #C6DDD1; white-space: pre-wrap; line-height: 1.55;}
.rank {font-size: .68rem; padding: .12rem .5rem; border-radius: 999px; margin-left: .25rem;}
.rank.bm25 {background: rgba(245,158,11,.15); color: #FBBF24;}
.rank.dense {background: rgba(139,92,246,.15); color: #C4B5FD;}
.rank.rrf {background: rgba(16,185,129,.15); color: #34D399;}
.rank.used {background: rgba(16,185,129,.25); color: #6EE7B7;}
.rank.img {background: rgba(236,72,153,.15); color: #F9A8D4;}

.status {font-size: .8rem; color: #8FB8A3; margin-bottom: .6rem;}
.dot {height: 8px; width: 8px; border-radius: 50%; display: inline-block; margin-right: .4rem;}
.dot.ok {background: #34D399; box-shadow: 0 0 8px #34D399;} .dot.bad {background: #EF4444;}
.docname {font-size: .85rem; font-weight: 600; color: #ECFDF5; word-break: break-all;}
.docmeta {font-size: .72rem; color: #8FB8A3;}
.welcome {text-align: center; padding: 1.2rem 0 .6rem;}
.welcome h3 {margin-bottom: .2rem;}
.welcome p {color: #8FB8A3; font-size: .9rem;}
</style>
""".replace("CHART_SVG", _CHART_SVG)


@st.cache_resource(show_spinner="Loading embedding model and index...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


# ---------------------------------------------------------------- helpers
def _safe(text: str) -> str:
    """Escape HTML, and '$' so Streamlit doesn't render "$812.3 ... $344.0" as a LaTeX formula."""
    return html.escape(text, quote=False).replace("$", "&#36;")


def _strip_latex(text: str) -> str:
    """Turn stray LaTeX like $$\\text{FCF} = \\text{A} - \\text{B}$$ into plain text."""
    text = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", text)
    text = text.replace("$$", "").replace("\\times", "×").replace("\\%", "%")
    return re.sub(r"\\(?:left|right)", "", text)


def format_answer(answer: str) -> str:
    text = html.escape(_strip_latex(answer), quote=False).replace("$", "\\$")
    return _CITE_RE.sub(
        lambda m: "".join(f'<span class="cite">{n.strip()}</span>' for n in m.group(1).split(",")), text
    )


def stat_card(col, label: str, value) -> None:
    col.markdown(f'<div class="stat"><div class="label">{label}</div><div class="value">{value}</div></div>',
                 unsafe_allow_html=True)


def render_response(resp: RAGResponse, mode: str, show_details: bool) -> None:
    if resp.abstained:
        st.info(resp.answer, icon="🔎")
    else:
        st.markdown(format_answer(resp.answer), unsafe_allow_html=True)

    if resp.citations:
        chips = "".join(f'<span class="chip"><b>{c.number}</b>📄 {_safe(c.source)} · p.{c.page}</span>'
                        for c in resp.citations)
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    if resp.invalid_citations:
        st.warning(f"The model cited passages that don't exist: {resp.invalid_citations}", icon="⚠️")

    meta = [f"⏱ {resp.latency_s:.1f}s", f"{len(resp.retrieved)} passages", f"{MODE_LABELS[mode]} retrieval"]
    if not resp.abstained:
        meta.append(f"{resp.citation_coverage:.0%} of sentences cited")
    st.markdown(f'<div class="meta">{" · ".join(meta)}</div>', unsafe_allow_html=True)

    if not (show_details and resp.retrieved):
        return
    cited = {c.number for c in resp.citations}
    with st.expander("🔍 Evidence & retrieval details"):
        tab_passages, tab_ranking = st.tabs(["Passages", "Ranking"])
        with tab_passages:
            for i, c in enumerate(resp.retrieved, start=1):
                badges = f'<span class="rank rrf">RRF {c.score:.4f}</span>'
                if "bm25" in c.ranks:
                    badges += f'<span class="rank bm25">BM25 #{c.ranks["bm25"]}</span>'
                if "dense" in c.ranks:
                    badges += f'<span class="rank dense">FAISS #{c.ranks["dense"]}</span>'
                if c.document.metadata.get("origin") == "image":
                    badges += '<span class="rank img">📷 from image</span>'
                if i in cited:
                    badges += '<span class="rank used">✓ cited</span>'
                st.markdown(
                    f'<div class="passage{" cited" if i in cited else ""}">'
                    f'<div class="passage-head"><span class="passage-title">[{i}] {_safe(c.source)} · page {c.page}'
                    f'</span><span>{badges}</span></div>'
                    f'<div class="passage-body">{_safe(c.text)}</div></div>',
                    unsafe_allow_html=True,
                )
        with tab_ranking:
            df = pd.DataFrame([{
                "#": i,
                "Source": c.source,
                "Page": c.page,
                "RRF score": c.score,
                "BM25 rank": c.ranks.get("bm25"),
                "FAISS rank": c.ranks.get("dense"),
                "Cited": i in cited,
            } for i, c in enumerate(resp.retrieved, start=1)])
            top = float(df["RRF score"].max()) or 1.0
            st.dataframe(df, hide_index=True, column_config={
                "RRF score": st.column_config.ProgressColumn(format="%.4f", min_value=0.0, max_value=top),
                "BM25 rank": st.column_config.NumberColumn(format="#%d"),
                "FAISS rank": st.column_config.NumberColumn(format="#%d"),
            })
            st.caption("RRF score = Σ 1 / (60 + rank) across retrievers. Passages ranked well by both "
                       "BM25 and FAISS rise to the top. An empty rank means that retriever didn't return it.")


def transcript_markdown(messages: list[dict]) -> str:
    lines = [f"# FinDoc Intelligence: chat transcript\n_Exported {datetime.now():%Y-%m-%d %H:%M}_\n"]
    for m in messages:
        if m["role"] == "user":
            lines.append(f"\n## Q: {m['content']}\n")
        else:
            r: RAGResponse = m["response"]
            lines.append(r.answer + "\n")
            for c in r.citations:
                lines.append(f"- [{c.number}] {c.source}, page {c.page}")
    return "\n".join(lines)


# ---------------------------------------------------------------- state
st.markdown(CSS, unsafe_allow_html=True)
pipeline = get_pipeline()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)
sources = pipeline.indexed_sources()
pages_per_source: dict[str, int] = {}
image_pages_per_source: dict[str, int] = {}
for chunk in pipeline.chunks:
    pages_per_source.setdefault(chunk.metadata["source"], set()).add(chunk.metadata["page"])
    if chunk.metadata.get("origin") == "image":
        image_pages_per_source.setdefault(chunk.metadata["source"], set()).add(chunk.metadata["page"])
pages_per_source = {k: len(v) for k, v in pages_per_source.items()}
image_pages_per_source = {k: len(v) for k, v in image_pages_per_source.items()}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 📊 FinDoc Intelligence")
    if settings.gemini_api_key:
        st.markdown(f'<div class="status"><span class="dot ok"></span>Gemini connected · '
                    f'<code>{settings.gemini_model}</code></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status"><span class="dot bad"></span>GEMINI_API_KEY missing: add it to '
                    '<code>.env</code> and restart</div>', unsafe_allow_html=True)

    st.markdown("#### 📁 Document library")
    uploaded = st.file_uploader("Upload financial reports", type=["pdf"], accept_multiple_files=True,
                                label_visibility="collapsed")
    if st.button("⚡ Index documents", disabled=not uploaded, type="primary", width="stretch"):
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in uploaded:
            dest = settings.upload_dir / Path(f.name).name
            dest.write_bytes(f.getbuffer())
            paths.append(dest)
        bar = st.progress(0.0, text="Extracting text...")

        def on_progress(file_name: str, done: int, total: int, page: int) -> None:
            bar.progress(done / total, text=f"📷 Reading images in {file_name}: page {page} ({done}/{total})")

        with st.spinner("Parsing, reading images, chunking and embedding..."):
            result = pipeline.ingest(paths, progress=on_progress)
        bar.empty()
        if result["added"]:
            st.toast(f"Indexed {len(result['added'])} file(s) · {result['new_chunks']} chunks · "
                     f"text read from images on {result['image_pages']} page(s)", icon="✅")
        if result["skipped"]:
            st.toast("Already indexed: " + ", ".join(result["skipped"]), icon="ℹ️")
        if result["no_text"]:
            st.warning("No extractable text (scanned PDF?): " + ", ".join(result["no_text"]))
        st.rerun()

    if sources:
        for name, count in sources.items():
            with st.container(border=True):
                col1, col2 = st.columns([5, 1], vertical_alignment="center")
                col1.markdown(f'<div class="docname">📄 {_safe(name)}</div>'
                              f'<div class="docmeta">{pages_per_source.get(name, 0)} pages · {count} chunks'
                              + (f' · 📷 {image_pages_per_source[name]} read from images'
                                 if image_pages_per_source.get(name) else '') + '</div>',
                              unsafe_allow_html=True)
                if col2.button("✕", key=f"rm_{name}", help=f"Remove {name} from the index"):
                    pipeline.remove_source(name)
                    st.rerun()
    else:
        st.caption("No documents yet. Upload a PDF above, or run `python scripts/make_sample_report.py` "
                   "then `python scripts/ingest.py data/sample`.")

    st.divider()
    st.markdown("#### ⚙️ Retrieval")
    mode = st.radio("Retrieval mode", list(MODE_LABELS), format_func=MODE_LABELS.get,
                    captions=MODE_CAPTIONS, label_visibility="collapsed")
    top_k = st.slider("Passages sent to the LLM", 2, 10, settings.top_k)
    show_details = st.toggle("Show evidence panel", value=True)

    st.divider()
    col_a, col_b = st.columns(2)
    if col_a.button("🗑 Clear chat", width="stretch", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    col_b.download_button("⬇ Export", data=transcript_markdown(st.session_state.messages),
                          file_name="findoc_chat.md", mime="text/markdown", width="stretch",
                          disabled=not st.session_state.messages)

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="hero"><h1>📊 Financial Document Intelligence</h1>'
    '<p>Ask questions about annual reports, 10-Ks and earnings releases. Every answer is grounded in your '
    'documents and cites the exact page.</p>'
    '<div class="badges"><span class="badge">🔎 Hybrid BM25 + FAISS</span>'
    '<span class="badge">🔀 Reciprocal Rank Fusion</span><span class="badge">✨ Gemini</span>'
    '<span class="badge">📑 Page-level citations</span></div></div>',
    unsafe_allow_html=True,
)
c1, c2, c3, c4 = st.columns(4)
stat_card(c1, "Documents", len(sources))
stat_card(c2, "Pages indexed", sum(pages_per_source.values()))
stat_card(c3, "Chunks", len(pipeline.chunks))
stat_card(c4, "Questions asked", sum(1 for m in st.session_state.messages if m["role"] == "user"))

# ---------------------------------------------------------------- chat
if not st.session_state.messages:
    st.markdown('<div class="welcome"><h3>What would you like to know?</h3>'
                '<p>Pick an example or type your own question below.</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if cols[i % 2].button(suggestion, key=f"sugg_{i}", width="stretch", disabled=not sources):
            st.session_state.pending = suggestion
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "📊"):
        if msg["role"] == "assistant":
            render_response(msg["response"], msg["mode"], show_details)
        else:
            st.markdown(_safe(msg["content"]), unsafe_allow_html=True)

typed = st.chat_input("Ask about revenue, margins, cash flow, risks, guidance...", disabled=not sources)
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(_safe(question), unsafe_allow_html=True)
    with st.chat_message("assistant", avatar="📊"):
        try:
            with st.spinner("Searching documents and composing a grounded answer..."):
                response = pipeline.ask(question, top_k=top_k, mode=mode)
        except Exception as exc:  # surface API/config errors in the UI instead of a stack trace
            st.session_state.messages.pop()
            st.error(f"Something went wrong: {exc}", icon="🚨")
            st.stop()
    st.session_state.messages.append({"role": "assistant", "response": response, "mode": mode})
    st.rerun()  # re-render through the history loop so the stats and export button update
