"""Streamlit UI: upload financial PDFs and chat with them, with page-level citations.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import math
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

from src.config import settings
from src.pipeline import RAGPipeline, RAGResponse

st.set_page_config(page_title="FinDoc Intelligence", page_icon=":material/receipt_long:", layout="wide",
                   initial_sidebar_state="expanded")

USER_AVATAR, BOT_AVATAR = ":material/person:", ":material/receipt_long:"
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

def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg)


def _guilloche_svg() -> str:
    """Engraved, banknote-style interference waves for the masthead."""
    lines = []
    for k in range(16):
        pts = " ".join(
            f"{x},{60 + 30 * math.sin(x / 34 + k * 0.38) * math.cos(x / 160 - k * 0.21):.1f}"
            for x in range(0, 601, 5)
        )
        lines.append(f"<polyline points='{pts}'/>")
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 120' preserveAspectRatio='none'>"
            "<g fill='none' stroke='#8A2D1F' stroke-opacity='.20' stroke-width='.7'>"
            + "".join(lines) + "</g></svg>")


# Fine paper grain, tiled over the whole page.
_GRAIN_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'>"
    "<filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/>"
    "<feColorMatrix values='0 0 0 0 .35  0 0 0 0 .28  0 0 0 0 .2  0 0 0 .07 0'/></filter>"
    "<rect width='100%' height='100%' filter='url(#n)'/></svg>"
)

# Palette: warm ledger paper, iron-gall ink, oxblood accent, ochre + olive for secondary marks.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --paper: #F4EFE6; --paper-2: #EBE4D6; --card: #FBF8F2;
  --ink: #1F1B16; --ink-2: #4A4238; --muted: #7A6F61; --rule: #D6CBB8;
  --ox: #8A2D1F; --ox-soft: rgba(138,45,31,.08); --ochre: #9A6A12; --olive: #56602A; --plum: #6B3A57;
  --serif: 'Newsreader', Georgia, serif; --sans: 'IBM Plex Sans', system-ui, sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, monospace;
}
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; max-width: 1080px;}

.stApp {font-family: var(--sans); color: var(--ink);
  background-color: var(--paper);
  background-image:
    url("GRAIN_URI"),
    repeating-linear-gradient(180deg, transparent 0 31px, rgba(122,111,97,.13) 31px 32px);
  background-attachment: fixed;
}
/* Ledger margin: a double red rule down the left edge of the main column */
[data-testid="stMain"] {
  background-image: linear-gradient(90deg, transparent 38px, rgba(138,45,31,.28) 38px 39px,
                                    transparent 39px 42px, rgba(138,45,31,.28) 42px 43px, transparent 43px);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: var(--serif); font-weight: 600; color: var(--ink);
  letter-spacing: -.01em;}
code {font-family: var(--mono); background: var(--paper-2); color: var(--ox);}

[data-testid="stSidebar"] {background: var(--paper-2); border-right: 1px solid var(--rule);}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {background: var(--card);
  border-radius: 3px;}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {background: transparent;}

.stButton button, .stDownloadButton button {border-radius: 3px; font-family: var(--sans); font-weight: 500;
  border: 1px solid var(--rule); background: var(--card); color: var(--ink);}
.stButton button:hover, .stDownloadButton button:hover {border-color: var(--ox); color: var(--ox);}
.stButton button[kind="primary"] {background: var(--ox); border-color: var(--ox); color: #FBF8F2;}
.stButton button[kind="primary"]:hover {background: #6F2318; color: #FBF8F2;}
[data-testid="stChatInput"] {border-radius: 3px;}
[data-testid="stChatInput"] > div {border-radius: 3px; border: 1px solid var(--ink-2); background: var(--card);}
[data-testid="stChatMessage"] {background: transparent; border-bottom: 1px solid var(--rule);
  border-radius: 0; padding: 1rem .25rem;}
[data-testid="stExpander"] details {border-radius: 3px; border-color: var(--rule); background: var(--card);}

.brand {font-family: var(--serif); font-size: 1.35rem; font-weight: 600; line-height: 1.1;
  border-bottom: 3px double var(--ink); padding-bottom: .45rem; margin-bottom: .6rem;}
.brand span {display: block; font-family: var(--mono); font-size: .62rem; font-weight: 400;
  letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-top: .3rem;}
.side-h {font-family: var(--mono); font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: .9rem 0 .4rem; border-bottom: 1px solid var(--rule); padding-bottom: .25rem;}

.masthead {position: relative; padding: .2rem 0 1.1rem; margin-bottom: .2rem;
  border-bottom: 3px double var(--ink);
  background: url("GUILLOCHE_URI") right center / 52% 100% no-repeat;}
.kicker {font-family: var(--mono); font-size: .7rem; letter-spacing: .16em; text-transform: uppercase;
  color: var(--ox);}
.masthead h1 {font-size: 2.6rem; line-height: 1.05; margin: .35rem 0 .5rem; padding: 0; max-width: 16ch;}
.masthead p {margin: 0; color: var(--ink-2); font-size: 1rem; max-width: 58ch; line-height: 1.55;}
.stack {margin-top: .8rem; font-family: var(--mono); font-size: .7rem; color: var(--muted);
  letter-spacing: .04em;}
.stack b {color: var(--ink-2); font-weight: 500;}

.ticker {display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--ink);
  margin-bottom: 1.4rem;}
.ticker > div {padding: .7rem 1rem .75rem; border-left: 1px solid var(--rule);}
.ticker > div:first-child {border-left: none; padding-left: 0;}
.ticker .label {font-family: var(--mono); font-size: .64rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted);}
.ticker .value {font-family: var(--serif); font-size: 1.9rem; font-weight: 600; color: var(--ink);
  line-height: 1.1; font-variant-numeric: tabular-nums;}

.cite {font-family: var(--mono); font-size: .66rem; font-weight: 500; color: var(--ox);
  vertical-align: super; margin: 0 .06rem; padding: 0 .18rem; border-bottom: 1px solid var(--ox);}
.chips {display: flex; gap: .4rem; flex-wrap: wrap; margin: .8rem 0 .2rem;}
.chip {font-size: .76rem; padding: .2rem .55rem; border-radius: 2px; color: var(--ink-2);
  background: var(--card); border: 1px solid var(--rule);}
.chip b {font-family: var(--mono); color: var(--ox); margin-right: .35rem; font-weight: 500;}
.meta {font-family: var(--mono); font-size: .68rem; color: var(--muted); margin-top: .5rem;
  letter-spacing: .02em;}

.passage {border: 1px solid var(--rule); border-left: 3px solid var(--rule); border-radius: 2px;
  padding: .8rem 1rem; margin-bottom: .6rem; background: var(--card);}
.passage.cited {border-left-color: var(--ox);}
.passage-head {display: flex; justify-content: space-between; align-items: center; gap: .5rem;
  margin-bottom: .45rem; flex-wrap: wrap;}
.passage-title {font-weight: 600; font-size: .84rem; color: var(--ink);}
.passage-body {font-family: var(--serif); font-size: .95rem; color: var(--ink-2); white-space: pre-wrap;
  line-height: 1.55;}
.rank {font-family: var(--mono); font-size: .64rem; padding: .1rem .4rem; border-radius: 2px;
  margin-left: .25rem; border: 1px solid currentColor;}
.rank.bm25 {color: var(--ochre);} .rank.dense {color: var(--olive);} .rank.rrf {color: var(--ox);}
.rank.used {color: #FBF8F2; background: var(--ox); border-color: var(--ox);} .rank.img {color: var(--plum);}

.status {font-family: var(--mono); font-size: .7rem; color: var(--muted); margin-bottom: .4rem;}
.dot {height: 7px; width: 7px; border-radius: 50%; display: inline-block; margin-right: .4rem;}
.dot.ok {background: var(--olive);} .dot.bad {background: var(--ox);}
.docname {font-size: .84rem; font-weight: 600; color: var(--ink); word-break: break-all;}
.docmeta {font-family: var(--mono); font-size: .66rem; color: var(--muted); margin-top: .1rem;}
.welcome {padding: .4rem 0 .8rem;}
.welcome h3 {font-size: 1.5rem; margin: .3rem 0 .2rem; padding: 0;}
.welcome p {color: var(--muted); font-size: .9rem; margin: 0;}
</style>
""".replace("GRAIN_URI", _svg_uri(_GRAIN_SVG)).replace("GUILLOCHE_URI", _svg_uri(_guilloche_svg()))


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


def ticker(stats: list[tuple[str, object]]) -> None:
    cells = "".join(f'<div><div class="label">{label}</div><div class="value">{value:,}</div></div>'
                    for label, value in stats)
    st.markdown(f'<div class="ticker">{cells}</div>', unsafe_allow_html=True)


def render_response(resp: RAGResponse, mode: str, show_details: bool) -> None:
    if resp.abstained:
        st.info(resp.answer, icon=":material/search_off:")
    else:
        st.markdown(format_answer(resp.answer), unsafe_allow_html=True)

    if resp.citations:
        chips = "".join(f'<span class="chip"><b>{c.number}</b>{_safe(c.source)} · p.{c.page}</span>'
                        for c in resp.citations)
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    if resp.invalid_citations:
        st.warning(f"The model cited passages that don't exist: {resp.invalid_citations}", icon=":material/warning:")

    meta = [f"{resp.latency_s:.1f}s", f"{len(resp.retrieved)} passages", f"{MODE_LABELS[mode]} retrieval"]
    if not resp.abstained:
        meta.append(f"{resp.citation_coverage:.0%} of sentences cited")
    st.markdown(f'<div class="meta">{" · ".join(meta)}</div>', unsafe_allow_html=True)

    if not (show_details and resp.retrieved):
        return
    cited = {c.number for c in resp.citations}
    with st.expander("Evidence & retrieval details", icon=":material/fact_check:"):
        tab_passages, tab_ranking = st.tabs(["Passages", "Ranking"])
        with tab_passages:
            for i, c in enumerate(resp.retrieved, start=1):
                badges = f'<span class="rank rrf">RRF {c.score:.4f}</span>'
                if "bm25" in c.ranks:
                    badges += f'<span class="rank bm25">BM25 #{c.ranks["bm25"]}</span>'
                if "dense" in c.ranks:
                    badges += f'<span class="rank dense">FAISS #{c.ranks["dense"]}</span>'
                if c.document.metadata.get("origin") == "image":
                    badges += '<span class="rank img">from image</span>'
                if i in cited:
                    badges += '<span class="rank used">cited</span>'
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
    st.markdown('<div class="brand">FinDoc Intelligence<span>Filings research desk</span></div>',
                unsafe_allow_html=True)
    if settings.gemini_api_key:
        st.markdown(f'<div class="status"><span class="dot ok"></span>Gemini connected · '
                    f'<code>{settings.gemini_model}</code></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status"><span class="dot bad"></span>GEMINI_API_KEY missing: add it to '
                    '<code>.env</code> and restart</div>', unsafe_allow_html=True)

    st.markdown('<div class="side-h">Document library</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload financial reports", type=["pdf"], accept_multiple_files=True,
                                label_visibility="collapsed")
    if st.button("Index documents", icon=":material/upload_file:", disabled=not uploaded, type="primary",
                 width="stretch"):
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in uploaded:
            dest = settings.upload_dir / Path(f.name).name
            dest.write_bytes(f.getbuffer())
            paths.append(dest)
        bar = st.progress(0.0, text="Extracting text...")

        def on_progress(file_name: str, done: int, total: int, page: int) -> None:
            bar.progress(done / total, text=f"Reading images in {file_name}: page {page} ({done}/{total})")

        with st.spinner("Parsing, reading images, chunking and embedding..."):
            result = pipeline.ingest(paths, progress=on_progress)
        bar.empty()
        if result["added"]:
            st.toast(f"Indexed {len(result['added'])} file(s) · {result['new_chunks']} chunks · "
                     f"text read from images on {result['image_pages']} page(s)", icon=":material/check_circle:")
        if result["skipped"]:
            st.toast("Already indexed: " + ", ".join(result["skipped"]), icon=":material/info:")
        if result["no_text"]:
            st.warning("No extractable text (scanned PDF?): " + ", ".join(result["no_text"]))
        st.rerun()

    if sources:
        for name, count in sources.items():
            with st.container(border=True):
                col1, col2 = st.columns([5, 1], vertical_alignment="center")
                col1.markdown(f'<div class="docname">{_safe(name)}</div>'
                              f'<div class="docmeta">{pages_per_source.get(name, 0)} pages · {count} chunks'
                              + (f' · {image_pages_per_source[name]} read from images'
                                 if image_pages_per_source.get(name) else '') + '</div>',
                              unsafe_allow_html=True)
                if col2.button("", icon=":material/close:", key=f"rm_{name}", help=f"Remove {name} from the index"):
                    pipeline.remove_source(name)
                    st.rerun()
    else:
        st.caption("No documents yet. Upload a PDF above, or run `python scripts/make_sample_report.py` "
                   "then `python scripts/ingest.py data/sample`.")

    st.divider()
    st.markdown('<div class="side-h">Retrieval</div>', unsafe_allow_html=True)
    mode = st.radio("Retrieval mode", list(MODE_LABELS), format_func=MODE_LABELS.get,
                    captions=MODE_CAPTIONS, label_visibility="collapsed")
    top_k = st.slider("Passages sent to the LLM", 2, 10, settings.top_k)
    show_details = st.toggle("Show evidence panel", value=True)

    st.divider()
    col_a, col_b = st.columns(2)
    if col_a.button("Clear", icon=":material/delete_sweep:", width="stretch", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    col_b.download_button("Export", icon=":material/download:", data=transcript_markdown(st.session_state.messages),
                          file_name="findoc_chat.md", mime="text/markdown", width="stretch",
                          disabled=not st.session_state.messages)

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="masthead"><div class="kicker">Annual reports · 10-Ks · Earnings releases</div>'
    '<h1>Financial Document Intelligence</h1>'
    '<p>Ask questions about your financial reports. Every answer is grounded in the documents and cites '
    'the exact page it came from.</p>'
    '<div class="stack"><b>Hybrid BM25 + FAISS</b> · Reciprocal Rank Fusion · Gemini · '
    'Page-level citations</div></div>',
    unsafe_allow_html=True,
)
ticker([
    ("Documents", len(sources)),
    ("Pages indexed", sum(pages_per_source.values())),
    ("Chunks", len(pipeline.chunks)),
    ("Questions asked", sum(1 for m in st.session_state.messages if m["role"] == "user")),
])

# ---------------------------------------------------------------- chat
if not st.session_state.messages:
    st.markdown('<div class="welcome"><div class="kicker">Start here</div><h3>What would you like to know?</h3>'
                '<p>Pick an example or type your own question below.</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if cols[i % 2].button(suggestion, key=f"sugg_{i}", width="stretch", disabled=not sources):
            st.session_state.pending = suggestion
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else BOT_AVATAR):
        if msg["role"] == "assistant":
            render_response(msg["response"], msg["mode"], show_details)
        else:
            st.markdown(_safe(msg["content"]), unsafe_allow_html=True)

typed = st.chat_input("Ask about revenue, margins, cash flow, risks, guidance...", disabled=not sources)
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(_safe(question), unsafe_allow_html=True)
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        try:
            with st.spinner("Searching documents and composing a grounded answer..."):
                response = pipeline.ask(question, top_k=top_k, mode=mode)
        except Exception as exc:  # surface API/config errors in the UI instead of a stack trace
            st.session_state.messages.pop()
            st.error(f"Something went wrong: {exc}", icon=":material/error:")
            st.stop()
    st.session_state.messages.append({"role": "assistant", "response": response, "mode": mode})
    st.rerun()  # re-render through the history loop so the stats and export button update
