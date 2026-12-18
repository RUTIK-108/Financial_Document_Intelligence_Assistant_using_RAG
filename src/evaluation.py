"""Stage 6 - Evaluation of retrieval quality and answer faithfulness.

Retrieval metrics (no LLM needed, compares bm25 / dense / hybrid):
    Hit@k     share of questions where at least one relevant page is in the top k
    Recall@k  share of all relevant pages that appear in the top k
    MRR       mean of 1 / rank of the first relevant result (rewards ranking it first)

Generation metrics (uses Gemini, and Gemini again as a judge):
    Faithfulness       share of the answer's claims that the retrieved context supports
    Answer accuracy    expected key figures appear in the answer
    Citation coverage  share of factual sentences that carry a [n] citation
    Invalid citations  citations pointing at passages that do not exist
    Abstention         unanswerable questions correctly declined / answerable ones wrongly declined
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

from src.generator import build_context

FAITHFULNESS_SYSTEM = """You are a strict fact-checking judge for a retrieval-augmented system.
Break the ANSWER into atomic factual claims (one number or fact each). For every claim, decide whether
it is fully supported by the CONTEXT alone. Paraphrases count as supported; anything that needs outside
knowledge, a different number, or a different period is NOT supported. Ignore citation markers like [1].
Return JSON only: {"claims": [{"claim": "<text>", "supported": true|false}]}
If the answer only says the information is unavailable, return {"claims": []}."""


def load_eval_set(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalise(text: str) -> str:
    return re.sub(r"[\s,$]", "", text.lower())


# ------------------------------------------------------------------ retrieval
def _relevant_keys(item: dict) -> set[tuple[str, int]]:
    return {(r["source"], int(r["page"])) for r in item.get("relevant", [])}


def evaluate_retrieval(pipeline, items: list[dict], k: int = 5,
                       modes: tuple[str, ...] = ("bm25", "dense", "hybrid")) -> dict[str, dict]:
    labelled = [it for it in items if it.get("relevant")]
    report: dict[str, dict] = {}
    for mode in modes:
        hits, recalls, rrs = [], [], []
        for item in labelled:
            relevant = _relevant_keys(item)
            results = pipeline.retrieve(item["question"], top_k=k, mode=mode)
            keys = [(c.source, c.page) for c in results]
            first = next((i for i, key in enumerate(keys, start=1) if key in relevant), None)
            hits.append(1.0 if first else 0.0)
            rrs.append(1.0 / first if first else 0.0)
            recalls.append(len(relevant & set(keys)) / len(relevant))
        report[mode] = {
            f"hit@{k}": mean(hits) if hits else 0.0,
            f"recall@{k}": mean(recalls) if recalls else 0.0,
            "mrr": mean(rrs) if rrs else 0.0,
            "n": len(labelled),
        }
    return report


# ------------------------------------------------------------------ generation
def judge_faithfulness(generator, answer: str, chunks) -> dict:
    prompt = f"CONTEXT:\n{build_context(chunks)}\n\nANSWER:\n{answer}"
    raw = generator.complete(prompt, system=FAITHFULNESS_SYSTEM, temperature=0.0, json_mode=True)
    try:
        claims = json.loads(raw).get("claims", [])
    except (json.JSONDecodeError, AttributeError):
        return {"score": None, "claims": [], "error": raw[:200]}
    if not claims:
        return {"score": None, "claims": []}
    supported = sum(1 for c in claims if c.get("supported") is True)
    return {"score": supported / len(claims), "claims": claims}


def evaluate_generation(pipeline, items: list[dict], k: int = 5, mode: str = "hybrid") -> dict:
    details = []
    for item in items:
        resp = pipeline.ask(item["question"], top_k=k, mode=mode)
        answerable = item.get("answerable", True)
        row = {
            "question": item["question"],
            "answerable": answerable,
            "answer": resp.answer,
            "abstained": resp.abstained,
            "citation_coverage": resp.citation_coverage,
            "invalid_citations": len(resp.invalid_citations),
            "latency_s": round(resp.latency_s, 2),
        }
        expected = item.get("answer_contains", [])
        if answerable and expected:
            answer_norm = _normalise(resp.answer)
            row["accuracy"] = mean(1.0 if _normalise(e) in answer_norm else 0.0 for e in expected)
        if not resp.abstained and resp.retrieved:
            judged = judge_faithfulness(pipeline.generator, resp.answer, resp.retrieved)
            row["faithfulness"] = judged["score"]
            row["unsupported_claims"] = [c["claim"] for c in judged["claims"] if not c.get("supported")]
        details.append(row)

    def avg(key, rows):
        values = [r[key] for r in rows if r.get(key) is not None]
        return round(mean(values), 3) if values else None

    answerable_rows = [r for r in details if r["answerable"]]
    unanswerable_rows = [r for r in details if not r["answerable"]]
    summary = {
        "faithfulness": avg("faithfulness", details),
        "answer_accuracy": avg("accuracy", answerable_rows),
        "citation_coverage": avg("citation_coverage", answerable_rows),
        "invalid_citation_total": sum(r["invalid_citations"] for r in details),
        "correct_abstention_rate": (
            round(mean(1.0 if r["abstained"] else 0.0 for r in unanswerable_rows), 3) if unanswerable_rows else None
        ),
        "false_abstention_rate": (
            round(mean(1.0 if r["abstained"] else 0.0 for r in answerable_rows), 3) if answerable_rows else None
        ),
        "avg_latency_s": avg("latency_s", details),
        "n": len(details),
    }
    return {"summary": summary, "details": details}
