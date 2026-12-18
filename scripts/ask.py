"""Ask one question from the command line.

Usage:
    python scripts/ask.py "What was free cash flow in fiscal 2024?"
    python scripts/ask.py "What is the revenue guidance?" --mode bm25 --k 3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline  # noqa: E402
from src.retriever import MODES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--k", type=int, default=None, help="passages sent to the LLM")
    args = parser.parse_args()

    resp = RAGPipeline().ask(args.question, top_k=args.k, mode=args.mode)

    print("\nANSWER\n" + "-" * 60)
    print(resp.answer)
    print("\nCITATIONS")
    for c in resp.citations:
        print(f"  [{c.number}] {c.source}, page {c.page}")
    print("\nRETRIEVED (rrf score | bm25 rank | faiss rank)")
    for i, c in enumerate(resp.retrieved, start=1):
        print(f"  [{i}] {c.source} p.{c.page}  {c.score:.4f} | {c.ranks.get('bm25', '-')} | "
              f"{c.ranks.get('dense', '-')}")
    print(f"\n{resp.latency_s:.2f}s")


if __name__ == "__main__":
    main()
