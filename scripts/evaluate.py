"""Evaluate retrieval (BM25 vs FAISS vs Hybrid) and answer faithfulness.

Usage:
    python scripts/evaluate.py                      # retrieval + generation
    python scripts/evaluate.py --retrieval-only     # no Gemini calls
    python scripts/evaluate.py --eval-set my_set.json --k 5
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT_DIR, settings  # noqa: E402
from src.evaluation import evaluate_generation, evaluate_retrieval, load_eval_set  # noqa: E402
from src.pipeline import RAGPipeline  # noqa: E402


def print_table(title: str, rows: dict[str, dict]) -> None:
    print(f"\n{title}")
    metrics = [m for m in next(iter(rows.values())) if m != "n"]
    print(f"{'mode':<10}" + "".join(f"{m:>12}" for m in metrics))
    for mode, values in rows.items():
        print(f"{mode:<10}" + "".join(f"{values[m]:>12.3f}" for m in metrics))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", default=str(ROOT_DIR / "data" / "eval" / "eval_set.json"))
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--mode", default="hybrid", help="retrieval mode used for generation eval")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    items = load_eval_set(args.eval_set)
    pipeline = RAGPipeline()
    if not pipeline.chunks:
        sys.exit("Index is empty. Run scripts/ingest.py first.")

    report = {"k": args.k, "eval_set": args.eval_set}
    report["retrieval"] = evaluate_retrieval(pipeline, items, k=args.k)
    print_table(f"RETRIEVAL (k={args.k}, n={report['retrieval']['hybrid']['n']})", report["retrieval"])

    if not args.retrieval_only:
        print(f"\nRunning generation eval on {len(items)} questions (mode={args.mode})...")
        gen = evaluate_generation(pipeline, items, k=args.k, mode=args.mode)
        report["generation"] = gen
        print("\nGENERATION")
        for key, value in gen["summary"].items():
            print(f"  {key:<26} {value}")
        flagged = [d for d in gen["details"] if d.get("unsupported_claims")]
        for d in flagged:
            print(f"\n  ! Unsupported claims for: {d['question']}")
            for claim in d["unsupported_claims"]:
                print(f"      - {claim}")

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out = settings.reports_dir / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull report: {out}")


if __name__ == "__main__":
    main()
