"""Index PDFs from the command line.

Usage:
    python scripts/ingest.py data/sample              # every PDF in a folder
    python scripts/ingest.py report1.pdf report2.pdf  # specific files
    python scripts/ingest.py data/sample --reset      # rebuild from scratch
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline  # noqa: E402


def collect_pdfs(paths: list[str]) -> list[Path]:
    pdfs: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            pdfs.extend(sorted(p.glob("**/*.pdf")))
        elif p.suffix.lower() == ".pdf" and p.exists():
            pdfs.append(p)
        else:
            print(f"Skipping {p}: not a PDF or folder")
    return pdfs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="PDF files or folders")
    parser.add_argument("--reset", action="store_true", help="delete the existing index first")
    args = parser.parse_args()

    pdfs = collect_pdfs(args.paths)
    if not pdfs:
        sys.exit("No PDFs found.")

    pipeline = RAGPipeline()
    if args.reset:
        pipeline.reset()
    result = pipeline.ingest(pdfs)

    print(f"Added:   {result['added'] or '-'}")
    print(f"Skipped (already indexed): {result['skipped'] or '-'}")
    if result["no_text"]:
        print(f"No text layer (scanned?): {result['no_text']}")
    print(f"New chunks: {result['new_chunks']}  |  total chunks: {len(pipeline.chunks)}")


if __name__ == "__main__":
    main()
