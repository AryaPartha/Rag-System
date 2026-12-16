"""
Run the golden-dataset evaluation and print a report.

    python -m evaluation.run_eval                       # chunk size from settings
    python -m evaluation.run_eval --chunk-sizes 300,500,800
    python -m evaluation.run_eval --embedder hash       # offline stand-in (sandboxes)

Writes evaluation/report.json (all runs) and prints a markdown table.
"""

import argparse
import json
import tempfile
from pathlib import Path

from evaluation import harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-sizes", default="", help="comma-separated, e.g. 300,500,800")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--embedder", choices=["real", "hash"], default="real")
    ap.add_argument("--report", default=str(harness.HERE / "report.json"))
    args = ap.parse_args()

    sizes = [int(s) for s in args.chunk_sizes.split(",") if s.strip()] or [None]
    runs = []
    for size in sizes:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            n_chunks = harness.build_index(Path(d), chunk_size=size, embedder=args.embedder)
            summary = harness.evaluate_all(top_k=args.top_k)
        summary.update({"chunk_size": size or "default", "total_chunks": n_chunks, "embedder": args.embedder})
        runs.append(summary)

    Path(args.report).write_text(json.dumps(runs, indent=2), encoding="utf-8")

    print("| chunk size | chunks | source hit rate | chunk hit rate | MRR |")
    print("|---|---|---|---|---|")
    for r in runs:
        print(f"| {r['chunk_size']} | {r['total_chunks']} | {r['source_hit_rate']:.0%} | {r['chunk_hit_rate']:.0%} | {r['mrr']} |")
    failing = [x for r in runs for x in r["results"] if not x["chunk_hit"]]
    if failing:
        print("\nCases that missed in the last run:")
        for x in runs[-1]["results"]:
            if not x["chunk_hit"]:
                print(f"- {x['id']}: expected {x['expected_source']}, got {x['retrieved_sources']}")


if __name__ == "__main__":
    main()
