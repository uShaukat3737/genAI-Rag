"""Compute precision@k for a JSON evaluation set.

Expected format: [{"question": "...", "relevant_pages": [{"source": "file.pdf", "page": 2}]}]
"""

import json
from pathlib import Path

from app import retrieve


def precision_at_k(path: Path, k: int = 4) -> float:
    cases = json.loads(path.read_text(encoding="utf-8"))
    scores = []
    for case in cases:
        relevant = {(x["source"], x["page"]) for x in case["relevant_pages"]}
        retrieved = retrieve(case["question"], k=k)
        hits = sum((c["metadata"]["source"], c["metadata"]["page"]) in relevant for c in retrieved)
        scores.append(hits / k)
    return sum(scores) / len(scores) if scores else 0.0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation_file", type=Path)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()
    print(f"precision@{args.k} = {precision_at_k(args.evaluation_file, args.k):.3f}")

