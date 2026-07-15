"""Build the serving index from the embeddings produced on Kaggle.

Usage:
    python src/build_index.py            # data/embeddings.npy -> data/index.faiss (HNSW)
    python src/build_index.py --kind flat
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search_index import SearchIndex  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=os.path.join(DATA, "embeddings.npy"))
    ap.add_argument("--output", default=os.path.join(DATA, "index.faiss"))
    ap.add_argument("--kind", default="hnsw", choices=["flat", "hnsw", "ivfpq"])
    args = ap.parse_args()

    emb = np.load(args.embeddings).astype(np.float32)
    print(f"{emb.shape[0]:,} vectors, dim {emb.shape[1]}")

    t0 = time.perf_counter()
    index = SearchIndex.build(emb, args.kind)
    index.save(args.output)
    print(f"Built {args.kind} index in {time.perf_counter() - t0:.1f}s -> {args.output} "
          f"({os.path.getsize(args.output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
