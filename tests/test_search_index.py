"""Tests for the FAISS index wrapper — runs on CPU with random vectors,
no CLIP model or corpus needed.

Run:  python tests/test_search_index.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from search_index import SearchIndex, benchmark  # noqa: E402

rng = np.random.default_rng(0)


def make_corpus(n=2000, d=64):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_flat_is_exact():
    x = make_corpus()
    index = SearchIndex.build(x, "flat")
    q = x[123] + rng.normal(0, 0.01, x.shape[1]).astype(np.float32)
    scores, ids = index.search(q, k=1)
    truth = int(np.argmax(x @ (q / np.linalg.norm(q))))
    assert ids[0][0] == truth == 123, f"flat search missed exact NN: {ids[0][0]} vs {truth}"
    print("PASS: flat index returns the exact nearest neighbor")


def test_hnsw_high_recall():
    x = make_corpus()
    flat = SearchIndex.build(x, "flat")
    hnsw = SearchIndex.build(x, "hnsw")
    qs = x[rng.choice(len(x), 100, replace=False)] + rng.normal(0, 0.01, (100, x.shape[1])).astype(np.float32)
    _, truth = flat.search(qs, 10)
    _, approx = hnsw.search(qs, 10)
    recall = np.mean([len(set(approx[i]) & set(truth[i])) / 10 for i in range(len(qs))])
    assert recall >= 0.9, f"HNSW recall@10 too low: {recall:.3f}"
    print(f"PASS: HNSW recall@10 = {recall:.3f}")


def test_save_load_roundtrip():
    x = make_corpus(500)
    index = SearchIndex.build(x, "hnsw")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "test.faiss")
        index.save(path)
        loaded = SearchIndex.load(path)
        assert len(loaded) == 500
        s1, i1 = index.search(x[7], 5)
        s2, i2 = loaded.search(x[7], 5)
        assert (i1 == i2).all() and np.allclose(s1, s2)
    print("PASS: save/load roundtrip preserves results")


def test_benchmark_runs():
    rows = benchmark(make_corpus(1500), n_queries=50, k=10)
    assert {r["index"] for r in rows} == {"flat", "hnsw", "ivfpq"}
    flat_row = next(r for r in rows if r["index"] == "flat")
    assert flat_row["recall@10"] == 1.0, "flat must have perfect recall by definition"
    print("PASS: benchmark produces all three index types; flat recall = 1.0")
    for r in rows:
        print("      ", r)


if __name__ == "__main__":
    test_flat_is_exact()
    test_hnsw_high_recall()
    test_save_load_roundtrip()
    test_benchmark_runs()
    print("\nAll tests passed.")
