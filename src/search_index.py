"""FAISS index wrapper + ANN benchmark.

Embeddings are L2-normalized, so maximum inner product == cosine similarity.

Index types:
  flat   - exact brute-force search. Ground truth; O(N) per query.
  hnsw   - Hierarchical Navigable Small World graph. ~10-100x faster,
           near-perfect recall, but ~2x memory (graph links).
  ivfpq  - inverted lists + product quantization. Compresses 512-d float32
           (2 KB/vector) to 64 bytes/vector: 32x less memory, some recall loss.
"""

import time

import faiss
import numpy as np


class SearchIndex:
    def __init__(self, index):
        self.index = index

    @classmethod
    def build(cls, embeddings: np.ndarray, kind: str = "hnsw"):
        x = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(x)
        d = x.shape[1]

        if kind == "flat":
            index = faiss.IndexFlatIP(d)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64
        elif kind == "ivfpq":
            nlist = max(16, int(np.sqrt(len(x))))  # number of Voronoi cells
            quantizer = faiss.IndexFlatIP(d)
            # 64 subquantizers x 8 bits -> 64 bytes per vector
            index = faiss.IndexIVFPQ(quantizer, d, nlist, 64, 8, faiss.METRIC_INNER_PRODUCT)
            index.train(x)
            index.nprobe = max(1, nlist // 8)
        else:
            raise ValueError(f"unknown index kind: {kind}")

        index.add(x)
        return cls(index)

    def search(self, query: np.ndarray, k: int = 24):
        """query: (d,) or (n,d) normalized vectors -> (scores, ids) arrays."""
        q = np.ascontiguousarray(query, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, k)
        return scores, ids

    def save(self, path: str):
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: str):
        return cls(faiss.read_index(str(path)))

    def __len__(self):
        return self.index.ntotal


def benchmark(embeddings: np.ndarray, n_queries: int = 200, k: int = 10, seed: int = 0):
    """Compare index types on recall@k (vs exact search) and query latency.

    Queries are corpus vectors + small noise, mimicking near-duplicate lookups.
    Returns a list of dict rows ready for a DataFrame/README table.
    """
    rng = np.random.default_rng(seed)
    qi = rng.choice(len(embeddings), size=min(n_queries, len(embeddings)), replace=False)
    queries = embeddings[qi] + rng.normal(0, 0.01, embeddings[qi].shape).astype(np.float32)

    flat = SearchIndex.build(embeddings, "flat")
    _, truth = flat.search(queries, k)

    rows = []
    for kind in ("flat", "hnsw", "ivfpq"):
        index = flat if kind == "flat" else SearchIndex.build(embeddings, kind)

        t0 = time.perf_counter()
        _, ids = index.search(queries, k)
        latency_ms = (time.perf_counter() - t0) / len(queries) * 1000

        recall = np.mean([
            len(set(ids[i]) & set(truth[i])) / k for i in range(len(queries))
        ])
        rows.append({
            "index": kind,
            f"recall@{k}": round(float(recall), 4),
            "ms/query": round(latency_ms, 3),
            "bytes/vector": _bytes_per_vector(index.index, len(embeddings)),
        })
    return rows


def _bytes_per_vector(index, n):
    d = index.d
    if isinstance(index, faiss.IndexFlatIP):
        return 4 * d
    if isinstance(index, faiss.IndexHNSWFlat):
        return 4 * d + 4 * 2 * 32  # vectors + approx graph links (2*M per node)
    if isinstance(index, faiss.IndexIVFPQ):
        return index.pq.code_size
    return None
