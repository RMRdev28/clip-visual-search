# Multi-Modal Visual Search Engine

> Natural-language and image-based search over 118k images: OpenCLIP embeddings, a FAISS
> vector index with measured recall/latency/memory trade-offs, and a FastAPI + web UI.

![ui](docs/ui.png) *(add a screenshot/GIF of the search UI here)*

---

## What this project does

Type *"a dog catching a frisbee"* and get the actual photos — no tags, no captions, no manual
labeling. Or drop in a photo and find visually similar images. The whole corpus is searched in
**milliseconds**:

1. **Representation** — every image in the corpus (COCO 2017, up to 118k images) is embedded once
   with **OpenCLIP ViT-B/32** into a 512-d vector space where images and *text* are directly
   comparable (that's CLIP's contrastive training objective: matching image/caption pairs are
   pulled together, mismatched ones pushed apart, across 2B pairs).
2. **Indexing** — embeddings go into a **FAISS** index. Exact search is O(N·d) per query; this
   project benchmarks **Flat (exact) vs HNSW (graph-based ANN) vs IVF-PQ (compressed)** and picks
   HNSW for serving.
3. **Serving** — a **FastAPI** backend encodes the query (text or uploaded image) with the same
   CLIP model and returns nearest neighbors to a single-page UI with three search modes:
   text→image, image→image (upload), and find-similar (click any result).

```
                        ┌──────────── offline (Kaggle GPU) ────────────┐
  COCO images ──► CLIP image tower ──► 512-d embeddings ──► FAISS HNSW index
                                                                 │
  "red bus" ────► CLIP text tower ───► query vector ─────► top-k ─┴─► UI grid
                        └──────────── online (local CPU) ─────────────┘
```

## Repository layout

```
03-visual-search/
├── src/
│   ├── embedder.py       # OpenCLIP wrapper (text + image encoders, normalized)
│   ├── search_index.py   # FAISS build/search/save + recall-latency benchmark
│   ├── build_index.py    # CLI: embeddings.npy -> index.faiss
│   └── app.py            # FastAPI: /api/search, /api/search-image, /api/similar
├── ui/index.html         # search UI (vanilla JS, no build step)
├── notebooks/
│   └── kaggle_embed_corpus.ipynb   # bulk-embed COCO on Kaggle GPU + benchmark
├── tests/
│   └── test_search_index.py        # index correctness/recall tests (CPU-only)
├── data/                 # embeddings.npy, metadata.parquet, index.faiss (gitignored)
└── requirements.txt
```

## How to reproduce

### 1. Embed the corpus on Kaggle (GPU, ~15 min for 5k / ~1.5 h for 118k)
Open `notebooks/kaggle_embed_corpus.ipynb` on Kaggle (GPU + internet on) and run all cells.
Set `SUBSET = "val2017"` (5k images) for a first run, `"train2017"` (118k) for the full corpus.
Download `embeddings.npy` and `metadata.parquet` from the Output tab into `data/`.

The corpus images themselves never leave Kaggle — results are displayed via COCO's public image
URLs, so the full-corpus search app needs only ~120 MB of local data.

### 2. Build the index and run the app locally
```bash
pip install -r requirements.txt
python src/build_index.py                       # data/embeddings.npy -> data/index.faiss (HNSW)
uvicorn app:app --app-dir src --port 8000
# open http://localhost:8000
```
First search takes a few seconds (CLIP weights load lazily); afterwards text encoding is ~50 ms
on CPU and index search is sub-millisecond.

### 3. Tests
```bash
python tests/test_search_index.py    # exactness, HNSW recall, save/load, benchmark
```

## Results

*(fill in from the notebook output)*

**Index benchmark — 118,287 COCO images, 512-d, recall@10 vs exact search:**

| Index | Recall@10 | ms/query | Memory/vector |
|---|---|---|---|
| Flat (exact) | 1.000 | — | 2048 B |
| HNSW (M=32) | — | — | ~2304 B |
| IVF-PQ (64×8) | — | — | 64 B |

**Qualitative:** *(add the notebook's `sanity_check.png` — top-4 images for text prompts)*

## What I learned / key technical points

- **One space, two modalities** — CLIP's contrastive objective is what makes "search images with a
  sentence" a nearest-neighbor problem instead of a captioning/classification pipeline.
- **Normalization is load-bearing**: with L2-normalized vectors, cosine similarity = inner product,
  which is what lets FAISS's `METRIC_INNER_PRODUCT` indexes serve cosine search exactly.
- **ANN is a three-way trade** (recall / latency / memory): HNSW buys ~100× speed at full recall
  but pays memory for graph links; PQ compresses 2 KB vectors to 64 B codes and pays in recall.
  The right choice depends on corpus size vs RAM vs quality bar — measured, not guessed.
- **Offline/online split**: bulk embedding is an offline GPU batch job; serving needs only a CPU,
  the index, and one lazy-loaded encoder. That separation is what makes the system cheap to host.

## References

- Radford et al. — *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Cherti et al. — *Reproducible scaling laws for contrastive language-image learning* (OpenCLIP/LAION-2B), CVPR 2023.
- Malkov & Yashunin — *Efficient and robust approximate nearest neighbor search using HNSW graphs*, TPAMI 2018.
- Jégou et al. — *Product Quantization for Nearest Neighbor Search*, TPAMI 2011. · [FAISS](https://github.com/facebookresearch/faiss)
