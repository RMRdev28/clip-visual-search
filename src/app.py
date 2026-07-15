"""Visual search API + UI server.

    uvicorn app:app --app-dir src --port 8000
    # open http://localhost:8000

Endpoints:
    GET  /api/search?q=<text>&k=24     text -> image search
    POST /api/search-image  (file)     image -> image search
    GET  /api/similar?id=<row>&k=24    find-similar on a corpus image
    GET  /api/stats                    corpus/index info

Needs data/embeddings.npy + data/metadata.parquet (from the Kaggle notebook)
and data/index.faiss (from build_index.py). The CLIP model loads lazily on
the first query — startup is instant, first search takes a few seconds.
"""

import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search_index import SearchIndex  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

app = FastAPI(title="CLIP Visual Search")

state = {"embedder": None}


@app.on_event("startup")
def load_assets():
    for f in ("metadata.parquet", "embeddings.npy", "index.faiss"):
        if not (DATA / f).exists():
            raise RuntimeError(
                f"Missing data/{f}. Run the Kaggle notebook to produce embeddings/metadata, "
                "put them in data/, then run: python src/build_index.py"
            )
    state["meta"] = pd.read_parquet(DATA / "metadata.parquet")
    state["emb"] = np.load(DATA / "embeddings.npy").astype(np.float32)
    state["index"] = SearchIndex.load(DATA / "index.faiss")
    print(f"Loaded {len(state['index']):,} vectors")


def embedder():
    if state["embedder"] is None:
        from embedder import ClipEmbedder
        print("Loading CLIP model (first query only)...")
        state["embedder"] = ClipEmbedder()
    return state["embedder"]


def format_results(scores, ids):
    meta = state["meta"]
    out = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        row = meta.iloc[int(i)]
        out.append({
            "id": int(i),
            "url": row["url"],
            "file_name": row["file_name"],
            "score": round(float(score), 4),
        })
    return out


@app.get("/api/search")
def search_text(q: str, k: int = 24):
    t0 = time.perf_counter()
    vec = embedder().encode_text(q)
    t_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores, ids = state["index"].search(vec, k)
    t_search = time.perf_counter() - t0

    return {
        "results": format_results(scores, ids),
        "timing_ms": {"embed": round(t_embed * 1e3, 1), "search": round(t_search * 1e3, 2)},
    }


@app.post("/api/search-image")
async def search_image(file: UploadFile = File(...), k: int = 24):
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "not a readable image")

    t0 = time.perf_counter()
    vec = embedder().encode_image(img)
    t_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores, ids = state["index"].search(vec, k)
    t_search = time.perf_counter() - t0

    return {
        "results": format_results(scores, ids),
        "timing_ms": {"embed": round(t_embed * 1e3, 1), "search": round(t_search * 1e3, 2)},
    }


@app.get("/api/similar")
def similar(id: int, k: int = 24):
    if not 0 <= id < len(state["emb"]):
        raise HTTPException(404, "unknown image id")
    t0 = time.perf_counter()
    scores, ids = state["index"].search(state["emb"][id], k + 1)
    t_search = time.perf_counter() - t0
    results = [r for r in format_results(scores, ids) if r["id"] != id][:k]
    return {"results": results, "timing_ms": {"embed": 0.0, "search": round(t_search * 1e3, 2)}}


@app.get("/api/stats")
def stats():
    return {
        "corpus_size": len(state["index"]),
        "dim": int(state["emb"].shape[1]),
        "index_type": type(state["index"].index).__name__,
        "model": "OpenCLIP ViT-B/32 (laion2b)",
    }


# serve the UI last so /api/* wins routing
app.mount("/", StaticFiles(directory=ROOT / "ui", html=True), name="ui")
