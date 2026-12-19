from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(".")
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_store"


def load_help_center() -> list[dict]:
    path = DATA_DIR / "help_center.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("docs", "documents", "articles", "items"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
    docs: list[dict] = []
    for i, item in enumerate(raw):
        doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{i}")
        title = str(item.get("title") or "").strip()
        body = str(item.get("text") or item.get("content") or item.get("body") or "").strip()
        text = f"{title} {body}".strip() if title else body
        docs.append(
            {
                "doc_id": doc_id,
                "text": text,
                "indexed": f"{doc_id}: {text}",
            }
        )
    return docs


def embed_unit_vectors(texts: list[str], dim: int = 128) -> np.ndarray:
    """Deterministic unit-norm embeddings for cosine similarity indexing."""
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+", max_features=dim)
    mat = vec.fit_transform(texts).toarray().astype(np.float32)
    if mat.shape[1] < dim:
        pad = np.zeros((mat.shape[0], dim - mat.shape[1]), dtype=np.float32)
        mat = np.hstack([mat, pad])
    mat = normalize(mat, norm="l2", axis=1)

    assert mat.shape[1] == dim, f"Expected dim {dim}, got {mat.shape[1]}"
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), "Embeddings are not unit length!"
    return mat


def main() -> None:
    docs = load_help_center()
    if not docs:
        raise ValueError("help_center.json has no documents to index.")

    texts_alone = [d["text"] for d in docs]
    indexed_strings = [d["indexed"] for d in docs]

    max_text_len = max(len(t) for t in texts_alone)
    max_indexed_len = max(len(s) for s in indexed_strings)

    embeddings = embed_unit_vectors(indexed_strings, dim=128)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    collection_count = len(docs)
    backend = "local_cosine_fallback"
    sample_filter_id = docs[0]["doc_id"]

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_or_create_collection(
            name="help_center_cosine",
            metadata={"hnsw:space": "cosine"},
        )

        existing = collection.get()
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])

        collection.add(
            ids=[d["doc_id"] for d in docs],
            documents=indexed_strings,
            embeddings=embeddings.tolist(),
            metadatas=[{"doc_id": d["doc_id"], "source": "help_center.json"} for d in docs],
        )

        collection_count = collection.count()
        filtered = collection.query(
            query_embeddings=[embeddings[0].tolist()],
            n_results=1,
            where={"doc_id": docs[0]["doc_id"]},
        )
        if filtered and filtered.get("ids") and filtered["ids"][0]:
            sample_filter_id = filtered["ids"][0][0]
        backend = "chromadb_cosine"
    except Exception as exc:
        np.save(CHROMA_DIR / "embeddings.npy", embeddings)
        (CHROMA_DIR / "docs.json").write_text(
            json.dumps(docs, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        backend = f"local_cosine_fallback ({type(exc).__name__})"

    meta = {
        "backend": backend,
        "collection_name": "help_center_cosine",
        "space": "cosine",
        "format": "<doc_id>: <text>",
        "dim": int(embeddings.shape[1]),
        "collection_count": int(collection_count),
        "max_text_len": int(max_text_len),
        "max_indexed_len": int(max_indexed_len),
        "metadata_filter_sample_id": sample_filter_id,
    }
    (CHROMA_DIR / "index_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== Part D Index Built ===")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
