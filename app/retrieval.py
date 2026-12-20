"""Help-centre retrieval: dense (Chroma, cosine), BM25, hybrid (RRF, k=60), cross-encoder re-rank.

Every retriever works on the indexed strings "<doc_id>: <text>".
"""
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_N = 10
BEST_RETRIEVER = "rerank"     # chosen in scripts/partD_retrieval.py (highest MRR, then Hit@3)

with open("data/help_center.json") as fh:
    DOCS = json.load(fh)
DOC_IDS = [d["doc_id"] for d in DOCS]
INDEXED = [f"{d['doc_id']}: {d['text']}" for d in DOCS]
TEXT_BY_ID = dict(zip(DOC_IDS, INDEXED))

_embedder = None
_cross = None
_collection = None


def tokenize(text):
    """Split on anything that is not a letter or digit: ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


_bm25 = BM25Okapi([tokenize(t) for t in INDEXED])


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed(texts):
    """Unit-length embeddings (same model for documents and queries)."""
    return embedder().encode(list(texts), normalize_embeddings=True)


def category_of(doc_id):
    """ZPOL-RF-01 -> RF (the two letters after ZPOL-)."""
    return doc_id.split("-")[1]


def get_collection():
    """Open the persisted Chroma collection (built by scripts/partD_build_index.py)."""
    global _collection
    if _collection is None:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(COLLECTION)
    return _collection


def dense(question, n=TOP_N, where=None):
    """Return [(doc_id, cosine similarity)] best first. Similarity = 1 - cosine distance."""
    res = get_collection().query(query_embeddings=embed([question]).tolist(), n_results=n, where=where)
    return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def bm25(question, n=TOP_N):
    """Return [(doc_id, BM25 score)] for documents with a positive score, best first."""
    scores = _bm25.get_scores(tokenize(question))
    order = np.argsort(-scores, kind="stable")
    return [(DOC_IDS[i], float(scores[i])) for i in order[:n] if scores[i] > 0]


def hybrid(question, n=TOP_N):
    """Reciprocal rank fusion of the dense and BM25 top 10: sum of 1 / (60 + rank)."""
    fused = {}
    for ranking in (dense(question), bm25(question)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:n]


def rerank(question, n=TOP_N):
    """Re-order the hybrid top 10 with a cross-encoder (query, document) relevance score."""
    global _cross
    if _cross is None:
        from sentence_transformers import CrossEncoder
        _cross = CrossEncoder(CROSS_ENCODER)
    candidates = [doc_id for doc_id, _ in hybrid(question)]
    scores = _cross.predict([(question, TEXT_BY_ID[c]) for c in candidates])
    ordered = sorted(zip(candidates, scores), key=lambda kv: -kv[1])
    return [(c, float(s)) for c, s in ordered[:n]]


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "rerank": rerank}


def retrieve(question, n=3):
    """Top-n doc_ids from the best retriever."""
    return [doc_id for doc_id, _ in RETRIEVERS[BEST_RETRIEVER](question)[:n]]
