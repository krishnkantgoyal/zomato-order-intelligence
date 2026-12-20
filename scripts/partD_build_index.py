"""Part D task 2: build the persisted Chroma collection (cosine) from help_center.json.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
chroma_store/ is in .gitignore, so this script rebuilds it with one command.
"""
import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval import CHROMA_PATH, COLLECTION, DOC_IDS, DOCS, INDEXED, category_of, embed

# Lengths and chunking check
max_text = max(len(d["text"]) for d in DOCS)
max_indexed = max(len(s) for s in INDEXED)
print(f"Documents: {len(DOCS)}")
print(f"Longest policy text: {max_text} characters; longest indexed string '<doc_id>: <text>': {max_indexed}")
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = sum(len(splitter.split_text(d["text"])) for d in DOCS)
chunks_indexed = sum(len(splitter.split_text(s)) for s in INDEXED)
print(f"Chunks with chunk_size=300: text alone {chunks_text}, indexed strings {chunks_indexed} (18 = one per document)")
assert chunks_text == len(DOCS) and chunks_indexed == len(DOCS)

# Embeddings: dimension and unit length
vectors = embed(INDEXED)
print(f"Embedding matrix shape: {vectors.shape}")
assert vectors.shape == (len(DOCS), 384)
norms = np.linalg.norm(vectors, axis=1)
assert np.all(np.abs(norms - 1) < 1e-6)
print(f"All vectors unit length: max |norm - 1| = {np.abs(norms - 1).max():.2e}")

# Persisted Chroma collection with cosine distance and category metadata
client = chromadb.PersistentClient(path=CHROMA_PATH)
if COLLECTION in [c.name for c in client.list_collections()]:
    client.delete_collection(COLLECTION)
collection = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
collection.add(ids=DOC_IDS, documents=INDEXED, embeddings=vectors.tolist(),
               metadatas=[{"category": category_of(i)} for i in DOC_IDS])
print(f"Collection '{COLLECTION}' count: {collection.count()}")

# One query restricted by metadata: refund policies only
question = "How long until my cancelled order's money comes back?"
res = collection.query(query_embeddings=embed([question]).tolist(), n_results=3, where={"category": "RF"})
print(f"\nMetadata-filtered query (category = RF): {question}")
for doc_id, dist in zip(res["ids"][0], res["distances"][0]):
    print(f"  {doc_id}  similarity {1 - dist:.4f}")
