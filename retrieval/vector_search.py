import faiss
import numpy as np

def build_faiss_index(vectors):
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Expected a non-empty 2D embedding matrix.")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors.astype("float32")))
    return index

def vector_search(query, rag_data, top_k=10):
    qv = rag_data["embedding_model"].encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    k = min(top_k, len(rag_data["chunks"]))
    scores, indices = rag_data["faiss_index"].search(qv, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = dict(rag_data["chunks"][int(idx)])
            item["vector_score"] = float(score)
            results.append(item)
    return results
