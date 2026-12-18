from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model = None

def get_reranker():
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model

def rerank(query, candidates, keep=5):
    if not candidates:
        return []
    scores = get_reranker().predict([(query, x["text"]) for x in candidates])
    results = []
    for item, score in zip(candidates, scores):
        copied = dict(item)
        copied["reranker_score"] = float(score)
        results.append(copied)
    return sorted(results, key=lambda x: x["reranker_score"], reverse=True)[:keep]
