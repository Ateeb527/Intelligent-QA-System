import re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

def build_bm25_index(chunks):
    return BM25Okapi([tokenize(c["text"]) for c in chunks])

def keyword_search(query, rag_data, top_k=10):
    scores = rag_data["bm25_index"].get_scores(tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:min(top_k, len(scores))]
    results = []
    for idx in ranked:
        item = dict(rag_data["chunks"][idx])
        item["bm25_score"] = float(scores[idx])
        results.append(item)
    return results
