def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    relevant = set(relevant_ids)
    return sum(x in relevant for x in top) / len(top)

def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return sum(x in relevant for x in retrieved_ids[:k]) / len(relevant)

def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, 1):
        if item in relevant:
            return 1.0 / rank
    return 0.0

def mean_reciprocal_rank(all_retrieved, all_relevant):
    if not all_retrieved:
        return 0.0
    return sum(reciprocal_rank(r, rel) for r, rel in zip(all_retrieved, all_relevant)) / len(all_retrieved)
