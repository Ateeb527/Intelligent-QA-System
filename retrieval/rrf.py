def reciprocal_rank_fusion(result_lists, k=60):
    fused_scores, lookup = {}, {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank)
            lookup[cid] = item
    fused = []
    for cid, score in fused_scores.items():
        item = dict(lookup[cid])
        item["rrf_score"] = score
        fused.append(item)
    return sorted(fused, key=lambda x: x["rrf_score"], reverse=True)
