from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank

# Teaching example only. Replace these IDs with manually labelled chunk IDs
# from your own documents and retrieval results.
retrieved_chunk_ids = [12, 4, 9, 2, 7]
relevant_chunk_ids = {4, 7, 15}

print("Precision@5:", precision_at_k(retrieved_chunk_ids, relevant_chunk_ids, 5))
print("Recall@5:", recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, 5))
print("Reciprocal Rank:", reciprocal_rank(retrieved_chunk_ids, relevant_chunk_ids))
