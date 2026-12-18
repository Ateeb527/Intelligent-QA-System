from retrieval.vector_search import vector_search
from retrieval.keyword_search import keyword_search
from retrieval.rrf import reciprocal_rank_fusion

def hybrid_retrieve(query, rag_data, top_k_each=10, rrf_k=60):
    dense = vector_search(query, rag_data, top_k_each)
    sparse = keyword_search(query, rag_data, top_k_each)
    return reciprocal_rank_fusion([dense, sparse], k=rrf_k)
