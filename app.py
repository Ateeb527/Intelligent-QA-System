import os
import streamlit as st
from dotenv import load_dotenv
from ingestion.pdf_loader import load_pdfs
from ingestion.chunking import chunk_pages
from embeddings.embedding_model import create_embeddings
from retrieval.vector_search import build_faiss_index
from retrieval.keyword_search import build_bm25_index
from retrieval.hybrid_search import hybrid_retrieve
from retrieval.reranker import rerank
from generation.answer_generator import generate_answer
from memory.query_rewriter import rewrite_followup
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

load_dotenv()
st.set_page_config(page_title="Intelligent Document Q&A", page_icon="📚", layout="wide")
st.title("Intelligent Document Q&A")
st.caption("Multi-PDF conversational RAG with FAISS, BM25, RRF and Gemini.")

with st.sidebar:
    st.header("Configuration")

    use_reranker = st.checkbox("Use cross-encoder reranking", value=False)
    top_k = st.slider("Final context chunks", 2, 10, 5)

if "rag_data" not in st.session_state:
    st.session_state.rag_data = None
if "messages" not in st.session_state:
    st.session_state.messages = []

uploads = st.file_uploader("Upload one or more text-based PDFs", type=["pdf"], accept_multiple_files=True)
if st.button("Process PDFs", type="primary", disabled=not uploads):
    try:
        with st.spinner("Extracting, chunking, embedding and indexing PDFs..."):
            pages = load_pdfs([(f.name, f.getvalue()) for f in uploads])
            chunks = chunk_pages(pages)
            if not chunks:
                raise ValueError("No text chunks found. The PDFs may be scanned images.")
            vectors, model = create_embeddings([c["text"] for c in chunks])
            data = {
                "chunks": chunks,
                "embedding_model": model,
                "faiss_index": build_faiss_index(vectors),
                "bm25_index": build_bm25_index(chunks),
                "filenames": sorted({c["filename"] for c in chunks}),
            }
            st.session_state.rag_data = data
            st.session_state.messages = []
        st.success(f"Indexed {len(chunks)} chunks from {len(data['filenames'])} PDF(s).")
    except Exception as exc:
        st.session_state.rag_data = None
        st.error(f"Processing failed: {exc}")

data = st.session_state.rag_data
if data:
    st.subheader("Chat with your documents")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Retrieved evidence and scores"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['filename']} — page {s['page']} | RRF {s.get('rrf_score', 0):.5f} | vector {s.get('vector_score', 0):.3f}**")
                        st.write(s["text"])

    question = st.chat_input("Ask a question about your PDFs...")
    if question:
        if not api_key:
            st.error("Enter a Gemini API key in the sidebar or .env file.")
        else:
            history = st.session_state.messages[-8:]
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    standalone = rewrite_followup(question, history, api_key)
                    retrieved = hybrid_retrieve(standalone, data, top_k_each=10, rrf_k=60)
                    if use_reranker:
                        retrieved = rerank(standalone, retrieved, keep=top_k)
                    else:
                        retrieved = retrieved[:top_k]
                    answer = generate_answer(question, standalone, retrieved, history, api_key)
                    st.markdown(answer)
                    with st.expander("Retrieved evidence and scores", expanded=True):
                        for s in retrieved:
                            st.markdown(f"**{s['filename']} — page {s['page']} | RRF {s.get('rrf_score', 0):.5f} | vector {s.get('vector_score', 0):.3f}**")
                            st.write(s["text"])
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": retrieved})
                except Exception as exc:
                    st.error(f"Error: {exc}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Error: {exc}", "sources": []})
else:
    st.info("Upload PDFs and click Process PDFs. Start with selectable-text PDFs; OCR is not included.")
