Intelligent QA System
A conversational, multi-document question answering application built with Retrieval-Augmented Generation (RAG). It combines dense semantic retrieval and sparse keyword retrieval, then uses rank fusion, optional cross-encoder reranking, and Google Gemini to generate answers supported by uploaded PDF content.
Key Features
- Upload multiple text-based PDFs and retain source filenames and page numbers.
- Generate local, normalized sentence embeddings and perform FAISS similarity search.
- Combine semantic and lexical retrieval with BM25 and Reciprocal Rank Fusion (RRF).
- Optionally rerank candidate passages using a cross-encoder.
- Rewrite follow-up questions into standalone retrieval queries using recent conversation history.
- Generate context-grounded answers with filename and page references.
- Inspect retrieved passages and ranking signals in the Streamlit interface.
- Explore retrieval quality using reusable ranking metrics.
System Architecture
```mermaid
flowchart TD
   <img width="1346" height="2748" alt="image" src="https://github.com/user-attachments/assets/bafd7da7-7a13-4cf6-9842-e8683e28666e" />

```
Retrieval and generation pipeline
1. Ingestion: Extract selectable text page by page using PyPDF, normalize whitespace, and split text into 900-character chunks with 150-character overlap. Each chunk receives a unique ID, filename and page number.
2. Dense retrieval: Encode documents and queries with all-MiniLM-L6-v2. FAISS IndexFlatIP ranks normalized vectors by inner product, equivalent to cosine similarity for unit-length vectors.
3. Sparse retrieval: BM25Okapi ranks chunks using lexical relevance, helping retrieve names, acronyms, and exact terms.
4. Rank fusion: Retrieve up to 10 candidates from each method and combine their ranks using RRF with a smoothing constant of 60:
   \(RRF(d) = \sum_{r \in R} \frac{1}{60 + rank_r(d)}\)
   A chunk contributes a term only for rankings in which it appears. Rank fusion avoids directly combining incompatible dense and sparse score scales.
5. Reranking: Optionally score query–passage pairs with cross-encoder/ms-marco-MiniLM-L-6-v2 and keep the highest-scoring passages.
6. Query rewriting and memory: Use up to six recent messages to resolve references in follow-up questions. Answer generation receives up to eight recent messages along with the current question, rewritten query, and retrieved context.
7. Generation: Use gemini-2.5-flash with instructions to ground factual claims in retrieved evidence, cite filenames and page numbers, and indicate when evidence is insufficient.
Technology Stack
Layer	Technology
Programming language	Python
Interface	Streamlit
Document parsing	PyPDF
Embedding model	Sentence Transformers (all-MiniLM-L6-v2)
Dense retrieval	FAISS (IndexFlatIP)
Sparse retrieval	rank-bm25 (BM25Okapi)
Hybrid search	Reciprocal Rank Fusion
Reranker	MS MARCO MiniLM cross-encoder
LLM	Google Gemini 2.5 Flash (google-genai SDK)
Configuration	python-dotenv
Evaluation	Precision@K, Recall@K, RR, MRR
Project Structure
Intelligent-QA-System/
├── app.py                         # Streamlit UI and pipeline orchestration
├── ingestion/
│   ├── pdf_loader.py              # Page-aware PDF extraction
│   └── chunking.py                # Overlapping character-based chunks
├── embeddings/
│   └── embedding_model.py         # Local sentence embeddings
├── retrieval/
│   ├── vector_search.py           # FAISS index and dense search
│   ├── keyword_search.py          # BM25 index and keyword search
│   ├── hybrid_search.py           # Hybrid retrieval orchestration
│   ├── rrf.py                     # Rank fusion
│   └── reranker.py                # Optional cross-encoder
├── generation/
│   ├── gemini_client.py           # Cached Gemini client and model configuration
│   ├── answer_generator.py       # Context construction and answer generation
│   └── prompt_templates.py       # Grounding and citation instructions
├── memory/
│   └── query_rewriter.py         # Conversational query rewriting
├── evaluation/
│   ├── retrieval_metrics.py     # Ranking metric implementations
│   └── evaluate_rag.py           # Illustrative evaluation script
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
Getting Started
Prerequisites
- Python 3.10 or 3.11 recommended
- Git
- A Gemini API key
- Internet access for dependency and model downloads and Gemini API requests
1. Clone the repository
git clone https://github.com/Ateeb527/Intelligent-QA-System.git
cd Intelligent-QA-System
2. Create a virtual environment and install dependencies
Windows (PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
If activation is blocked, use the environment's Python executable directly:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
macOS/Linux
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
3. Configure Gemini
Create an API key in Google AI Studio, then set it in your local .env file.
GEMINI_API_KEY=your_actual_api_key
Never commit real credentials. The example configuration contains only a placeholder.
4. Run the application
streamlit run app.py
Or, when using PowerShell without activating the virtual environment:
.\.venv\Scripts\python.exe -m streamlit run app.py
Open the URL printed by Streamlit (typically http://localhost:8501).
Usage
1. Upload one or more selectable-text PDFs.
2. Click Process PDFs to build the FAISS and BM25 indexes.
3. Select the number of final context chunks (2–10; default 5).
4. Optionally enable cross-encoder reranking.
5. Ask questions about the documents and follow up conversationally.
6. Expand Retrieved evidence and scores to inspect the source passages.
Try paraphrased questions, exact-term lookups, follow-up questions involving pronouns, questions requiring information from multiple PDFs, and questions not answered by the documents.
Evaluation
The repository includes reusable implementations of:
Metric	Purpose
Precision@K	Fraction of returned top-k chunks that are relevant
Recall@K	Fraction of all labelled relevant chunks that are retrieved in the top k
Reciprocal Rank (RR)	Inverse rank of the first relevant result
Mean Reciprocal Rank (MRR)	Mean RR over a set of questions
Run the illustrative example from the repository root:
python -m evaluation.evaluate_rag
The script uses hard-coded example IDs to demonstrate the metrics. It is not an end-to-end benchmark. No measured retrieval or answer-quality improvements are claimed.

For a reproducible benchmark, create a labelled question set, record relevant chunk IDs, compare dense-only, BM25-only, hybrid and hybrid-plus-reranker retrieval under equivalent settings, and report the measured metrics.
Design Notes and Limitations
- The FAISS and BM25 indexes and chat history are session-local and not persisted.
- Chunking is character-based and does not cross page boundaries; scanned PDFs require OCR, which is not implemented.
- Dense search uses an exact flat index; indexing and retrieval costs grow with the document collection.
- Initial model downloads and optional reranking can be slow on CPU. Follow-up query rewriting adds an additional Gemini API call.
- RRF and other retrieval scores are ranking signals, not confidence estimates. The current RRF merge can discard dense-score metadata for overlapping candidates, so displayed vector scores may be incomplete.
- The LLM is prompted to cite supporting sources and abstain when evidence is insufficient, but citation correctness and factual accuracy are not independently verified.
- Retrieved PDF excerpts and conversation context are sent to Gemini for generation; recent messages and follow-up questions are also sent for query rewriting. Avoid uploading confidential material unless authorized and comfortable with the provider's data handling.
- Authentication, persistent document storage, and production security controls are not implemented.
Future Improvements
- Persist indexes and support incremental document updates.
- Add OCR and token-aware or structure-aware chunking.
- Preserve both dense and sparse scores during rank fusion.
- Build a labelled benchmark and evaluate answer grounding and retrieval quality.
- Add document lifecycle controls, per-user access control, and deployment monitoring.
