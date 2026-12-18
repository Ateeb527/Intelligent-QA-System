# Intelligent Document Q&A System (RAG)

A multi-PDF conversational RAG application using Python, Gemini, FAISS, BM25, Sentence Transformers and Streamlit.

## Included
- Multi-PDF upload and page-aware extraction with PyPDF.
- Character-based overlapping chunks with filename/page metadata.
- Local dense embeddings using `all-MiniLM-L6-v2`.
- FAISS dense retrieval using normalized vectors and inner-product search.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Gemini answer generation grounded in retrieved context.
- Recent chat history and Gemini-based follow-up query rewriting.
- Source filename, page, vector score and RRF score display.
- Starter Precision@K, Recall@K and Reciprocal Rank evaluation functions.

## Requirements
Python 3.10 or 3.11 recommended. You need a Gemini API key and internet access for package/model downloads and Gemini requests.

## Windows PowerShell setup
Open this folder in VS Code terminal:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## macOS/Linux setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Gemini API key
1. Get a key at https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env`.
3. Put your key in `.env`:
```env
GEMINI_API_KEY=your_actual_key
```
Alternatively, paste the key in the Streamlit sidebar. Never commit `.env` to GitHub.

## Run
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501), upload PDFs, click Process PDFs, then ask questions.

## Try these tests
- Ask a question whose answer is paraphrased in the PDF (semantic retrieval).
- Ask for an exact acronym, name, date or identifier (keyword retrieval).
- Ask a follow-up such as "Can you explain that with an example?"
- Ask about information not in the documents (the assistant should abstain).
- Upload two PDFs and ask a question requiring evidence from both.

## Evaluation
`evaluation/` contains simple ranking metrics. For meaningful evaluation:
1. Prepare a fixed list of questions.
2. Manually label relevant chunk IDs or source pages for each question.
3. Run dense-only, BM25-only and hybrid retrieval on the same questions.
4. Calculate metrics using the same labels.
5. Report actual measured results; do not invent improvements.

## Limitations
- Indexes are built in memory and are not persisted between app sessions.
- Chunking is character-based and page-by-page, not token-aware.
- BM25 uses a simple lowercase word tokenizer.
- Query rewriting and answer generation each call Gemini, adding latency/API usage.
- The optional cross-encoder downloads a model on first use and may be slow on CPU.
- RRF, similarity and reranker scores are ranking signals, not calibrated confidence probabilities.
- Source pages identify retrieved text locations; they do not prove every generated claim.
- RAG can reduce unsupported answers but cannot guarantee correctness.
- Scanned PDFs need OCR, which is not included.
- Text extracted from PDFs is sent to Gemini. Do not upload confidential files unless comfortable with the provider's data policies.
- Chat history is a simple recent-message approach, not persistent long-term memory.

## Good next improvements
Persist indexes; add OCR; improve chunking; build a labelled evaluation dataset; add answer-level evaluation; implement per-user isolation and document deletion before production deployment.
