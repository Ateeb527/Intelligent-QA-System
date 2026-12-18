import io
from pypdf import PdfReader

def load_pdfs(uploaded_pdfs):
    pages = []
    for filename, pdf_bytes in uploaded_pdfs:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page_number, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            if text:
                pages.append({"filename": filename, "page": page_number, "text": text})
    if not pages:
        raise ValueError("No selectable text found. PDFs may be scanned; OCR is not included.")
    return pages
