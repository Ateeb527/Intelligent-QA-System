def chunk_pages(pages, chunk_size=900, chunk_overlap=150):
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size.")
    chunks = []
    for page in pages:
        text, start = page["text"], 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"chunk_id": len(chunks), "filename": page["filename"], "page": page["page"], "text": piece})
            if end >= len(text):
                break
            start = end - chunk_overlap
    return chunks
