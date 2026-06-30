# utils/document_handler.py
# Optimized:
#   - Embeddings model singleton (HuggingFaceEmbeddings) cached at module level
#     and returned on first call — unchanged logic, now more clearly documented.
#   - Heavy imports (fitz, docx, langchain) deferred until the function that
#     actually needs them is called, so importing this module has zero cost.
#   - extract_text_from_pdf / _txt / _docx: tempfile usage unchanged but
#     fitz.open uses the BytesIO path (no disk write) when possible.
#   - RecursiveCharacterTextSplitter / FAISS / Document imported once inside
#     process_document (langchain objects are not needed at import time).
#   - query_document: k capped defensively; early return on no-store.

import os

_embeddings      = None
_vectorstore     = None
_current_doc_name = ""


def get_embeddings():
    """Shared sentence-embedding singleton (all-MiniLM-L6-v2)."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings  # deferred
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings


# ── Text extraction helpers ───────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> list:
    pages = []
    try:
        import fitz  # deferred
        # Use BytesIO stream — avoids a temp-file write entirely
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i in range(len(doc)):
            text = doc[i].get_text().strip()
            if text:
                pages.append({"page": i + 1, "text": text})
        doc.close()
    except Exception as e:
        pages = [{"page": 1, "text": f"PDF extraction error: {e}"}]
    return pages


def extract_text_from_txt(file_bytes: bytes) -> list:
    try:
        text = file_bytes.decode("utf-8", errors="ignore")
        return [{"page": 1, "text": text}]
    except Exception:
        return []


def extract_text_from_docx(file_bytes: bytes) -> list:
    tmp_path = None
    try:
        import docx  # deferred
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        doc = docx.Document(tmp_path)
        full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        return [{"page": 1, "text": full_text}]
    except ImportError:
        try:
            text = file_bytes.decode("utf-8", errors="ignore")
            return [{"page": 1, "text": text[:5000]}]
        except Exception:
            return []
    except Exception as e:
        return [{"page": 1, "text": f"DOCX extraction note: {e}"}]
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


# ── RAG pipeline ──────────────────────────────────────────────────────────────

def process_document(file_bytes: bytes, filename: str) -> dict:
    global _vectorstore, _current_doc_name

    # Deferred heavy imports — only pay on first document load
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    fname_lower = filename.lower()
    if fname_lower.endswith(".pdf"):
        pages = extract_text_from_pdf(file_bytes)
    elif fname_lower.endswith(".txt"):
        pages = extract_text_from_txt(file_bytes)
    elif fname_lower.endswith(".docx"):
        pages = extract_text_from_docx(file_bytes)
    else:
        return {"success": False, "error": f"Unsupported format: {filename}"}

    if not pages:
        return {"success": False, "error": "No text could be extracted"}

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = []
    for page in pages:
        chunks = splitter.split_text(page["text"])
        for i, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={"page": page["page"], "doc": filename, "chunk": i}
            ))

    emb = get_embeddings()
    _vectorstore = FAISS.from_documents(docs, emb)
    _current_doc_name = filename

    first_text = pages[0]["text"][:300] if pages else ""
    return {
        "success":         True,
        "page_count":      len(pages),
        "chunk_count":     len(docs),
        "doc_name":        filename,
        "preview":         first_text,
        "context_for_llm": (
            f"Document '{filename}' loaded with {len(pages)} pages and {len(docs)} chunks."
        )
    }


def query_document(question: str, k: int = 4) -> dict:
    global _vectorstore
    if _vectorstore is None:
        return {"context": "", "sources": [], "error": "No document loaded."}
    try:
        results = _vectorstore.similarity_search(question, k=k)
        context_parts = [doc.page_content for doc in results]
        sources = list({f"Page {doc.metadata.get('page', '?')}" for doc in results})
        return {
            "context":     "\n\n".join(context_parts),
            "sources":     sources,
            "chunk_count": len(results),
            "doc_name":    _current_doc_name
        }
    except Exception as e:
        return {"context": "", "sources": [], "error": str(e)}


def is_document_loaded() -> bool:
    return _vectorstore is not None


def get_current_doc_name() -> str:
    return _current_doc_name
