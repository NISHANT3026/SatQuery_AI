from .data import project_path
import re


def answer_pdf(path, question):
    try:
        from pypdf import PdfReader
    except ImportError:
        return "PDF text analysis is unavailable because pypdf is not installed."
    try:
        reader = PdfReader(project_path(path))
        if reader.is_encrypted:
            return "Encrypted PDFs are not supported."
        if len(reader.pages) > 100:
            return "Please attach a PDF containing at most 100 pages."
        pages = [(i+1, (p.extract_text() or '')[:40000]) for i,p in enumerate(reader.pages)]
        words = set(re.findall(r"[a-z0-9]{3,}", question.lower())) - {"the", "this", "and", "what", "about", "tell", "please", "pdf", "document"}
        passages = [(len(words & set(re.findall(r"[a-z0-9]{3,}", line.lower()))), n, line.strip()) for n,text in pages for line in re.split(r"\n\s*\n|(?<=[.!?])\s+",text) if line.strip()]
        if not passages:
            return "No extractable text. Scanned PDFs require OCR, which is not installed."
        summary = any(w in question.lower() for w in ("summary", "summarize", "overview", "describe"))
        ranked = passages[:5] if summary else sorted(passages, key=lambda x:x[0], reverse=True)[:5]
        if not summary:
            ranked = [x for x in ranked if x[0] > 0]
        if not ranked:
            return "No matching passages found in the PDF. Try a specific keyword."
        return "Extracted PDF passages (not generated answers):\n" + "\n".join(f"- Page {n}: {line[:500]}" for _,n,line in ranked)
    except Exception:
        return "Unable to read this PDF. It may be invalid or unsupported."
