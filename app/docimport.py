"""Pull plain text out of uploaded documents.

Handles .txt/.md, .docx and .pdf. Only the text is taken -- fonts, images and
styling are irrelevant once it is going to be rewritten by hand. Structure that
survives is the part a handwritten page can actually show: paragraph breaks,
list bullets and table rows as lines.
"""
import io
import re
import zipfile

MAX_CHARS = 700_000          # matches what the hosted tools accept
MAX_DOCX_UNZIPPED = 100 * 1024 * 1024    # a small .docx can inflate enormously


def _clean(text):
    """Normalise whitespace without destroying the paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("\t", "    ")
    text = re.sub(r"[ ]{3,}", "  ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)          # at most one blank line
    return text.strip()


def from_docx(data):
    import docx
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            total = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile:
        raise ValueError("That is not a valid .docx file.")
    if total > MAX_DOCX_UNZIPPED:
        raise ValueError("That .docx expands to more than %d MB; it is too large "
                         "to read safely." % (MAX_DOCX_UNZIPPED // (1024 * 1024)))
    doc = docx.Document(io.BytesIO(data))
    out = []
    for p in doc.paragraphs:
        t = p.text.strip()
        if not t:
            out.append("")
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        if "list" in style:
            out.append("- " + t)                     # bullets survive as dashes
        else:
            out.append(t)
    for table in doc.tables:                         # rows as tab-free lines
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                out.append("  ".join(cells))
    return "\n".join(out)


def from_pdf(data):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(io.BytesIO(data))
    try:
        parts = []
        for i in range(len(pdf)):
            page = pdf[i]
            tp = page.get_textpage()
            try:
                parts.append(tp.get_text_bounded())
            finally:
                tp.close()
                page.close()
        return "\n\n".join(parts)
    finally:
        pdf.close()


def extract(data, filename=""):
    """Return (text, meta). Raises ValueError with a readable reason."""
    name = (filename or "").lower()
    if not data:
        raise ValueError("That file was empty.")
    if name.endswith(".docx"):
        kind, text = "docx", from_docx(data)
    elif name.endswith(".pdf"):
        kind, text = "pdf", from_pdf(data)
    elif name.endswith((".txt", ".md", ".markdown", ".text", ".csv")):
        kind, text = "text", data.decode("utf-8", errors="replace")
    elif name.endswith(".doc"):
        raise ValueError("Old .doc files are not supported — save it as .docx first.")
    else:
        # Unknown extension: accept it if it decodes as text, refuse if binary.
        if bytes([0]) in data[:4096]:              # NUL bytes mean binary, not text
            raise ValueError("Unsupported file type. Use .txt, .md, .docx or .pdf.")
        try:
            text = data.decode("utf-8")
            kind = "text"
        except UnicodeDecodeError:
            raise ValueError("Unsupported file type. Use .txt, .md, .docx or .pdf.")

    text = _clean(text)
    if not text:
        raise ValueError("No text could be extracted — the file may be scanned "
                         "images rather than text.")
    truncated = len(text) > MAX_CHARS
    if truncated:
        text = text[:MAX_CHARS]
    return text, {
        "kind": kind,
        "chars": len(text),
        "words": len(text.split()),
        "lines": text.count("\n") + 1,
        "truncated": truncated,
        "limit": MAX_CHARS,
    }
