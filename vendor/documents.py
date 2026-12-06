"""Attached files -> the text the extractor reads (UI extension, README "Vendor").

Supported: .txt .md .eml .html/.htm .pdf .docx. Several files for the SAME vendor are
joined into one source, each under a header naming its file, so the model, the
grounding check (which looks for values in this text) and the person reviewing all see
the same thing. The combined text is shown in the UI before extraction.

A scanned PDF has no text layer; it is refused with that reason rather than passed on
as an empty source the model would "fill in".
"""

import email
import email.policy
import html
import io
import re
from pathlib import PurePath

SUPPORTED = (".txt", ".md", ".eml", ".html", ".htm", ".pdf", ".docx")
MAX_FILES = 5
MAX_BYTES = 5 * 1024 * 1024
MAX_CHARS = 60_000          # the combined source, so one model call stays one model call


class DocumentRejected(ValueError):
    """A file that cannot become source text; the message says why."""


def _html_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style).*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h\d>|</tr>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def _eml_text(data: bytes) -> str:
    msg = email.message_from_bytes(data, policy=email.policy.default)
    head = "\n".join(f"{h}: {msg[h]}" for h in ("From", "To", "Cc", "Date", "Subject") if msg[h])
    body = msg.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    if body is not None and body.get_content_type() == "text/html":
        text = _html_text(text)
    return f"{head}\n\n{text}".strip()


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()


def _docx_text(data: bytes) -> str:
    import docx
    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts).strip()


def to_text(name: str, data: bytes) -> str:
    """One file's text. Raises DocumentRejected with a reason a person can act on."""
    ext = PurePath(name).suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentRejected(f"{name}: {ext or 'no extension'} is not supported ({', '.join(SUPPORTED)})")
    if len(data) > MAX_BYTES:
        raise DocumentRejected(f"{name}: larger than {MAX_BYTES // (1024 * 1024)} MB")
    try:
        if ext == ".pdf":
            text = _pdf_text(data)
        elif ext == ".docx":
            text = _docx_text(data)
        elif ext == ".eml":
            text = _eml_text(data)
        else:
            raw = data.decode("utf-8-sig", errors="replace")
            text = _html_text(raw) if ext in (".html", ".htm") else raw.strip()
    except DocumentRejected:
        raise
    except Exception as exc:                       # a corrupt file, not a server error
        raise DocumentRejected(f"{name}: could not be read ({type(exc).__name__})") from exc
    if not text.strip():
        raise DocumentRejected(f"{name}: no text found" + (" (a scanned PDF has no text layer)" if ext == ".pdf" else ""))
    return text


def combine(files: list[tuple[str, bytes]]) -> tuple[str, list[dict]]:
    """Several files for the same vendor -> (one source text, [{name, chars}]).
    Each file is under its own header; the extraction rules tell the model what to do
    when the files disagree."""
    if not files:
        raise DocumentRejected("no files attached")
    if len(files) > MAX_FILES:
        raise DocumentRejected(f"at most {MAX_FILES} files per vendor")
    parts, info = [], []
    for i, (name, data) in enumerate(files, 1):
        text = to_text(name, data)
        parts.append(f"===== Document {i} of {len(files)}: {name} =====\n{text}")
        info.append({"name": name, "chars": len(text), "text": text,
                     "source_type": "email_chain" if name.lower().endswith(".eml") else None})
    combined = "\n\n".join(parts)
    if len(combined) > MAX_CHARS:
        raise DocumentRejected(f"the attached files hold {len(combined):,} characters; the limit for one "
                               f"extraction is {MAX_CHARS:,}")
    return combined, info
