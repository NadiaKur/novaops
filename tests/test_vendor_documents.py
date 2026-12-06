"""Attachments -> source text (vendor/documents.py), offline. Every format is built in the
test itself, so no fixture files and no model call."""

import io

import pytest

from vendor import documents
from vendor.documents import DocumentRejected


def minimal_pdf(text: str) -> bytes:
    """A one-page PDF with a text layer, written by hand (no PDF writer needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def docx_bytes(paragraphs: list[str], table: list[list[str]] = ()) -> bytes:
    import docx
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_pdf_text_layer_is_read():
    assert "HelioDesk annual cost USD 28800" in documents.to_text("intake.pdf", minimal_pdf("HelioDesk annual cost USD 28800"))


def test_docx_paragraphs_and_tables_are_read():
    text = documents.to_text("intake.docx", docx_bytes(["Vendor: CipherNest"], [["Payment terms", "Net 45"]]))
    assert "Vendor: CipherNest" in text and "Payment terms | Net 45" in text


def test_eml_headers_and_body():
    eml = (b"From: Miguel Santos <miguel.santos@routepilot.example>\r\nTo: leah@novaops.example\r\n"
           b"Subject: RoutePilot order\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n"
           b"The annual subscription is USD 18,600.\r\n")
    text = documents.to_text("thread.eml", eml)
    assert "From: Miguel Santos" in text and "USD 18,600" in text


def test_html_tags_and_scripts_are_stripped():
    text = documents.to_text("page.html", b"<html><script>alert(1)</script><p>Net 30 &amp; manual</p></html>")
    assert text == "Net 30 & manual"


def test_rejections_say_why():
    with pytest.raises(DocumentRejected, match="not supported"):
        documents.to_text("contract.xlsx", b"x")
    with pytest.raises(DocumentRejected, match="no text found"):
        documents.to_text("empty.txt", b"   ")
    with pytest.raises(DocumentRejected, match="could not be read"):
        documents.to_text("broken.pdf", b"not a pdf")
    with pytest.raises(DocumentRejected, match="at most"):
        documents.combine([(f"{i}.txt", b"x") for i in range(documents.MAX_FILES + 1)])


def test_several_files_become_one_source_with_headers():
    text, info = documents.combine([("form.txt", b"Vendor: HelioDesk"),
                                    ("terms.docx", docx_bytes(["Payment terms: Net 30"]))])
    assert "===== Document 1 of 2: form.txt =====" in text
    assert "===== Document 2 of 2: terms.docx =====" in text
    assert "Payment terms: Net 30" in text
    assert [i["name"] for i in info] == ["form.txt", "terms.docx"]
