"""Write sample attachments for trying Vendor intake in the UI (samples/vendor/).

    python -m scripts.make_vendor_samples

One fictional vendor, BrightLedger, in three files that show the three cases:

  brightledger_intake.pdf        a PDF intake form; payment terms and the security-review
                                 decision are missing (2 gaps)
  brightledger_order_form.docx   a Word order form with the payment terms and the
                                 security-review decision (attach with the PDF: 0 gaps)
  brightledger_quote.eml         an email quoting a DIFFERENT annual cost (attach with the
                                 others: the cost becomes a conflict for a person to decide)

Plus noise in each (a mascot, a coffee order, a conference booth) that must not reach the
record. Fictional data only.
"""

import io
from pathlib import Path

import docx

import config

OUT = config.ROOT / "samples" / "vendor"

PDF_LINES = [
    "Vendor Intake Form - BrightLedger",
    "Submission reference: VI-2026-077   Submitted: 2026-08-12",
    "",
    "Vendor display name: BrightLedger",
    "Legal company name: BrightLedger Analytics GmbH",
    "Website: https://www.brightledger.example",
    "Headquarters: Munich, Germany",
    "Primary contact: Lena Vogel",
    "Contact email: lena.vogel@brightledger.example",
    "Contact phone: +49 89 5550 1234",
    "",
    "Service category: Expense and invoice reconciliation SaaS",
    "NovaOps internal owner department: Finance",
    "Annual contract cost: USD 24,000",
    "Contract start date: January 1, 2027",
    "Contract end date: December 31, 2027",
    "Renewal type: Manual renewal",
    "Data sensitivity: Confidential",
    "",
    "Implementation notes: a four-week onboarding for the Finance team.",
    "",
    "Other: BrightLedger's mascot is an orange fox, and they brought",
    "excellent coffee to the demo. Not part of the CRM record.",
]


def _pdf(lines: list[str]) -> bytes:
    """A small text PDF written by hand (Helvetica, one page), so no PDF writer is needed."""
    def esc(t: str) -> str:
        return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    ops = ["BT", "/F1 11 Tf", "14 TL", "60 760 Td"]
    for i, line in enumerate(lines):
        ops.append(f"({esc(line)}) Tj" if i == 0 else f"T* ({esc(line)}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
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


def _docx(path: Path) -> None:
    d = docx.Document()
    d.add_heading("BrightLedger - Order Form", level=1)
    d.add_paragraph("Order reference: OF-2026-1182")
    table = d.add_table(rows=0, cols=2)
    for k, v in [("Vendor", "BrightLedger"),
                 ("Payment terms", "Net 30 days from invoice date"),
                 ("Security review required", "Yes - the service processes supplier invoices"),
                 ("Annual subscription", "USD 24,000")]:
        row = table.add_row().cells
        row[0].text, row[1].text = k, v
    d.add_paragraph("Our booth at FinanceTech Berlin will be the blue one next to the entrance.")
    d.save(path)


EML = """From: Jonas Brandt <jonas.brandt@brightledger.example>
To: Finance Procurement <procurement@novaops.example>
Date: Thu, 13 Aug 2026 10:20:00 +0000
Subject: BrightLedger - updated quote
Content-Type: text/plain; charset=utf-8

Hello NovaOps team,

Following our call, the updated annual subscription for BrightLedger is USD 26,400,
covering two extra entity ledgers. Everything else in the intake form stays the same.

We are also sponsoring the coffee bar at the Finance Leaders summit next month.

Best,
Jonas Brandt
Account Executive, BrightLedger
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "brightledger_intake.pdf").write_bytes(_pdf(PDF_LINES))
    _docx(OUT / "brightledger_order_form.docx")
    (OUT / "brightledger_quote.eml").write_text(EML, encoding="utf-8", newline="\r\n")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.relative_to(config.ROOT)}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
