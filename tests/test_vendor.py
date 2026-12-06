"""Vendor extractor, offline (§10 "Hints": the 0/1/2 counts are the assertion and need no
human). A fake `converse` returns a canned tool call, so no Bedrock call is made; what is
tested is everything the code decides: normalization, grounding, missing fields,
follow-ups, schema validity, and the standalone boundary."""

import subprocess
import sys

import pytest

import config
from vendor import extractor
from vendor.extractor import VendorExtractionError, extract

SOURCES = config.VENDOR_DIR / "sources"


def fake(record: dict, questions=(), conflicts=()):
    """A converse() stand-in that 'calls' submit_vendor_record with this payload."""
    def converse(**kwargs):
        assert kwargs["tool_config"]["toolChoice"] == {"tool": {"name": "submit_vendor_record"}}
        return {"output": {"message": {"content": [{"toolUse": {
            "name": "submit_vendor_record", "toolUseId": "t1",
            "input": {"record": record, "follow_up_questions": list(questions),
                      "conflicts": list(conflicts)}}}]}}}
    return converse


def full_record(**over) -> dict:
    base = {f: None for f in extractor.record_fields()}
    base.update(vendor_name="HelioDesk", legal_name="HelioDesk Technologies Ltd.",
                primary_contact_name="Ava Patel", primary_contact_email="ava.patel@heliodesk.example",
                service_category="Customer support quality assurance SaaS",
                internal_owner_department="Customer Success", annual_cost_usd=28800,
                contract_start_date="October 1, 2026", contract_end_date="2027-09-30",
                renewal_type="Manual", payment_terms="Net 30 days from invoice",
                data_sensitivity="confidential", security_review_required="Yes",
                website="https://www.heliodesk.example", contact_phone="+44 20 7946 0281")
    base.update(over)
    return base


def source(name: str) -> str:
    return (SOURCES / f"{name}.md").read_text(encoding="utf-8")


def test_required_and_optional_come_from_the_schema():
    req = extractor.required_fields()
    assert len(req) == 13 and "payment_terms" in req
    assert not {"website", "contact_phone", "headquarters", "implementation_notes"} & set(req)


def test_complete_source_has_no_gaps_and_is_normalized():
    r = extract(source("formal_vendor_intake"), "V-I-01", "formal_document", converse=fake(full_record()))
    assert r["missing_required_fields"] == [] and r["follow_up_questions"] == []
    rec = r["record"]
    assert rec["contract_start_date"] == "2026-10-01"           # "October 1, 2026"
    assert rec["renewal_type"] == "manual" and rec["data_sensitivity"] == "Confidential"
    assert rec["security_review_required"] is True and rec["annual_cost_usd"] == 28800


def test_missing_is_computed_from_nulls_not_from_the_model():
    # The model fills payment_terms AND claims it is missing: code believes the record.
    rec = full_record(payment_terms=None, legal_name=None)
    proposed = [{"field": "payment_terms", "question": "What are the payment terms?"},
                {"field": "renewal_type", "question": "Is it automatic?"}]     # not missing
    r = extract(source("formal_vendor_intake"), "V-I-01", "formal_document", converse=fake(rec, proposed))
    assert r["missing_required_fields"] == ["legal_name", "payment_terms"]
    assert [q["field"] for q in r["follow_up_questions"]] == ["legal_name", "payment_terms"]
    assert r["follow_up_questions"][1]["question"] == "What are the payment terms?"   # the model's
    assert "legal name" in r["follow_up_questions"][0]["question"]                    # the template


def test_optional_absence_creates_no_follow_up():
    rec = full_record(website=None, contact_phone=None, headquarters=None, implementation_notes=None)
    r = extract(source("formal_vendor_intake"), "V-I-01", "formal_document", converse=fake(rec))
    assert r["missing_required_fields"] == [] and r["follow_up_questions"] == []
    assert r["record"]["website"] is None          # every key present, null where unstated


def test_invented_identifiers_are_dropped():
    # RoutePilot's thread states no website and no phone; a guessed one must not survive.
    rec = full_record(vendor_name="RoutePilot", legal_name="RoutePilot Ltd.",
                      primary_contact_name="Miguel Santos", primary_contact_email="info@routepilot.example",
                      website="www.routepilot.example", contact_phone="+1 555 0100",
                      renewal_type="automatic", data_sensitivity="Internal")
    r = extract(source("procurement_email_chain"), "V-I-02", "email_chain", converse=fake(rec))
    for field in ("legal_name", "primary_contact_email", "website", "contact_phone"):
        assert r["record"][field] is None, field
    assert {"legal_name", "primary_contact_email"} <= set(r["missing_required_fields"])
    assert sum("does not appear in the source" in c for c in r["conflicts"]) == 4


def test_cost_in_words_written_as_a_string_is_normalized():
    r = extract(source("formal_vendor_intake"), "V-I-01", "formal_document",
                converse=fake(full_record(annual_cost_usd="USD 28,800")))
    assert r["record"]["annual_cost_usd"] == 28800


def test_unparseable_values_become_null_with_a_conflict():
    rec = full_record(contract_end_date="sometime next year", renewal_type="evergreen")
    r = extract(source("formal_vendor_intake"), "V-I-01", "formal_document", converse=fake(rec))
    assert r["record"]["contract_end_date"] is None and r["record"]["renewal_type"] is None
    assert {"contract_end_date", "renewal_type"} <= set(r["missing_required_fields"])


def test_no_tool_call_raises():
    def converse(**_):
        return {"output": {"message": {"content": [{"text": "Here is the record..."}]}}}
    with pytest.raises(VendorExtractionError):
        extract("x", "V-X", "formal_document", converse=converse)


def test_result_validates_against_the_supplied_schema():
    import jsonschema
    r = extract(source("discovery_call_transcript"), "V-I-03", "call_transcript",
                converse=fake(full_record(vendor_name="CipherNest", legal_name=None,
                                          primary_contact_name="Nora Fischer",
                                          primary_contact_email="nora.fischer@ciphernest.example",
                                          website=None, contact_phone="+49 30 5557 0184",
                                          data_sensitivity="Restricted", security_review_required=None)))
    jsonschema.Draft202012Validator(extractor.schema(), format_checker=jsonschema.FormatChecker()).validate(r)
    assert r["missing_required_fields"] == ["legal_name", "security_review_required"]


def test_standalone_without_the_agent():
    """§10: 'If deleting your whole graph breaks the vendor extractor, the boundary is in the
    wrong place.' Importing it must not import agent/ or server/."""
    code = ("import sys, vendor, vendor.traced, vendor.store; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('agent', 'server', 'langgraph')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


# --- the UI's review step: a person fills gaps, then the record is saved (vendor/store.py) ---

from server import db as seed_db   # tests only: a throwaway seeded database for the audit_log
from vendor import store
from vendor.extractor import complete


def routepilot() -> dict:
    rec = full_record(vendor_name="RoutePilot", legal_name="RoutePilot Systems Inc.",
                      primary_contact_name="Miguel Santos",
                      primary_contact_email="miguel.santos@routepilot.example",
                      payment_terms=None, website=None, contact_phone=None,
                      renewal_type="automatic", data_sensitivity="Internal")
    return extract(source("procurement_email_chain"), "V-I-02", "email_chain", converse=fake(rec))


def test_a_person_fills_only_the_gaps_and_values_are_normalized():
    r = routepilot()
    assert r["missing_required_fields"] == ["payment_terms"]
    done, filled = complete(r, {"payment_terms": "Net 30"})
    assert done["missing_required_fields"] == [] and filled == ["payment_terms"]
    assert done["follow_up_questions"] == []
    with pytest.raises(ValueError):
        complete(r, {"annual_cost_usd": 1})          # not a gap: a person cannot overwrite it


def test_save_refuses_an_incomplete_record_and_duplicates(tmp_path):
    path = seed_db.reset(tmp_path / "novaops.db")
    r = routepilot()
    with pytest.raises(store.StoreRefused, match="payment_terms"):
        store.save(r, "E004", [], db_path=path)
    done, filled = complete(r, {"payment_terms": "Net 30"})
    saved = store.save(done, "E004", filled, db_path=path)
    assert saved["record_id"] == "VR001" and saved["human_filled"] == ["payment_terms"]
    with pytest.raises(store.StoreRefused, match="already saved as VR001"):
        store.save(done, "E004", filled, db_path=path)
    assert [x["record_id"] for x in store.records(db_path=path)] == ["VR001"]


def test_delete_removes_the_record_and_leaves_an_audit_row(tmp_path):
    path = seed_db.reset(tmp_path / "novaops.db")
    done, filled = complete(routepilot(), {"payment_terms": "Net 30"})
    store.save(done, "E004", filled, db_path=path)
    assert store.delete("VR001", "E006", db_path=path)["deleted"] == "VR001"
    assert store.records(db_path=path) == []
    events = seed_db.connect(path).execute(
        "SELECT event_type, actor_employee_id FROM audit_log WHERE entity_type = 'vendor_record' "
        "ORDER BY event_id").fetchall()
    assert [tuple(e) for e in events] == [("vendor_record_approved", "E004"), ("vendor_record_deleted", "E006")]
    with pytest.raises(store.StoreRefused):
        store.delete("VR001", "E006", db_path=path)


# --- several attached files for one vendor: one call per file, merged in code ---------

from vendor.extractor import extract_many, merge


def test_merge_takes_agreement_and_fills_gaps_across_files():
    a = routepilot()                                       # no payment terms
    b = extract(source("procurement_email_chain") + "\nPayment terms: Net 30 days from invoice.",
                "x", "formal_document", converse=fake(full_record(
                    vendor_name="RoutePilot", legal_name="RoutePilot Systems Inc.",
                    primary_contact_name="Miguel Santos", primary_contact_email="miguel.santos@routepilot.example",
                    payment_terms="Net 30 days from invoice", website=None, contact_phone=None,
                    renewal_type="automatic", data_sensitivity="Internal")))
    m = merge([("thread.eml", a), ("terms.docx", b)], "files", "email_chain")
    assert m["missing_required_fields"] == [] and m["record"]["payment_terms"] == "Net 30 days from invoice"
    assert not any("disagree" in c for c in m["conflicts"])


def test_merge_leaves_a_disagreement_empty_for_a_person():
    a, b = routepilot(), routepilot()
    b["record"]["annual_cost_usd"] = 20000                 # the order form says something else
    m = merge([("thread.eml", a), ("order_form.docx", b)], "files", "email_chain")
    assert m["record"]["annual_cost_usd"] is None
    assert "annual_cost_usd" in m["missing_required_fields"]
    assert any("annual_cost_usd: the documents disagree" in c and "order_form.docx" in c for c in m["conflicts"])


def test_merge_does_not_call_rewording_a_conflict():
    a, b = routepilot(), routepilot()
    a["record"]["service_category"] = "SaaS spend analytics"
    b["record"]["service_category"] = "SaaS spend analytics platform"
    m = merge([("a.eml", a), ("b.docx", b)], "files", "email_chain")
    assert m["record"]["service_category"] == "SaaS spend analytics platform"


def test_extract_many_makes_one_call_per_file():
    calls = []
    conv = fake(full_record())
    def counting(**kw):
        calls.append(kw)
        return conv(**kw)
    doc = source("formal_vendor_intake")
    extract_many([("a.txt", doc, "formal_document"), ("b.txt", doc, "formal_document")], "files", converse=counting)
    assert len(calls) == 2


def test_classifications_count_only_if_the_source_mentions_them():
    # A two-line order form never mentions renewal or classification; the model said
    # "ambiguous" and "Public" anyway (seen live). Code drops both.
    form = "RoutePilot order form. Payment terms: Net 30 days from invoice date."
    r = extract(form, "f", "formal_document", converse=fake(full_record(
        vendor_name="RoutePilot", legal_name=None, primary_contact_name=None, primary_contact_email=None,
        website=None, contact_phone=None, renewal_type="ambiguous", data_sensitivity="Public",
        payment_terms="Net 30 days from invoice date")))
    assert r["record"]["renewal_type"] is None and r["record"]["data_sensitivity"] is None
    # ...and keeps them where the source states them.
    r = extract(source("procurement_email_chain"), "V-I-02", "email_chain", converse=fake(full_record(
        vendor_name="RoutePilot", legal_name="RoutePilot Systems Inc.", primary_contact_name="Miguel Santos",
        primary_contact_email="miguel.santos@routepilot.example", website=None, contact_phone=None,
        renewal_type="automatic", data_sensitivity="Internal")))
    assert (r["record"]["renewal_type"], r["record"]["data_sensitivity"]) == ("automatic", "Internal")
