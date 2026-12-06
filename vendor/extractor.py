"""Vendor CRM extraction: one model call per source, then deterministic validation
(PROJECT-DESCRIPTION §10, Milestone 6).

    from vendor import extract
    result = extract(text, source_id="V-I-01", source_type="formal_document")

Workflow (§10):
  1. load the supplied schema and the extraction rules;
  2. ONE Bedrock `converse` call with a forced `submit_vendor_record` tool call;
  3-7. in CODE, never on the model's word:
       - normalize dates to YYYY-MM-DD, cost to integer USD, enums to their spelling;
       - GROUNDING: identifiers that must appear in the source verbatim (names, email,
         website, phone) are dropped to null, with a `conflicts` entry, when they do not;
       - MISSING: `missing_required_fields` is computed from the record's nulls over the
         schema's `x-crm-required` fields, so it cannot disagree with the record;
       - FOLLOW-UPS: the model's proposed questions are kept only for fields that are
         actually missing, one each; a missing field without one gets a template question;
       - validate against the JSON Schema before returning; a result that does not
         validate raises instead of being returned.

Design choices (README, "Vendor"): the three code-side rules above were chosen over
trusting the model's own missing-field list, model-only questions, and prompt-only
"never guess". One call per source, no retry wrapper (§10, "Reuse those atoms, not the
multi-attempt retry wrapper").

No LangChain, no LangGraph, nothing from agent/ or server/.
"""

import copy
import json
import re
from datetime import datetime
from functools import lru_cache
from typing import Callable

import jsonschema

import config
import llm

SCHEMA_PATH = config.VENDOR_DIR / "schemas" / "vendor_extraction_result.schema.json"
TOOL_NAME = "submit_vendor_record"
SOURCE_TYPES = ("formal_document", "email_chain", "call_transcript")

# Identifiers a model is tempted to invent from a vendor's name (an email at the vendor's
# domain, a "Ltd." legal name, a www. website). Each must appear in the source.
VERBATIM_FIELDS = ("vendor_name", "legal_name", "primary_contact_name", "data_sensitivity", "renewal_type",
                   "primary_contact_email", "website", "contact_phone")

RULES = """You extract ONE vendor CRM record from ONE source document for NovaOps procurement.

Rules:
- Fill a field only from what the source STATES. Use null for anything it does not state.
  Never guess from the vendor's name, category or industry convention: no invented legal
  suffix ("Ltd.", "Inc."), no email or website built from the vendor name, no "Net 30"
  because it is common, no security-review decision nobody made.
- A source that says a fact is still open ("I still need the legal name", "please send the
  payment terms", "cannot find a decision") does NOT state it: null.
- annual_cost_usd: the annual amount as an integer number of US dollars (words count:
  "eighteen thousand six hundred" is 18600).
- Dates: YYYY-MM-DD.
- renewal_type: automatic | manual | usage_based | ambiguous.
- data_sensitivity: Public | Internal | Confidential | Restricted | Highly Restricted.
- security_review_required: true or false only if the source states the decision.
- internal_owner_department: the NovaOps department that owns the service.
- implementation_notes: only implementation facts (setup period, pilot scope). Marketing,
  awards, logos, demos, banners, food, scheduling and anecdotes belong nowhere.
- follow_up_questions: for each REQUIRED field you left null, one short, specific question
  to the vendor or the buyer that would fill it.
- conflicts: statements in the source that contradict each other, if any.
"""


class VendorExtractionError(RuntimeError):
    """The model's output could not be turned into a schema-valid result."""


# --- the contract -----------------------------------------------------------------------

@lru_cache(maxsize=1)
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def record_fields() -> dict[str, dict]:
    """name -> property schema of the CRM record, with $refs resolved."""
    defs = schema()["$defs"]
    props = {}
    for name, prop in defs["vendor_crm_record"]["properties"].items():
        resolved = dict(defs[prop["$ref"].split("/")[-1]]) if "$ref" in prop else {}
        props[name] = {**resolved, **{k: v for k, v in prop.items() if k != "$ref"}}
    return props


def required_fields() -> list[str]:
    """The fields whose absence is a gap, from the schema's `x-crm-required` marker."""
    return [n for n, p in record_fields().items() if p.get("x-crm-required")]


def tool_config() -> dict:
    """The forced `submit_vendor_record` tool: the record (every key, nullable) plus the
    model's proposed follow-up questions and conflicts."""
    record = {}
    for name, prop in record_fields().items():
        p = {"type": prop["type"]}
        if "enum" in prop:
            p["enum"] = prop["enum"]
        p["description"] = ("REQUIRED for the CRM. " if prop.get("x-crm-required") else "Optional. ") + \
            "null if the source does not state it."
        record[name] = p
    input_schema = {
        "type": "object",
        "required": ["record", "follow_up_questions", "conflicts"],
        "properties": {
            "record": {"type": "object", "required": list(record), "properties": record},
            "follow_up_questions": {
                "type": "array",
                "items": {"type": "object", "required": ["field", "question"],
                          "properties": {"field": {"type": "string", "enum": required_fields()},
                                         "question": {"type": "string"}}}},
            "conflicts": {"type": "array", "items": {"type": "string"}},
        },
    }
    return {"tools": [{"toolSpec": {
                "name": TOOL_NAME,
                "description": "Submit the vendor CRM record extracted from the source.",
                "inputSchema": {"json": input_schema}}}],
            "toolChoice": {"tool": {"name": TOOL_NAME}}}


# --- normalization and grounding (code, not the model) -----------------------------------

_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%B %d %Y",
                 "%Y/%m/%d", "%d/%m/%Y")


def normalize_date(value) -> str | None:
    if value is None:
        return None
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(value).strip())
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"unrecognized date {value!r}")


def normalize_cost(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"cost is a boolean: {value!r}")
    if isinstance(value, (int, float)):
        if float(value) != int(value):
            raise ValueError(f"cost is not whole dollars: {value!r}")
        return int(value)
    digits = re.sub(r"(?i)usd|us\$|\$|,|\s|dollars?", "", str(value))
    if not digits.isdigit():
        raise ValueError(f"cost is not a number: {value!r}")
    return int(digits)


def normalize_bool(value) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("yes", "true", "required"):
        return True
    if text in ("no", "false", "not required"):
        return False
    raise ValueError(f"not a yes/no decision: {value!r}")


def normalize_enum(value, allowed: list) -> str | None:
    if value is None:
        return None
    for option in allowed:
        if option is not None and str(value).strip().lower() == option.lower():
            return option
    raise ValueError(f"{value!r} is not one of {[a for a in allowed if a]}")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# Classifications the model tends to fill in for a source that never mentions them (seen:
# a two-line order form came back "Public" and renewal "ambiguous"). The value counts only
# if the source talks about it.
_STATED_BY = {
    "data_sensitivity": lambda v, src: _squash(v) in src,
    "renewal_type": lambda v, src: "renew" in src and (v in ("ambiguous", "usage_based") or v[:6] in src),
}


def grounded(field: str, value, source: str) -> bool:
    """Whether a value is stated in the source: identifiers as written (case and spacing
    aside), classifications only if the source mentions them."""
    if value is None:
        return True
    if field in _STATED_BY:
        return _STATED_BY[field](str(value), _squash(source))
    if field == "contact_phone":
        digits = re.sub(r"\D", "", str(value))
        return len(digits) >= 6 and digits in re.sub(r"\D", "", source)
    text = str(value)
    if field == "website":
        text = re.sub(r"^https?://", "", text).rstrip("/")
    return _squash(text) in _squash(source)


def _clean_record(raw: dict, source: str, conflicts: list[str]) -> dict:
    fields = record_fields()
    record = {}
    for name, prop in fields.items():
        value = raw.get(name)
        if isinstance(value, str) and not value.strip():
            value = None
        try:
            if prop.get("format") == "date":
                value = normalize_date(value)
            elif name == "annual_cost_usd":
                value = normalize_cost(value)
            elif "boolean" in prop["type"]:
                value = normalize_bool(value)
            elif "enum" in prop:
                value = normalize_enum(value, prop["enum"])
        except ValueError as exc:
            conflicts.append(f"{name}: dropped, {exc}")
            value = None
        if name in VERBATIM_FIELDS and not grounded(name, value, source):
            conflicts.append(f"{name}: dropped {value!r}, it does not appear in the source")
            value = None
        record[name] = value
    return record


def _questions(proposed: list, missing: list[str]) -> list[dict]:
    """One question per missing required field: the model's if it wrote one for that field,
    a template otherwise. Questions for fields that are not missing are discarded."""
    chosen: dict[str, str] = {}
    for q in proposed or []:
        if isinstance(q, dict) and q.get("field") in missing and str(q.get("question", "")).strip():
            chosen.setdefault(q["field"], str(q["question"]).strip())
    return [{"field": f, "question": chosen.get(f) or
             f"Could you confirm the {f.replace('_', ' ')} for this vendor?"} for f in missing]


# --- the one call -----------------------------------------------------------------------

def _tool_input(response: dict) -> dict:
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block and block["toolUse"].get("name") == TOOL_NAME:
            payload = block["toolUse"].get("input")
            if isinstance(payload, str):
                payload = json.loads(payload)
            return payload or {}
    raise VendorExtractionError(f"the model did not call {TOOL_NAME}")


def _validate(result: dict) -> None:
    errors = sorted(jsonschema.Draft202012Validator(
        schema(), format_checker=jsonschema.FormatChecker()).iter_errors(result), key=str)
    if errors:
        raise VendorExtractionError("; ".join(e.message for e in errors[:5]))


def complete(result: dict, values: dict) -> tuple[dict, list[str]]:
    """A HUMAN fills required fields the source did not state (the UI's review step).
    Only fields that are currently missing can be filled; each value goes through the same
    normalization as the model's. Returns (new result, fields filled). Grounding does not
    apply: a person entering a value is the authority the source lacked.
    Raises ValueError for a field that is not missing or a value that does not normalize."""
    fields = record_fields()
    new = copy.deepcopy(result)
    filled = []
    for name, value in values.items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if name not in result["missing_required_fields"]:
            raise ValueError(f"{name} is not a missing required field; only gaps can be filled")
        prop = fields[name]
        if prop.get("format") == "date":
            value = normalize_date(value)
        elif name == "annual_cost_usd":
            value = normalize_cost(value)
        elif "boolean" in prop["type"]:
            value = normalize_bool(value)
        elif "enum" in prop:
            value = normalize_enum(value, prop["enum"])
        else:
            value = str(value).strip()
        new["record"][name] = value
        filled.append(name)
    new["missing_required_fields"] = [f for f in required_fields() if new["record"][f] is None]
    new["follow_up_questions"] = [q for q in result["follow_up_questions"]
                                  if q["field"] in new["missing_required_fields"]]
    _validate(new)
    return new, filled


def _same(a, b) -> str | None:
    """'equal' / 'a' / 'b' when two values agree (b or a being the fuller wording of the
    same free text), None when they disagree. Typed values must be identical."""
    if a == b:
        return "equal"
    if isinstance(a, str) and isinstance(b, str):
        x, y = _squash(a), _squash(b)
        if x == y:
            return "equal"
        if x in y:
            return "b"
        if y in x:
            return "a"
    return None


def merge(parts: list[tuple[str, dict]], source_id: str, source_type: str) -> dict:
    """Several per-file results for ONE vendor -> one result, decided in code.
    A field stated by one file is taken; stated alike by several, kept (the fuller wording
    of the same text wins); stated DIFFERENTLY, it is set to null and a conflict names the
    files, so a person decides. The prompt alone did not do this: asked to flag a cost that
    differed between an email and an order form, the model silently picked one."""
    fields = record_fields()
    record, conflicts, proposed = {}, [], []
    for name in fields:
        stated = [(file, r["record"][name]) for file, r in parts if r["record"][name] is not None]
        value, disagree = None, False
        for file, v in stated:
            if value is None:
                value = v
                continue
            verdict = _same(value, v)
            if verdict is None:
                disagree = True
                break
            if verdict == "b":
                value = v
        if disagree:
            listing = "; ".join(f"{file}: {v!r}" for file, v in stated)
            conflicts.append(f"{name}: the documents disagree ({listing}); left empty for a person to decide")
            value = None
        record[name] = value
    for file, r in parts:
        conflicts += [f"{file}: {c}" for c in r["conflicts"]]
        proposed += r["follow_up_questions"]
    missing = [f for f in required_fields() if record[f] is None]
    result = {"source_id": source_id, "source_type": source_type, "record": record,
              "missing_required_fields": missing, "conflicts": conflicts,
              "follow_up_questions": _questions(proposed, missing)}
    _validate(result)
    return result


def extract_many(documents: list[tuple[str, str, str]], source_id: str,
                 converse: Callable[..., dict] = llm.converse) -> dict:
    """[(file name, text, source type)] for ONE vendor -> one merged result. One model call
    per file (each file is a source, §10), then `merge` in code."""
    if not documents:
        raise ValueError("no documents")
    if len(documents) == 1:
        name, text, stype = documents[0]
        return extract(text, source_id, stype, converse=converse)
    parts = [(name, extract(text, f"{source_id} [{name}]", stype, converse=converse))
             for name, text, stype in documents]
    types = {stype for _, _, stype in documents}
    return merge(parts, source_id, types.pop() if len(types) == 1 else "formal_document")


def extract(document: str, source_id: str, source_type: str,
            converse: Callable[..., dict] = llm.converse) -> dict:
    """One source -> a schema-valid VendorExtractionResult. Raises VendorExtractionError
    if the model's output cannot be made valid (one call, no retry)."""
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of {SOURCE_TYPES}")
    response = converse(
        messages=[{"role": "user", "content": [{"text": f"Source ({source_type}):\n\n{document}"}]}],
        system=RULES, tool_config=tool_config(), max_tokens=2000, temperature=0.0)
    payload = _tool_input(response)

    conflicts = [str(c) for c in payload.get("conflicts") or [] if str(c).strip()]
    record = _clean_record(payload.get("record") or {}, document, conflicts)
    missing = [f for f in required_fields() if record[f] is None]
    result = {"source_id": source_id, "source_type": source_type, "record": record,
              "missing_required_fields": missing, "conflicts": conflicts,
              "follow_up_questions": _questions(payload.get("follow_up_questions"), missing)}

    _validate(result)
    return copy.deepcopy(result)
