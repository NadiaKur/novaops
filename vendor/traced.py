"""The vendor extractor with Langfuse tracing (Lesson 11): one trace per extraction, a root
span carrying the outcome as metadata and one generation per model call (tokens,
latency). Kept apart from extractor.py so the extractor itself stays a plain function.
"""

from langfuse import get_client, propagate_attributes

import config
import llm
from vendor.extractor import VendorExtractionError, extract, extract_many

# The supplied sources: file stem -> (EVALUATION-INPUTS id, source type).
SUPPLIED = {
    "formal_vendor_intake": ("V-I-01", "formal_document"),
    "procurement_email_chain": ("V-I-02", "email_chain"),
    "discovery_call_transcript": ("V-I-03", "call_transcript"),
}


def _traced(run, source_id: str, source_type: str, inputs: dict, tags: list[str] | None):
    lf = get_client()

    def converse(**kwargs):
        with lf.start_as_current_observation(
                as_type="generation", name="submit_vendor_record", model=config.MODEL_ID,
                input=kwargs["messages"]) as gen:
            response = llm.converse(**kwargs)
            usage = response.get("usage") or {}
            gen.update(output=response["output"]["message"]["content"],
                       usage_details={"input": usage.get("inputTokens", 0),
                                      "output": usage.get("outputTokens", 0)})
            return response

    with propagate_attributes(trace_name="novaops vendor", tags=["novaops", "vendor", *(tags or [])],
                              metadata={"source_id": source_id[:200], "source_type": source_type,
                                        "as_of": config.AS_OF.isoformat()}):
        with lf.start_as_current_observation(as_type="span", name="vendor_extraction",
                                             input={"source_id": source_id, "source_type": source_type,
                                                    **inputs}) as root:
            trace_id = lf.get_current_trace_id()
            try:
                result = run(converse)
            except VendorExtractionError as exc:
                root.update(output={"error": str(exc)}, level="ERROR")
                lf.flush()
                raise
            root.update(output=result, metadata={
                "missing_required_count": str(len(result["missing_required_fields"])),
                "missing_required_fields": ",".join(result["missing_required_fields"]) or "none",
                "conflicts": str(len(result["conflicts"]))})
    lf.flush()
    return result, trace_id


def extract_traced(document: str, source_id: str, source_type: str,
                   tags: list[str] | None = None) -> tuple[dict, str | None]:
    """One source -> (result, trace_id). A failed validation is traced at ERROR and re-raised."""
    return _traced(lambda converse: extract(document, source_id, source_type, converse=converse),
                   source_id, source_type, {"document": document}, [source_id, *(tags or [])])


def extract_many_traced(documents: list[tuple[str, str, str]], source_id: str,
                        tags: list[str] | None = None) -> tuple[dict, str | None]:
    """Several files for one vendor -> (merged result, trace_id): one trace, one generation
    per file, the merge decided in code (extractor.merge)."""
    types = sorted({t for _, _, t in documents})
    return _traced(lambda converse: extract_many(documents, source_id, converse=converse),
                   source_id, "+".join(types),
                   {"documents": [{"file": n, "source_type": t, "text": x} for n, x, t in documents]},
                   ["attachments", *(tags or [])])
