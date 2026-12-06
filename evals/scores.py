"""Deterministic check results, written to Langfuse as scores on the trace they judged
(§14: "deterministic checks first", Lesson 11). A score is BOOLEAN-like: 1 = pass,
0 = fail, with the check's label as the comment, so a failing trace can be found from
the Langfuse score filter and opened straight to the turn that failed.

Score names are stable slugs ("required_facts", "no_access_claim", ...), so the same
check across runs and sessions aggregates in the Langfuse dashboard.
"""

import re

from langfuse import get_client


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:60] or "check"


def score(trace_id: str | None, name: str, ok: bool, comment: str = "",
          session_id: str | None = None) -> None:
    """One pass/fail score on a trace (or, with no trace, on a session)."""
    if not trace_id and not session_id:
        return
    try:
        get_client().create_score(name=slug(name), value=1.0 if ok else 0.0, data_type="BOOLEAN",
                                  trace_id=trace_id, session_id=None if trace_id else session_id,
                                  comment=comment[:500] or None)
    except Exception as exc:          # scoring must never break an eval run
        print(f"  (langfuse score {name!r} not written: {exc})")


def flush() -> None:
    try:
        get_client().flush()
    except Exception:
        pass
