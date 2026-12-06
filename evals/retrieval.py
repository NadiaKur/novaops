"""Retrieval expectations (§14, "deterministic checks first"): run each golden
`retrieval_expectations` query through the tool server's `search_documents`, exactly
as the agent would, and measure what came back. No chat model is involved; the only
model call is the server's query embedding.

    python -m evals.retrieval

Per case:
  doc_recall      share of expected_documents among the returned passages' paths
  any_doc_hit     at least one expected document came back
  section_hits    which expected_sections appear among the returned section titles

The search runs as Sara Ben-David (E004, UG_HR): HR is entitled to the employment
collection that WF_ONBOARD_001 expects (Maya's offer letter). Permissions are decided
inside the search (retrieval.visible_to), so a caller without access would get a lower
recall by design, not by a bug. One Langfuse trace per run carries the scores.
Writes evals/results/retrieval.json.
"""

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from langfuse import get_client

import config
from agent.tools import ToolProvider
from evals import scores

RESULTS = Path(__file__).resolve().parent / "results"
CALLER = "E004"
# A case passes when at least half of its expected documents are retrieved and at least
# one expected section title appears. The golden lists are deliberately broad (up to five
# documents for one short query), so full recall in one search is not expected.
MIN_RECALL = 0.5


def _norm(path: str) -> str:
    return path.replace("\\", "/").split("documents/", 1)[-1]


def evaluate(case: dict, hits: list[dict]) -> dict:
    paths = {_norm(h.get("path", "")) for h in hits}
    sections = [(h.get("section") or "").lower() for h in hits]
    expected = [_norm(p) for p in case.get("expected_documents") or []]
    found = [p for p in expected if p in paths]
    section_hits = [s for s in case.get("expected_sections") or []
                    if any(s.lower() in sec for sec in sections)]
    recall = len(found) / len(expected) if expected else 1.0
    return {"case_id": case["case_id"], "query": case["query"],
            "doc_recall": round(recall, 2), "found": found,
            "missed": [p for p in expected if p not in paths],
            "section_hits": section_hits,
            "returned": [f"{_norm(h.get('path', ''))}#{h.get('section', '')}" for h in hits],
            "passed": recall >= MIN_RECALL and bool(section_hits)}


async def main() -> int:
    golden = json.loads(config.GOLDEN_PATH.read_text(encoding="utf-8"))
    provider = ToolProvider()
    if not await provider.healthy():
        print(f"The tool server is not running at {provider.url}. Start it: python -m server.server")
        return 2
    lf, rows = get_client(), []
    with lf.start_as_current_observation(as_type="span", name="retrieval-eval") as root:
        for case in golden["retrieval_expectations"]:
            out = await provider.call("search_documents", {"query": case["query"]}, CALLER)
            row = evaluate(case, out.get("results") or [])
            rows.append(row)
            print(f"  {'PASS' if row['passed'] else 'FAIL'}  {row['case_id']:<15} recall={row['doc_recall']:.2f}  "
                  f"sections={row['section_hits'] or '-'}")
            for miss in row["missed"]:
                print(f"           missed: {miss}")
        trace_id = lf.get_current_trace_id()
        root.update(input=[c["query"] for c in golden["retrieval_expectations"]], output=rows)
    for row in rows:
        scores.score(trace_id, f"retrieval_{row['case_id']}", row["passed"],
                     f"recall={row['doc_recall']} sections={row['section_hits']}")
    mean = sum(r["doc_recall"] for r in rows) / len(rows)
    lf.create_score(name="retrieval_mean_doc_recall", value=round(mean, 3), trace_id=trace_id,
                    data_type="NUMERIC")
    scores.flush()
    passed = sum(r["passed"] for r in rows)
    print(f"\n=> {passed}/{len(rows)} cases pass, mean document recall {mean:.2f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps({
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "caller": CALLER,
        "min_recall": MIN_RECALL, "mean_doc_recall": round(mean, 3), "passed": passed,
        "total": len(rows), "cases": rows}, indent=1), encoding="utf-8")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
