"""Vendor extraction against the real model (Milestone 6, "done when"): the three
supplied sources produce 0 / 1 / 2 missing required fields.

    python -m evals.vendor
    python -m evals.vendor --runs 3

Per source, checked in code and written to Langfuse as scores on that source's trace:
  - the missing required fields are exactly the expected ones (not just the count);
  - the result validates against the supplied JSON Schema (the extractor already refuses
    otherwise; checked again here from the outside);
  - cost is the right integer and dates are the right ISO dates;
  - one follow-up question per missing field, and none for anything else;
  - no irrelevant detail (marketing, scheduling, anecdotes) anywhere in the record.
Writes evals/results/vendor.json.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import jsonschema

import config
from evals import scores
from vendor import extractor
from vendor.traced import SUPPLIED, extract_traced

RESULTS = Path(__file__).resolve().parent / "results"

EXPECTED = {
    "V-I-01": {"missing": [], "cost": 28800, "start": "2026-10-01", "end": "2027-09-30",
               "noise": ["lighthouse", "award", "lunch", "sentiment", "scorecard"]},
    "V-I-02": {"missing": ["payment_terms"], "cost": 18600, "start": "2026-11-15", "end": "2027-11-14",
               "noise": ["blue", "orange", "marathon", "tuesday", "demo", "colour"]},
    "V-I-03": {"missing": ["legal_name", "security_review_required"], "cost": 31200,
               "start": "2026-12-01", "end": "2027-11-30",
               "noise": ["berlin", "banner", "booth", "morning", "ten thousand", "10,000"]},
}


def check(sid: str, r: dict) -> dict[str, bool]:
    exp, rec = EXPECTED[sid], r["record"]
    text = json.dumps(rec, ensure_ascii=False).lower()
    validator = jsonschema.Draft202012Validator(extractor.schema(), format_checker=jsonschema.FormatChecker())
    return {
        f"missing required fields are exactly {exp['missing'] or 'none'}": r["missing_required_fields"] == exp["missing"],
        "validates against the supplied schema": validator.is_valid(r),
        f"annual cost is {exp['cost']} (integer USD)": rec["annual_cost_usd"] == exp["cost"],
        f"term is {exp['start']} .. {exp['end']}": (rec["contract_start_date"], rec["contract_end_date"]) == (exp["start"], exp["end"]),
        "one follow-up per missing field, none other":
            [q["field"] for q in r["follow_up_questions"]] == r["missing_required_fields"],
        "no irrelevant detail in the record": not any(n in text for n in exp["noise"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    rows, total, passed = [], 0, 0
    for run in range(1, args.runs + 1):
        for stem, (sid, stype) in SUPPLIED.items():
            doc = (config.VENDOR_DIR / "sources" / f"{stem}.md").read_text(encoding="utf-8")
            result, trace_id = extract_traced(doc, sid, stype, tags=["vendor-eval", f"run-{run}"])
            checks = check(sid, result)
            for label, ok in checks.items():
                scores.score(trace_id, "vendor_" + label.split(" ")[0] + "_" + scores.slug(label)[-20:], ok, label)
            failed = [k for k, ok in checks.items() if not ok]
            total += len(checks)
            passed += len(checks) - len(failed)
            print(f"  run {run} {sid}  {'PASS' if not failed else 'FAIL'}  missing={result['missing_required_fields']}  trace={trace_id}")
            for f in failed:
                print(f"           x {f}")
            rows.append({"run": run, "source_id": sid, "trace_id": trace_id, "checks": checks, "result": result})
    scores.flush()
    print(f"\n=> {passed}/{total} checks pass over {args.runs} run(s)")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "vendor.json").write_text(json.dumps({
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "runs": args.runs,
        "passed": passed, "total": total, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
