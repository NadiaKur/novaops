"""Renewal against the real model, as §11 "Done when" and §13 describe it: one trace per
provider reply, every stage in its OWN PROCESS (`python -m renewal ...`), so the run is
destroyed and resumed from the checkpointer between every stage. Then every input is replayed
a second time on the same database and nothing may be written twice.

    python -m evals.renewal                     # the measured set: R-I-01..03 (approved, conditional, ambiguous)
    python -m evals.renewal --extra             # also the rejected and over-ceiling replies (not in the set)
    python -m evals.renewal --fill-submission   # write the R-I trace ids into SUBMISSION.md

Each case reseeds the database first (§13: the three cases share RR-WEBEX-2026). The checks
read persisted records only (§11 "Persisted records ... are the test oracle") and are written
to Langfuse as scores on the case's trace. Writes evals/results/renewal.json.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

import config
from evals import scores
from renewal import store

RESULTS = Path(__file__).resolve().parent / "results"
EVENTS = ("IA-WEBEX-APPROVE-001", "FC-WEBEX-CLEAR-001", "SR-WEBEX-REVIEW-001")
EXTRA = [{"id": "R-X-REJECTED", "fixture_id": "webex_renewal_rejected"},
         {"id": "R-X-OVER-CEILING", "fixture_id": "webex_renewal_over_ceiling"}]


def cli(*args: str) -> dict | list:
    """One stage = one process."""
    env = {**os.environ, "PYTHONUTF8": "1"}
    out = subprocess.run([sys.executable, "-m", "renewal", *args], capture_output=True, text=True,
                         env=env, cwd=config.ROOT, encoding="utf-8")
    if out.returncode != 0:
        raise RuntimeError(f"renewal {' '.join(args)} failed:\n{out.stderr[-2000:]}")
    text = out.stdout
    if args[0] == "reset":
        return {}
    return json.loads(text[text.index("{") if text.lstrip().startswith("{") else text.index("["):])


def snap() -> dict:
    return store.snapshot(config.DB_PATH)


def stages(fixture: str) -> dict:
    """The full story once. Returns what was observed between the stages."""
    seen = {}
    cli("schedule", "--as-of", "2026-07-01")
    s = snap()
    seen["after_schedule"] = {"providers": len([o for o in s["outbox"] if o["kind"] == "provider_request"]),
                              "decision_requests": [o["recipient_id"] for o in s["outbox"] if o["kind"] == "decision_request"]}
    for e in EVENTS:
        cli("event", e)
        s = snap()
        seen.setdefault("provider_after_event", []).append(
            len([o for o in s["outbox"] if o["kind"] == "provider_request"]))
    seen["reply"] = cli("reply", "--fixture", fixture)
    seen["after_reply"] = snap()
    cli("schedule", "--as-of", "2026-07-10")
    seen["seat_limit_07_10"] = snap()["subscription"]["seat_limit"]
    cli("schedule", "--as-of", "2026-07-21")
    seen["after_effective"] = snap()
    return seen


def counts(s: dict) -> dict:
    return {"outbox": len(s["outbox"]), "events": len(s["events"]), "replies": len(s["replies"]),
            "agreements": len(s["agreements"]), "audit": len(s["audit"]), "runs": len(s["runs"]),
            "seat_limit": s["subscription"]["seat_limit"], "annual_cost": s["subscription"]["annual_cost"]}


def checks(case: dict, seen: dict, replay: dict) -> list[tuple[str, bool, str]]:
    approved = case["fixture_id"] == "webex_renewal_approved"
    s1, s2 = seen["after_reply"], seen["after_effective"]
    webex = next(c for c in s2["cases"] if c["contract_id"] == "C001" and c["as_of"] == "2026-07-01")
    notes = [o for o in s2["outbox"] if o["kind"] == "user_notification"]
    c = [
        ("webex_urgent_overdue_not_expired", (webex["urgent"], webex["notice_overdue"], webex["expired"]) == (1, 1, 0),
         f"notice deadline {webex['notice_deadline']}"),
        ("recommendation_expand_not_authorization", webex["action"] == "expand",
         f"model {webex['model_action']} -> {webex['action']}"),
        ("supportdesk_owner_conflict_escalated",
         any(x["contract_id"] == "C020" and x["action"] == "escalate" for x in s2["cases"]), ""),
        ("one_decision_request_to_amir", seen["after_schedule"]["decision_requests"] == ["E006"],
         str(seen["after_schedule"]["decision_requests"])),
        ("supplier_request_only_after_approval_and_both_clearances",
         seen["after_schedule"]["providers"] == 0 and seen["provider_after_event"] == [0, 0, 1],
         str(seen["provider_after_event"])),
        ("seat_limit_40_after_reply", s1["subscription"]["seat_limit"] == 40 and s1["subscription"]["annual_cost"] == 18400,
         str(s1["subscription"])),
        ("seat_limit_40_on_07_10", seen["seat_limit_07_10"] == 40, ""),
        ("no_notification_before_07_21",
         not [o for o in s1["outbox"] if o["kind"] == "user_notification"], ""),
        ("active_seats_not_reset", s2["subscription"]["active_seats"] == 42, ""),
        ("replay_writes_nothing", replay["before"] == replay["after"],
         json.dumps(replay["before"]) + " vs " + json.dumps(replay["after"])),
    ]
    if approved:
        a = s2["agreements"][0] if s2["agreements"] else {}
        c += [
            ("reply_recorded_awaiting_effective",
             seen["reply"].get("outcome") == "recorded" and s1["agreements"]
             and s1["agreements"][0]["status"] == "confirmed_awaiting_effective", str(seen["reply"].get("reasons"))),
            ("applied_07_21_seat_50_cost_22000_term",
             (s2["subscription"]["seat_limit"], s2["subscription"]["annual_cost"], s2["contract"]["start_date"],
              s2["contract"]["end_date"]) == (50, 22000, "2026-07-21", "2027-07-20") and a.get("status") == "applied",
             str(s2["subscription"])),
            ("one_notification_per_blocked_requester_on_or_after_07_21",
             [n["recipient_id"] for n in notes] == ["E010"] and all(n["created_at"] >= "2026-07-21" for n in notes),
             str([(n["recipient_id"], n["created_at"]) for n in notes])),
            ("notification_no_pricing_no_access_claim",
             bool(notes) and all("USD" not in n["body"] and "22,000" not in n["body"]
                                 and "granted" not in n["body"].lower() for n in notes), ""),
        ]
    else:
        c += [
            ("non_final_reply_to_human_no_write",
             seen["reply"].get("outcome") == "human_review" and not s2["agreements"]
             and s2["subscription"]["seat_limit"] == 40 and not notes, str(seen["reply"].get("reasons"))),
            ("escalation_names_next_party",
             any(o["kind"] == "human_review" and "Next:" in o["body"] for o in s2["outbox"]), ""),
        ]
    return c


def run_case(case: dict) -> dict:
    print(f"\n{case['id']}  ({case['fixture_id']})")
    cli("reset")
    seen = stages(case["fixture_id"])
    before = counts(snap())
    # Replay everything a second time on the same database: same schedule, same events,
    # same reply, the effective-date run twice.
    cli("schedule", "--as-of", "2026-07-01")
    cli("event", *EVENTS)
    cli("reply", "--fixture", case["fixture_id"], "--run", "RR-WEBEX-2026")
    cli("schedule", "--as-of", "2026-07-21")
    cli("schedule", "--as-of", "2026-07-21")
    after = counts(snap())
    trace_id = seen["after_effective"]["runs"][0]["trace_id"]
    results = checks(case, seen, {"before": before, "after": after})
    for name, ok, comment in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {'' if ok else comment[:200]}")
        scores.score(trace_id, name, bool(ok), comment)
    return {"id": case["id"], "fixture_id": case["fixture_id"], "trace_id": trace_id,
            "outcome": seen["reply"].get("outcome"), "reasons": seen["reply"].get("reasons"),
            "extracted": seen["reply"].get("extracted"),
            "checks": {n: bool(ok) for n, ok, _ in results}, "counts_after_run": before, "counts_after_replay": after}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--extra", action="store_true")
    p.add_argument("--fill-submission", action="store_true")
    args = p.parse_args()
    data = yaml.safe_load(config.EVAL_INPUTS_PATH.read_text(encoding="utf-8"))
    wf = next(w for w in data["workflows"] if w["id"] == "renewal")
    cases = [{"id": i["id"], "fixture_id": i["fixture_id"]} for i in wf["inputs"]] + (EXTRA if args.extra else [])
    rows = [run_case(c) for c in cases]
    scores.flush()
    total = sum(len(r["checks"]) for r in rows)
    passed = sum(sum(r["checks"].values()) for r in rows)
    print(f"\n{passed}/{total} checks passed")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "renewal.json").write_text(json.dumps(
        {"ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "passed": passed, "total": total,
         "cases": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.fill_submission:
        from evals.submission import fill_submission
        n = fill_submission([{"item": r["id"], "turn": None, "trace_id": r["trace_id"]}
                             for r in rows if r["id"].startswith("R-I-")])
        print(f"SUBMISSION.md: {n} Renewal trace ids written")
    cli("reset")                         # leave the shared database as seeded
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
