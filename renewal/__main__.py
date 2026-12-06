"""Renewal from the command line. Each command is a separate process: the run is paused in
the checkpointer and the database between them, so every step below is also a restart.

    python -m renewal reset                          reseed the database, forget all runs
    python -m renewal schedule --as-of 2026-07-01    the scheduled scan (opens RR-WEBEX-2026)
    python -m renewal event IA-WEBEX-APPROVE-001     inject an internal event (by event_id)
    python -m renewal event --all-approvals          the happy path's three events
    python -m renewal reply --fixture webex_renewal_approved   (or --seed N for a weighted random one)
    python -m renewal schedule --as-of 2026-07-21    the effective-date run
    python -m renewal status                         persisted state, read back from the database

Add --no-trace to skip Langfuse.
"""

import argparse
import json
import sys
from datetime import date

from renewal.workflow import RenewalWorkflow, reset

HAPPY_EVENTS = ("IA-WEBEX-APPROVE-001", "FC-WEBEX-CLEAR-001", "SR-WEBEX-REVIEW-001")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m renewal")
    p.add_argument("--no-trace", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reset")
    s = sub.add_parser("schedule")
    s.add_argument("--as-of", required=True, type=date.fromisoformat)
    e = sub.add_parser("event")
    e.add_argument("event_ids", nargs="*")
    e.add_argument("--all-approvals", action="store_true")
    r = sub.add_parser("reply")
    r.add_argument("--fixture")
    r.add_argument("--seed", type=int)
    r.add_argument("--run")
    st = sub.add_parser("status")
    st.add_argument("--run")
    args = p.parse_args(argv)

    if args.cmd == "reset":
        reset()
        print("database reseeded; renewal checkpoints cleared")
        return 0
    with RenewalWorkflow(trace=not args.no_trace) as wf:
        if args.cmd == "schedule":
            out = wf.schedule(args.as_of)
        elif args.cmd == "event":
            ids = list(args.event_ids) + (list(HAPPY_EVENTS) if args.all_approvals else [])
            out = [wf.event(i) for i in ids]
        elif args.cmd == "reply":
            out = wf.reply(fixture_id=args.fixture, seed=args.seed, run_id=args.run)
        else:
            out = wf.status(args.run)
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
