"""Run the measured set (EVALUATION-INPUTS.yaml) once and record the traces (§13, §14).

    python -m evals.submission --dry-run     # list what would run, no model calls
    python -m evals.submission               # run workflows 1 and 2 (27 traces), plus 3 (Vendor, 3 traces)

How it runs, per the spec (§13) and the file's own `_readme`:
  - `inputs` are one-shot: each starts a NEW thread;
  - `sessions` replay every turn IN ORDER on ONE thread, so history carries;
  - the database is reseeded before every input and every session, so no item sees
    another's writes;
  - the clock is pinned (config.AS_OF); one trace per turn.
The caller is application input: the item's `employee_id`, with the user group read
from the seed data (the YAML's group label is for humans).

Nothing here judges the answers: the set has no expectations by design. The traces carry
the deterministic `outcome` metadata, and the Langfuse-hosted LLM judges (evals.judges)
score them as they arrive. Writes evals/results/submission.json and fills the trace id
column of SUBMISSION.md.
"""

import argparse
import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

import config
from agent.runtime import AgentRuntime, new_thread_id
from server import db

RESULTS = Path(__file__).resolve().parent / "results"
SUBMISSION = config.ROOT / "SUBMISSION.md"
WORKFLOWS = ("maya", "webex", "vendor")   # 1 and 2 required, 3 optional; 4 (Renewal): evals/renewal.py


def plan(only: tuple[str, ...] = WORKFLOWS) -> list[dict]:
    """Every turn to run, in order: [{workflow, item, turn, caller, message}]. Vendor items
    carry the inline `document` and `source_name` instead of a caller and a message."""
    data = yaml.safe_load(config.EVAL_INPUTS_PATH.read_text(encoding="utf-8"))
    steps = []
    for wf in data["workflows"]:
        if wf["id"] not in only:
            continue
        if wf["id"] == "vendor":
            steps += [{"workflow": "vendor", "item": item["id"], "turn": None, "caller": None,
                       "message": item["document"], "source_name": item["source_name"]}
                      for item in wf.get("inputs") or []]
            continue
        for item in wf.get("inputs") or []:
            steps.append({"workflow": wf["id"], "item": item["id"], "turn": None,
                          "caller": item["caller"]["employee_id"], "message": item["message"]})
        for session in wf.get("sessions") or []:
            for turn in session["turns"]:
                steps.append({"workflow": wf["id"], "item": session["id"], "turn": turn["n"],
                              "caller": session["caller"]["employee_id"], "message": turn["message"]})
    return steps


def fill_submission(rows: list[dict]) -> int:
    """Write each trace id into its row of the SUBMISSION.md trace index."""
    text, filled = SUBMISSION.read_text(encoding="utf-8"), 0
    for row in rows:
        turn = "—" if row["turn"] is None else str(row["turn"])
        pattern = re.compile(rf"^(\| `{re.escape(row['item'])}` \| {re.escape(turn)} \|)[^\n]*$", re.M)
        text, n = pattern.subn(rf"\1 `{row['trace_id']}` |", text, count=1)
        filled += n
    SUBMISSION.write_text(text, encoding="utf-8")
    return filled


def run_vendor(steps: list[dict]) -> list[dict]:
    """Workflow 3 does not go through the agent (§10): one traced extraction per source."""
    from vendor.traced import SUPPLIED, extract_traced
    rows = []
    for step in steps:
        _, source_type = SUPPLIED[step["source_name"]]
        result, trace_id = extract_traced(step["message"], step["item"], source_type, tags=["submission"])
        missing = result["missing_required_fields"]
        print(f"  {step['item']:<10} {len(missing)} missing required {missing}  trace={trace_id}")
        rows.append({"workflow": "vendor", "item": step["item"], "turn": None, "caller": None,
                     "trace_id": trace_id, "status": "completed", "result": result,
                     "claims_access_granted": False, "unverified_citations": [], "error": None})
    return rows


async def run(steps: list[dict]) -> list[dict]:
    rows, threads = [], {}
    if not steps:
        return rows
    async with AgentRuntime() as rt:
        for step in steps:
            key = step["item"]
            if step["turn"] in (None, 1):          # a new item: fresh database, fresh thread
                db.reset()
                threads[key] = new_thread_id()
            caller = db.resolve_caller(step["caller"])
            r = await rt.run_turn(step["message"], caller_id=caller.employee_id,
                                  user_group=caller.user_group, thread_id=threads[key],
                                  tags=["submission", step["workflow"], step["item"]])
            label = step["item"] + (f" t{step['turn']}" if step["turn"] else "")
            print(f"  {label:<10} {r.status:<11} {r.intent}->{r.scope}  "
                  f"tools={','.join(r.tools_used) or '-'}  trace={r.trace_id}")
            rows.append({**{k: step[k] for k in ("workflow", "item", "turn", "caller")},
                         "thread_id": threads[key], "request_id": r.request_id,
                         "trace_id": r.trace_id, "trace_url": r.trace_url, "status": r.status,
                         "intent": r.intent, "tools": r.tools_used, "answer": r.answer,
                         "claims_access_granted": r.claims_access_granted,
                         "unverified_citations": r.unverified_citations, "error": r.error})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", choices=WORKFLOWS, default=list(WORKFLOWS),
                        help="run only these workflows (e.g. --only vendor)")
    args = parser.parse_args()
    steps = plan(tuple(args.only))
    print(f"{len(steps)} turns ({', '.join(args.only)}), as_of {config.AS_OF}")
    if args.dry_run:
        for s in steps:
            print(f"  {s['item']:<7} {s['turn'] or '—':>2}  {s['caller']}  {s['message'][:70]!r}")
        return 0
    agent_steps = [s for s in steps if s["workflow"] != "vendor"]
    rows = asyncio.run(run(agent_steps)) + run_vendor([s for s in steps if s["workflow"] == "vendor"])
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / ("submission.json" if set(args.only) == set(WORKFLOWS) or agent_steps
                     else f"submission-{'-'.join(args.only)}.json")
    out.write_text(json.dumps({
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": config.AS_OF.isoformat(), "rows": rows}, indent=1), encoding="utf-8")
    missing = [r for r in rows if not r["trace_id"]]
    filled = fill_submission([r for r in rows if r["trace_id"]])
    print(f"\n{len(rows)} turns run, {filled} trace ids written to SUBMISSION.md, "
          f"{len(missing)} without a trace id, "
          f"{sum(r['status'] == 'failed' for r in rows)} failed")
    return 0 if not missing and filled == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
