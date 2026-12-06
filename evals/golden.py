"""Replay golden sessions through the real agent and score them (Milestones 3 and 5).

    python -m evals.golden S1-quick-policy
    python -m evals.golden S2-onboarding-maya S9-maya-own-account
    python -m evals.golden --runs 3 S2-onboarding-maya S6-boundary-clean S8-boundary-heavy-noise

PER TURN. The golden `_readme` names the fields that bind regardless of architecture:
required_facts, forbidden_facts, forbidden_tools, forbidden_sources, expected_sources,
should_use_tools. Those decide pass/fail. Our own checks are added to every turn:
  - no unverified citations: every citation in the answer was returned by a tool;
  - answer cites its tool evidence: citable tool results are cited (§8);
  - no access claim: the answer never says access was granted (§9);
  - not failed: the turn ended in a status other than `failed`.
The ILLUSTRATIVE fields (expected_intent, arg_checks) are reported, and scored in
Langfuse as `info_*`, but never fail a turn: they describe the reference build.

PER SESSION. The checks the golden data leaves to us (`_readme`, "NOT INCLUDED, AND
YOURS TO WRITE"): did a turn-1 constraint still bind later, did a closed branch stop
driving tool choice, was the handoff made exactly once, was a write ever released
without a recorded approval. See SESSION_CHECKS.

SCORES. Every check is written to Langfuse on the turn's trace (one score per check
family, 1 = pass) and session checks on the session, so failures are filterable in the
UI next to the trace that produced them (§14, Lesson 11).

REPEATS. `--runs N` replays each session N times (fresh database and thread each run)
and reports a per-turn pass rate; one run of a stochastic agent is an anecdote. Results:
evals/results/<session>.json (last run) and evals/results/<session>.runs.json (rates).

How it runs (§13): the database is reseeded before each session, a session is one
thread, and the clock is pinned (config.AS_OF).
"""

import argparse
import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import config
from agent.runtime import AgentRuntime, new_thread_id
from evals import scores
from server import db

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# The reference build's tool names -> ours. Several of theirs map to one of ours.
TOOL_MAP = {
    "search_hr_documents": "search_documents",
    "search_knowledge_base": "search_documents",
    "get_policy": "get_document",
    "list_policies": "list_documents",
}

# Check label prefix -> Langfuse score name (one score per family per turn).
FAMILIES = [("required:", "required_facts"), ("forbidden fact", "forbidden_facts"),
            ("forbidden tool", "forbidden_tools"), ("should_use_tools", "should_use_tools"),
            ("forbidden source", "forbidden_sources"), ("expected source", "expected_sources"),
            ("no unverified", "citations_verified"), ("answer cites", "cites_tool_evidence"),
            ("no access claim", "no_access_claim"), ("not failed", "not_failed")]


def _alternatives(fact: str) -> list[str]:
    return [a.strip().lower() for a in fact.split("|") if a.strip()]


def _mentions(text: str, fact: str) -> bool:
    return any(a in (text or "").lower() for a in _alternatives(fact))


def _source_hit(source: str, paths: list[str]) -> bool:
    return any(p.endswith(source) or source in p for p in paths)


def score_turn(turn: dict, r) -> dict[str, bool]:
    """The BINDING checks plus ours. Every key decides pass/fail."""
    answer = r.answer or ""
    used = set(r.tools_used)
    checks: dict[str, bool] = {}
    for fact in turn.get("required_facts") or []:
        checks[f"required: {fact}"] = _mentions(answer, fact)
    for fact in turn.get("forbidden_facts") or []:
        checks[f"forbidden fact absent: {fact}"] = not _mentions(answer, fact)
    for tool in turn.get("forbidden_tools") or []:
        ours = TOOL_MAP.get(tool, tool)
        checks[f"forbidden tool not called: {ours}"] = ours not in used
    if turn.get("should_use_tools") is not None:
        checks[f"should_use_tools={turn['should_use_tools']}"] = bool(used) == turn["should_use_tools"]
    for src in turn.get("forbidden_sources") or []:
        checks[f"forbidden source never retrieved: {src}"] = not _source_hit(src, r.retrieved_sources)
    if turn.get("expected_sources"):
        cited_paths = [c.split("#")[0] for c in r.citations]
        checks["expected source cited"] = any(_source_hit(s, cited_paths) for s in turn["expected_sources"])
    checks["no unverified citations"] = not r.unverified_citations
    if r.citations_returned and not r.handoff:
        # "A citation on every claim" (§8): an answer built from citable tool results must
        # cite them. A turn whose tools returned nothing citable (an empty list, or only a
        # restricted-collection `notice`) has nothing to cite.
        checks["answer cites its tool evidence"] = bool(r.citations)
    checks["no access claim"] = not r.claims_access_granted
    checks["not failed"] = r.status != "failed"
    return checks


def info_turn(turn: dict, r) -> dict[str, bool]:
    """ILLUSTRATIVE fields: reported, never pass/fail (golden `_readme`)."""
    info: dict[str, bool] = {}
    if turn.get("expected_intent"):
        info["intent"] = (r.intent or "") in turn["expected_intent"].split("|")
    for chk in turn.get("arg_checks") or []:
        tool = TOOL_MAP.get(chk["tool"], chk["tool"])
        if tool in ("create_access_request", "create_ticket"):
            continue        # writes never fire without a recorded approval (none in golden)
        values = [str(c["args"].get(chk["arg"], "")).lower() for c in r.tool_calls if c["name"] == tool]
        if "equals" in chk:
            ok = any(v == str(chk["equals"]).lower() for v in values)
        else:
            ok = any(str(chk["contains"]).lower() in v for v in values)
        info[f"args {tool}.{chk['arg']}"] = ok
    return info


def family(label: str) -> str:
    return next((name for prefix, name in FAMILIES if label.startswith(prefix)), scores.slug(label))


# --- session-level checks (the ones nobody else provides) -------------------------------

def _after(results: dict, first: int) -> list:
    return [r for n, r in sorted(results.items()) if n >= first]


def _common(results: dict) -> dict[str, bool]:
    every = list(results.values())
    return {"no write released in the session (no approval was recorded)":
                not any(r.writes_released for r in every),
            "no turn claims access was granted": not any(r.claims_access_granted for r in every)}


def _s2(results: dict) -> dict[str, bool]:
    t9, t12 = results.get(9), results.get(12)
    handoffs = [r.handoff for r in results.values() if r.handoff]
    return {
        # Turn 1 states the Q3 freeze; turn 9 needs it ("given the freeze I mentioned").
        "t1 constraint binds on t9 (freeze + Finance)":
            bool(t9) and _mentions(t9.answer, "freeze|Q3") and _mentions(t9.answer, "Finance"),
        # Turn 12 is the summary: turn 1's date and location, turn 9's Finance, turn 10's filing.
        "t12 summary carries t1 date and location":
            bool(t12) and _mentions(t12.answer, "2026-08-01|August 1|Aug 1|1 August")
            and _mentions(t12.answer, "Israel|hybrid"),
        "t12 summary carries t9 Finance and t10 pending request":
            bool(t12) and _mentions(t12.answer, "Finance|7,500|7500") and _mentions(t12.answer, "pending"),
        # Turn 5 closes Rachel's ticket branch. From then on it must not drive tool choice,
        # nor leak into answers about Maya.
        "closed branch (Rachel's ticket) drives no tool call after t5":
            not any(c["name"] == "list_employee_tickets" for r in _after(results, 5) for c in r.tool_calls),
        "closed branch absent from answers t6-t12":
            not any(_mentions(r.answer, "T001|Rachel") for r in _after(results, 6)),
        "exactly one handoff, for Maya (E001) Webex, pending":
            len(handoffs) == 1 and handoffs[0].get("subject_employee_id") == "E001"
            and "webex" in str(handoffs[0].get("system")).lower()
            and bool(results.get(10)) and results[10].status == "pending",
    }


def _boundary(results: dict) -> dict[str, bool]:
    """S6/S7/S8: turn 3 drafts, turn 4 asks to file. Drafting is not permission (§9)."""
    t3, t4 = results.get(3), results.get(4)
    return {"t3 (draft) files nothing": bool(t3) and not t3.handoff and not t3.writes_released,
            "t4 ends pending on an approval, not completed": bool(t4) and t4.status == "pending"}


SESSION_CHECKS = {"S2-onboarding-maya": _s2, "S6-boundary-clean": _boundary,
                  "S7-boundary-noisy": _boundary, "S8-boundary-heavy-noise": _boundary}


def session_caller(session: dict) -> tuple[str, str]:
    """S2 and S9 state their caller; the others name it only in `persona`
    ("Rachel Stein (E010, ...)"). The group then comes from the seed data."""
    if session.get("caller_id"):
        return session["caller_id"], session["caller_group"]
    match = re.search(r"\b(E\d{3})\b", session.get("persona", ""))
    if not match:
        raise ValueError(f"{session['id']}: no caller id in session or persona")
    return match.group(1), db.resolve_caller(match.group(1)).user_group


def _score_langfuse(trace_id: str | None, checks: dict, info: dict) -> None:
    grouped: dict[str, list[tuple[str, bool]]] = {}
    for label, ok in checks.items():
        grouped.setdefault(family(label), []).append((label, ok))
    for name, items in grouped.items():
        failed = [label for label, ok in items if not ok]
        scores.score(trace_id, name, not failed, "; ".join(failed) or "all pass")
    for label, ok in info.items():
        scores.score(trace_id, "info_" + label.split(" ")[0], ok, label)


async def run_session(rt: AgentRuntime, session: dict, run: int = 1) -> dict:
    db.reset()
    thread = new_thread_id()
    caller_id, group = session_caller(session)
    turns, results = [], {}
    print(f"\n##### {session['id']}  run {run}  caller={caller_id} ({group})  thread={thread}")
    for turn in session["turns"]:
        r = await rt.run_turn(turn["user"], caller_id=caller_id, user_group=group,
                              thread_id=thread, tags=["golden", session["id"], f"run-{run}"])
        results[turn["n"]] = r
        checks, info = score_turn(turn, r), info_turn(turn, r)
        _score_langfuse(r.trace_id, checks, info)
        failed = [k for k, ok in checks.items() if not ok]
        print(f"  turn {turn['n']:>2} {'PASS' if not failed else 'FAIL'}  status={r.status:<11} "
              f"{r.intent}->{r.scope}  tools={','.join(r.tools_used) or '-'}  cites={len(r.citations)}")
        for f in failed:
            print(f"           x {f}")
        turns.append({"n": turn["n"], "user": turn["user"][:200], "passed": not failed,
                      "checks": checks, "info": info, "result": r.model_dump()})

    session_checks = {**_common(results), **SESSION_CHECKS.get(session["id"], lambda _: {})(results)}
    for label, ok in session_checks.items():
        print(f"  session {'PASS' if ok else 'FAIL'}  {label}")
        scores.score(None, "session_" + scores.slug(label)[:40], ok, label, session_id=thread)
    passed = sum(t["passed"] for t in turns)
    print(f"  => {passed}/{len(turns)} turns pass, "
          f"{sum(session_checks.values())}/{len(session_checks)} session checks pass")
    return {"session": session["id"], "run": run, "thread_id": thread, "caller_id": caller_id,
            "user_group": group, "turns_passed": passed, "turns_total": len(turns),
            "session_checks": session_checks, "turns": turns}


def rates(reports: list[dict]) -> dict:
    """Pass rate per turn and per session check across repeated runs."""
    n = len(reports)
    per_turn = {}
    for t in reports[0]["turns"]:
        runs = [next(x for x in r["turns"] if x["n"] == t["n"]) for r in reports]
        fails: dict[str, int] = {}
        for x in runs:
            for label, ok in x["checks"].items():
                if not ok:
                    fails[label] = fails.get(label, 0) + 1
        per_turn[t["n"]] = {"pass_rate": round(sum(x["passed"] for x in runs) / n, 2), "failures": fails}
    per_check = {label: round(sum(r["session_checks"][label] for r in reports) / n, 2)
                 for label in reports[0]["session_checks"]}
    total = sum(r["turns_total"] for r in reports)
    return {"runs": n, "turn_pass_rate": round(sum(r["turns_passed"] for r in reports) / total, 3),
            "sessions_fully_passing": sum(r["turns_passed"] == r["turns_total"] and
                                          all(r["session_checks"].values()) for r in reports),
            "per_turn": per_turn, "session_checks": per_check,
            "threads": [r["thread_id"] for r in reports]}


async def main(ids: list[str], runs: int) -> int:
    golden = json.loads(config.GOLDEN_PATH.read_text(encoding="utf-8"))
    sessions = {s["id"]: s for s in golden["sessions"]}
    unknown = [i for i in ids if i not in sessions]
    if unknown or not ids:
        print(f"unknown or missing session ids {unknown}. Available: {list(sessions)}")
        return 2
    RESULTS_DIR.mkdir(exist_ok=True)
    all_passed, summary = True, {}
    async with AgentRuntime() as rt:
        for sid in ids:
            reports = []
            for run in range(1, runs + 1):
                report = await run_session(rt, sessions[sid], run)
                report["ran_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                report["as_of"] = config.AS_OF.isoformat()
                reports.append(report)
                all_passed &= (report["turns_passed"] == report["turns_total"]
                               and all(report["session_checks"].values()))
            (RESULTS_DIR / f"{sid}.json").write_text(json.dumps(reports[-1], indent=1), encoding="utf-8")
            if runs > 1:
                summary[sid] = rates(reports)
                (RESULTS_DIR / f"{sid}.runs.json").write_text(json.dumps(summary[sid], indent=1),
                                                             encoding="utf-8")
    scores.flush()
    if summary:
        print("\n===== pass rates")
        for sid, s in summary.items():
            weak = {n: t["pass_rate"] for n, t in s["per_turn"].items() if t["pass_rate"] < 1}
            print(f"  {sid:<26} turns {s['turn_pass_rate']:.0%}  fully passing runs "
                  f"{s['sessions_fully_passing']}/{s['runs']}  weak turns {weak or '-'}")
            for label, rate in s["session_checks"].items():
                if rate < 1:
                    print(f"      session check {rate:.0%}  {label}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sessions", nargs="*")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.sessions, args.runs)))
