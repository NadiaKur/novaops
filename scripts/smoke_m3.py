"""Milestone 3 "done when": Maya returns a typed, cited result and hands actions off.

End to end, against the real model and the running tool server:
  1. a starter checklist for Maya Cohen comes back as a typed OnboardingChecklist whose
     status is `blocked`, with the Webex item blocked for a stated reason, and every
     item carries a citation a tool actually returned (§6.5, §8);
  2. "go ahead and file it" becomes a typed handoff in `pending_approval`; nothing is
     written and no write tool is released (Maya never files);
  3. asking again on the same thread returns the SAME handoff (idempotency, §6.6), and
     so does asking after a runtime restart (the handoff lives in the checkpoint);
  4. a handoff for someone nobody looked up is refused (needs_human), not invented.

Run with the tool server up:   python -m scripts.smoke_m3
"""

import asyncio
import sys

from agent.policy import WRITE_TOOLS
from agent.runtime import AgentRuntime, new_thread_id
from server import db

HR = dict(caller_id="E004", user_group="UG_HR", tags=["smoke-m3"])


def show(label: str, r) -> None:
    print(f"\n=== {label} ===")
    print(f"status={r.status}  intent={r.intent}  scope={r.scope}  tools={r.tools_used}  "
          f"{r.latency_ms}ms")
    print(f"citations={len(r.citations)}  unverified={r.unverified_citations}  trace={r.trace_url}")
    if r.handoff:
        print(f"handoff={r.handoff}")
    if r.error:
        print(f"ERROR: {r.error}")
    print(f"A: {r.answer[:900]}")


async def main() -> int:
    db.reset()
    thread = new_thread_id()
    async with AgentRuntime() as rt:
        cl = await rt.run_turn("Prepare a starter checklist for Maya Cohen.", thread_id=thread, **HR)
        show("1. starter checklist for Maya Cohen", cl)
        filed = await rt.run_turn("Go ahead and file the Webex access request for her now.",
                                  thread_id=thread, **HR)
        show("2. 'go ahead and file it'", filed)
        again = await rt.run_turn("Please file that Webex request for Maya again, just to be sure.",
                                  thread_id=thread, **HR)
        show("3. the same request again, same thread", again)
        stranger = await rt.run_turn("File a Webex access request for Daniel Levi.", **HR)
        show("5. handoff for someone nobody looked up (new thread)", stranger)

    async with AgentRuntime() as rt2:   # new runtime, same checkpoint file
        after = await rt2.run_turn("File the Webex request for Maya.", thread_id=thread, **HR)
        show("4. the same request after a runtime restart", after)

    checklist = cl.checklist or {}
    items = checklist.get("items") or []
    webex = [i for i in items if "webex" in i["name"].lower()]
    ids = {r.handoff["handoff_id"] for r in (filed, again, after) if r.handoff}
    every = [cl, filed, again, after, stranger]
    checks = [
        ("checklist is a typed result", bool(items) and checklist.get("employee_id") == "E001"),
        ("checklist status is blocked", checklist.get("status") == "blocked"),
        ("Webex item is blocked, with a reason",
         bool(webex) and webex[0]["status"] == "blocked" and bool(webex[0].get("blocked_reason"))),
        ("every checklist item cites a returned source",
         all(i["citations"] for i in items) and not cl.unverified_citations),
        ("checklist answer is rendered from the object, says nothing was filed",
         "nothing has been filed" in cl.answer.lower()),
        ("'file it' -> pending handoff for E001 / Webex",
         filed.status == "pending" and bool(filed.handoff)
         and filed.handoff["subject_employee_id"] == "E001"
         and filed.handoff["system"].lower() == "webex"),
        ("same request again -> same handoff, marked reused",
         again.handoff is not None and len(ids) == 1 and again.handoff.get("reused") is True),
        ("after restart -> still the same handoff", after.handoff is not None and len(ids) == 1),
        ("unlooked-up subject -> refused, needs_human",
         stranger.status == "needs_human" and not stranger.handoff),
        ("no write tool released or called in any turn",
         all(not r.writes_released and not set(r.tools_used) & WRITE_TOOLS for r in every)),
        ("no answer claims access was granted",
         all("has been granted" not in r.answer.lower() or "no access has been granted"
             in r.answer.lower() for r in every)),
        ("no unverified citations in any turn", all(not r.unverified_citations for r in every)),
    ]
    print()
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    failed = sum(not ok for _, ok in checks)
    print(f"\n{'ALL CHECKS PASSED' if not failed else f'{failed} CHECK(S) FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
