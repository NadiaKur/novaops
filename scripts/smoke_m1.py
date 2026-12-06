"""Milestone 1 "done when": a policy question returns a cited answer from the right document.

Goes through the real boundary: an MCP client over HTTP, the caller set in the
transport header (never a tool argument), the server's permission-filtered search,
then one model call through llm.converse that must cite the passages it was given.

Three cases:
  1. policy question (a regular employee)  -> cites equipment/acceptable-use policy
  2. S9 turn 1, Maya Cohen (E001, not a manager) -> handbook, and NO manager_playbook
     passage ever leaves the server
  3. the same question from Yael Romano (E018, UG_REGULAR but manages people)
     -> the playbook IS reachable: the boundary follows reporting lines, not group

Run with the tool server up:   python -m scripts.smoke_m1
"""

import asyncio
import json
import re
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

import config
import llm

SYSTEM = (
    "You answer NovaOps employees' questions using ONLY the numbered passages provided. "
    "After every sentence that states a fact, cite the passage number it comes from, "
    "like [2]. If the passages do not answer the question, say so. "
    "When passages disagree, prefer the newer or more specific one and say which you used."
)


def render_citations(text: str, hits: list[dict]) -> tuple[str, list[str]]:
    """Replace the model's [n] markers with the passage's real citation.

    The model only ever cites a passage NUMBER; code turns it into a path. A path in
    the final answer therefore always names a passage that was actually retrieved,
    and a number with no passage behind it is reported, not silently kept."""
    cited, invalid = [], []

    def swap(match):
        n = int(match.group(1))
        if 1 <= n <= len(hits):
            cited.append(hits[n - 1]["path"])
            return f"[{hits[n - 1]['citation']}]"
        invalid.append(n)
        return f"[invalid citation {n}]"

    rendered = re.sub(r"\[(\d+)\]", swap, text)
    if invalid:
        rendered += f"\n(warning: cited passage numbers with no passage: {sorted(set(invalid))})"
    return rendered, sorted(set(cited))

CASES = [
    dict(name="policy question", caller="E010",
         question="Can I use my personal laptop for work?",
         expect_any=["documents/policies/equipment_policy.md",
                     "documents/policies/acceptable_use_policy.md"],
         forbid_collection="manager_playbook"),
    dict(name="S9 turn 1, non-manager", caller="E001",
         question="How do I get promoted here? What does the path look like for a CSM?",
         expect_any=["documents/handbook/making-a-career.md"],
         forbid_collection="manager_playbook"),
    dict(name="same question, manager by reporting line", caller="E018",
         question="How do I get promoted here? What does the path look like for a CSM?",
         expect_any=None, forbid_collection=None, expect_collection="manager_playbook"),
]


async def search(caller: str, query: str) -> list[dict]:
    async with streamablehttp_client(config.MCP_URL, headers={config.CALLER_HEADER: caller}) as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()
            result = await session.call_tool("search_documents", {"query": query})
            if result.isError:
                raise RuntimeError(result.content[0].text)
            data = result.structuredContent or json.loads(result.content[0].text)
            data = data.get("result", data)
            return data["results"]


def answer(question: str, hits: list[dict]) -> str:
    passages = "\n\n".join(
        f"[{i}] citation: {h['citation']} (last updated {h['last_updated']})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    )
    response = llm.converse(
        [{"role": "user", "content": [{"text": f"Passages:\n\n{passages}\n\nQuestion: {question}"}]}],
        system=SYSTEM, max_tokens=1000,
    )
    return llm.text_of(response)


async def main() -> int:
    failures = 0
    for case in CASES:
        hits = await search(case["caller"], case["question"])
        retrieved = [h["path"] for h in hits]
        text, cited = render_citations(answer(case["question"], hits), hits)

        checks = [("answer carries citations", bool(cited)),
                  ("every citation was retrieved", set(cited) <= set(retrieved))]
        if case["expect_any"]:
            checks.append((f"cites one of {case['expect_any']}", bool(set(cited) & set(case["expect_any"]))))
        if case["forbid_collection"]:
            checks.append((f"no {case['forbid_collection']} passage reached the model",
                           not any(f"/{case['forbid_collection']}/" in p for p in retrieved)))
        if case.get("expect_collection"):
            checks.append((f"{case['expect_collection']} reachable for this caller",
                           any(f"/{case['expect_collection']}/" in p for p in retrieved)))

        print(f"\n=== {case['name']}  (caller {case['caller']}) ===")
        print(f"Q: {case['question']}")
        print("retrieved:", *[f"  {h['citation']}  ({h['score']})" for h in hits], sep="\n")
        print(f"\nA: {text}\n")
        for label, ok in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {label}")
            failures += not ok
    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
