"""Citations: what the tools returned, and whether an answer only cites that.

Every tool record carries a `citation`: `documents/<path>#<section>` for a passage,
`db:<table>/<id>` for a database row. The answer cites them in square brackets.
Code, not the model, then checks each one against the citations the tools in this
thread actually returned. A citation that no tool returned is UNVERIFIED and is
reported on the turn (and in its trace); it is never silently accepted.
"""

import json
import re

from langchain_core.messages import ToolMessage

from agent.context import message_text

# Real citations start with documents/ or db:. But ANY bracketed token in an answer is a
# citation candidate: models also write [constraints], [user message], a tool-call id
# (lc_..., tooluse_...) or an invented path. Matching only the real prefixes would let
# those pass unchecked; matching everything makes them show up as UNVERIFIED.
# Excluded: markdown links `[text](url)` and checkboxes `[ ]` / `[x]`.
CITATION = re.compile(r"\[(?![ xX]?\])([^\[\]\n]{2,240})\](?!\()")
_FALLBACK = re.compile(r'"citation"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _walk(node, key: str, found: list) -> None:
    if isinstance(node, dict):
        if isinstance(node.get(key), str):
            found.append(node[key])
        for value in node.values():
            _walk(value, key, found)
    elif isinstance(node, list):
        for value in node:
            _walk(value, key, found)


def _parse(text: str):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def returned(messages: list, key: str = "citation") -> list[str]:
    """Every `key` value in the tool results among `messages`, in order, de-duplicated."""
    found: list[str] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        text = message_text(m)
        data = _parse(text)
        if data is not None:
            _walk(data, key, found)
        elif key == "citation":
            found.extend(json.loads(f'"{v}"') for v in _FALLBACK.findall(text))
    return list(dict.fromkeys(found))


def cited(answer: str) -> list[str]:
    return list(dict.fromkeys(c.strip() for c in CITATION.findall(answer)))


def verify(answer: str, thread_messages: list, extra=()) -> tuple[list[str], list[str]]:
    """(citations in the answer, the ones no tool in this thread returned). `extra` adds
    records application code read for the thread (an approval, the request it reused)."""
    valid = set(returned(thread_messages)) | set(extra)
    used = cited(answer)
    return used, [c for c in used if c not in valid]


def retrieved_paths(turn_messages: list) -> list[str]:
    """Document paths that reached the model this turn: the retrieval-layer evidence
    a forbidden_sources check reads."""
    return returned(turn_messages, key="path")
