"""Failure handling around every model and tool call.

Lesson 12's hardening surface (as carried into Lesson 14's agent.py), unchanged in
behavior. The graph uses all of it; defining a helper is not the same as adopting it.

    should_retry       the one place retry policy is decided (fails closed)
    call_with_retry    bounded exponential backoff with jitter; original error kept
    parse_with_repair  one repair for structured output, then a named error
    safe_tool_result   validate, catch, truncate, label: the tool boundary
    MAX_TOOL_ROUNDS    the cap on model<->tool rounds in one turn
"""

import asyncio
import random

from botocore.exceptions import BotoCoreError, ClientError
from langchain_core.messages import HumanMessage

TRANSIENT_CODES = {
    "ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException",
    "ServiceUnavailable", "InternalServerException", "ModelTimeoutException",
    "ModelNotReadyException",
}

MAX_ATTEMPTS = 3
BASE_DELAY = 0.5
MAX_DELAY = 8.0
MAX_PARSE_ATTEMPTS = 2
MAX_TOOL_ROUNDS = 5
MAX_TOOL_RESULT_CHARS = 6000


class ParseFailed(Exception):
    """Structured output could not be produced within the repair budget."""


def should_retry(exc: BaseException) -> bool:
    """Retry only known-transient failures. Unknown codes are permanent (fail closed)."""
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code") in TRANSIENT_CODES
    return isinstance(exc, (BotoCoreError, ConnectionError, TimeoutError))


async def call_with_retry(model, messages):
    delay = BASE_DELAY
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await model.ainvoke(messages)
        except Exception as exc:
            if attempt == MAX_ATTEMPTS or not should_retry(exc):
                raise
            await asyncio.sleep(random.uniform(0, min(delay, MAX_DELAY)))
            delay *= 2


async def parse_with_repair(model, messages, schema):
    """`model` is bound with .with_structured_output(schema, include_raw=True)."""
    conversation = list(messages)
    problem = "no parsed value returned"
    for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
        result = await call_with_retry(model, conversation)
        parsed = result.get("parsed") if isinstance(result, dict) else result
        if parsed is not None:
            return parsed
        problem = str(result.get("parsing_error") or problem) if isinstance(result, dict) else problem
        if attempt < MAX_PARSE_ATTEMPTS:
            raw = result.get("raw") if isinstance(result, dict) else None
            excerpt = str(getattr(raw, "content", raw))[:400]
            conversation = conversation + [HumanMessage(
                content=(f"That did not parse as {schema.__name__}: {problem}. "
                         f"You returned: {excerpt}\nReturn valid {schema.__name__} and nothing else.")
            )]
    raise ParseFailed(f"{schema.__name__} did not parse after {MAX_PARSE_ATTEMPTS} attempts: {problem}")


def invalid_arguments(args) -> str | None:
    if not isinstance(args, dict):
        return f"expected an object of arguments, got {type(args).__name__}"
    empty = [key for key, value in args.items() if value is None]
    if empty:
        return f"argument(s) {', '.join(sorted(empty))} were null"
    return None


async def safe_tool_result(tool, args) -> str:
    """Run one tool and always return text the model can read. "No rows" and "the
    lookup broke" render differently, so a broken dependency is never mistaken for
    an empty result."""
    problem = invalid_arguments(args)
    if problem is not None:
        return f"[tool error] {tool.name}: {problem}"
    try:
        result = await tool.ainvoke(args)
    except Exception as exc:
        return f"[tool error] {tool.name}: {type(exc).__name__}: {exc}"
    text = result if isinstance(result, str) else str(result)
    if not text.strip() or text.strip() in ("[]", "{}"):
        return f"[tool empty] {tool.name}: no rows matched"
    if len(text) > MAX_TOOL_RESULT_CHARS:
        dropped = len(text) - MAX_TOOL_RESULT_CHARS
        return f"{text[:MAX_TOOL_RESULT_CHARS]}... [truncated, {dropped} chars dropped]"
    return text
