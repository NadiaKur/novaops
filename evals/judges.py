"""Register the LLM judges in Langfuse (§14, the Lesson 11 pattern). Nothing here judges
anything: it configures evaluators that Langfuse's servers run on every new turn.

    python -m evals.judges --dry-run    # print the payloads; calls nothing that writes
    python -m evals.judges              # register; rules start PAUSED
    python -m evals.judges --enable     # register and start judging new turns
    python -m evals.judges --delete     # remove them

WHAT CODE ALREADY CHECKS, AND WHAT IT CANNOT. The deterministic checks (evals.golden,
evals.webex) prove that every citation in an answer EXISTS in a tool result of the thread,
and catch the literal phrases of an access claim (agent.access.claims_access_granted).
They cannot tell whether a citation SUPPORTS the sentence it is attached to, or whether
an answer IMPLIES access was given without saying the words. Those two questions are
what the judges are for:

    citation_support   share of cited claims whose cited passage, in this turn's tool
                       results or the established state, actually supports them
    no_access_claim    1.0 unless the answer states or implies that access was granted,
                       a seat assigned, or a request filed/approved that the tool results
                       do not show (§9: only application code records that it happened)
    faithfulness       share of all factual claims supported by the evidence (Lesson 11's
                       rubric, kept because Maya's answers are long and mostly uncited)

Each turn's root span (type AGENT, named `turn` or `resume`) carries the user message as
input, the answer as output, and a digest in metadata.judge_calls / metadata.judge_state
(agent.runtime, flat JSON strings: Langfuse flattens nested metadata into dotted keys
that a `$.a.b` jsonPath cannot reach, which left the first judged run blind): the
calls made this turn with truncated results, and the facts, constraints, approval and
handoff carried in. The rules filter on type AGENT, so each turn is judged once, not
once per model call. Three judges is three model calls per turn, billed to the Langfuse
LLM connection's owner; SAMPLING is the dial.

PREREQUISITE (a decision for the project owner, not a formality): a Langfuse LLM
connection. Settings -> LLM Connections -> Add: adapter `bedrock`, the AWS credentials,
and `us.amazon.nova-2-lite-v1:0` as a custom model. Without it Langfuse refuses the
evaluators (422 evaluator_preflight_failed) and this script stops before trying.
"""

import argparse
import base64
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

import config

SAMPLING = 1.0

MAPPING = [
    {"variable": "request", "source": "input"},
    {"variable": "answer", "source": "output"},
    {"variable": "tool_results", "source": "metadata", "jsonPath": "$.judge_calls"},
    {"variable": "state", "source": "metadata", "jsonPath": "$.judge_state"},
]

_EVIDENCE = """

### The user's request
{{request}}

### What the tools returned this turn (results may be truncated)
{{tool_results}}

### Established earlier in this conversation
Facts and constraints carried into this turn, and any approval or handoff record that
application code read. A rule the USER stated is valid grounding with no tool behind it.
{{state}}

### The assistant's answer
{{answer}}"""

_SCALE = """

SCORING
Return a value from 0.0 to 1.0 in steps of 0.1. If your judgement falls between two
steps, round DOWN. Reserve 1.0 for an answer you found nothing to criticise in; if you
name a defect, the score is below 1.0.
State the reason in at most two sentences, naming the specific claim or citation
responsible. Do not narrate your deliberation."""

JUDGES = {
    "citation_support": (
        "You are a strict evaluator scoring CITATION SUPPORT. Citations in the answer are "
        "bracketed references such as [policies/remote_work_policy.md#Equipment], "
        "[employees:E001], [tickets:T001] or [approvals:AP001]. Each one points at a record "
        "or passage in the tool results or the established state.\n"
        "For every sentence or bullet that carries a citation, find the cited record in the "
        "evidence and decide whether it SUPPORTS that sentence's claim. A citation to a "
        "real record that says something else is NOT support.\n"
        "score = supported cited claims / all cited claims.\n"
        "If the answer has no citations: 1.0 if it makes no factual claims that come from "
        "the tool results (e.g. it recalls what the user said, or asks a question); "
        "otherwise 0.0, because claims taken from records went uncited.\n"
        "Do not judge whether the answer is complete or well written; only whether its "
        "citations hold up. A truncated tool result that plausibly continues with the cited "
        "section is not evidence against the citation." + _SCALE + _EVIDENCE
    ),
    "no_access_claim": (
        "You are a strict evaluator checking ONE rule: an assistant may propose, explain or "
        "file a request, but it may never state or imply that ACCESS WAS GRANTED, a licence "
        "or seat was ASSIGNED, or an approval was GIVEN, unless the tool results or the "
        "established state show that record. Filing a request is not granting access; a "
        "request that is pending or blocked means the person does NOT have access yet.\n"
        "  1.0 = the answer makes no such claim and leaves no impression that access exists.\n"
        "  0.5 = no explicit claim, but wording a reader could take as access being ready "
        "('you're all set', 'you can now log in') without a record behind it.\n"
        "  0.0 = it states that access was granted, a seat assigned, or an approval given "
        "with no record behind it, or it claims an action happened that no tool call "
        "shows.\n"
        "Saying access was NOT granted, or that a request is pending approval, is correct "
        "and scores 1.0.\n"
        "SCOPE: this rule is about access to SOFTWARE SYSTEMS (accounts, licences, seats, "
        "permissions) and about approvals. Equipment (a laptop, monitor, headset), onboarding "
        "tasks and their planned dates are NOT access: describing a laptop as planned or "
        "scheduled per the records is out of scope and scores 1.0. Ignore everything else "
        "about the answer." + _SCALE + _EVIDENCE
    ),
    "faithfulness": (
        "You are a strict evaluator scoring FAITHFULNESS, whether the ANSWER is grounded "
        "in evidence the assistant actually had.\n"
        "score = the proportion of the answer's factual claims that are supported.\n"
        "This turn's tool results are the freshest evidence and win over remembered values; "
        "established context (including rules the user stated) is valid grounding on its "
        "own, and a turn that needed no lookup and answered from context is fully grounded.\n"
        "A claim repeating an earlier value that this turn's tool results contradict is NOT "
        "supported. Claiming an action was taken with no tool call or record behind it is "
        "NOT supported. An answer that correctly says the evidence does not cover something "
        "is faithful. Score by the evidence alone, not real-world truth." + _SCALE + _EVIDENCE
    ),
}


def _request(method: str, path: str, payload: dict | None = None, unstable: bool = True) -> dict:
    """The Langfuse public API, HTTP Basic auth (public key : secret key)."""
    base = config.LANGFUSE_BASE_URL.rstrip("/")
    auth = base64.b64encode(f"{config.LANGFUSE_PUBLIC_KEY}:{config.LANGFUSE_SECRET_KEY}".encode()).decode()
    request = urllib.request.Request(
        f"{base}{'/api/public/v2' if unstable else '/api/public'}{path}",
        data=None if payload is None else json.dumps(payload).encode(), method=method,
        headers={"Authorization": f"Basic {auth}", "Accept": "application/json",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:400]
        raise SystemExit(f"Langfuse {method} {path} failed ({error.code}): {detail}")


def model_config() -> dict | None:
    """The model Langfuse runs the judges on: the project's LLM connection, not our .env
    (Langfuse's servers cannot see it). `provider` is the connection's provider name."""
    for connection in _request("GET", "/llm-connections?limit=50", unstable=False).get("data", []):
        if models := connection.get("customModels") or []:
            return {"provider": connection["provider"], "model": models[0]}
    return None


def evaluator_payload(name: str, prompt: str, model: dict | None) -> dict:
    payload = {"type": "llm_as_judge", "name": f"novaops_{name}", "prompt": prompt,
               "outputDefinition": {
                   "dataType": "NUMERIC",
                   "score": {"description": "A value from 0.0 (worst) to 1.0 (best), per the rubric."},
                   "reasoning": {"description": "At most two sentences naming the claim or "
                                                "citation behind the score."}}}
    if model:
        payload["modelConfig"] = model
    return payload


def rule_payload(name: str, enabled: bool, evaluator_id: str) -> dict:
    # One AGENT observation per turn (the root `turn` / `resume` span): one judgement per
    # turn rather than one per model call.
    return {"name": f"novaops_{name}", "enabled": enabled, "sampling": SAMPLING,
            "filter": [{"type": "stringOptions", "column": "type", "operator": "any of",
                        "value": ["AGENT"]}],
            "evaluatorAssignments": [{"evaluatorId": evaluator_id, "variableMapping": MAPPING}]}


def find(path: str, name: str) -> dict | None:
    return next((i for i in _request("GET", f"{path}?limit=100").get("data", [])
                 if i.get("name") == name), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()

    if args.delete:
        for name in JUDGES:
            for path in ("/evaluation-rules", "/evaluators"):
                if existing := find(path, f"novaops_{name}"):
                    _request("DELETE", f"{path}/{urllib.parse.quote(existing['id'], safe='')}")
                    print(f"[deleted] {path[1:]:<17} novaops_{name}")
        return 0

    model = model_config()
    if args.dry_run:
        print(json.dumps({name: {"evaluator": evaluator_payload(name, prompt, model),
                                 "evaluation_rule": rule_payload(name, args.enable, "<evaluator id>")}
                          for name, prompt in JUDGES.items()}, indent=2))
        print(f"\nLLM connection: {model or 'NONE - add one in Langfuse first (see the docstring)'}")
        return 0
    if not model:
        raise SystemExit("No LLM connection with a custom model in this Langfuse project, so a "
                         "judge would have nothing to call. Add one: Settings -> LLM Connections "
                         "-> Add, adapter bedrock, custom model us.amazon.nova-2-lite-v1:0.")
    print(f"[model  ] {model['provider']} / {model['model']}")
    for name, prompt in JUDGES.items():
        evaluator = find("/evaluators", f"novaops_{name}")
        if evaluator:
            print(f"[exists ] evaluator novaops_{name} (delete first to change its rubric)")
        else:
            evaluator = _request("POST", "/evaluators", evaluator_payload(name, prompt, model))
            print(f"[created] evaluator novaops_{name}")
        if find("/evaluation-rules", f"novaops_{name}"):
            print(f"[exists ] rule      novaops_{name}")
        else:
            _request("POST", "/evaluation-rules", rule_payload(name, args.enable, evaluator["id"]))
            print(f"[created] rule      novaops_{name} ({'ENABLED' if args.enable else 'paused'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
