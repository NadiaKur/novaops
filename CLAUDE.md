# CLAUDE.md: working rules for this repository

NovaOps final project. The specification is `../project/PROJECT-DESCRIPTION.md`;
the development dataset is `../project/GOLDEN-DATASETS.json`. Read the relevant
section of the spec before changing behavior, and cite the section (e.g. §9) in
commit messages and code comments when a rule comes from it.

## Non-negotiable rules (from the spec)

- **All model calls go through `llm.py`.** No other module imports boto3 for Bedrock
  or constructs a chat model directly.
- **All settings come from `config.py`.** No other module reads `os.environ`.
- **Tools live behind the MCP server (`server/`).** The agent never imports
  `server.db` or `server.retrieval`; it reaches them only over MCP.
- **Caller identity is application input**, sent in the `x-novaops-caller` header.
  Never add a tool argument for "who is asking", and never let the model choose it.
- **Document permissions are decided only by `retrieval.visible_to()`**, and enforced
  inside the search (FAISS `IDSelector`), not by filtering or refusing afterwards.
  Manager status is derived from reporting lines (`db.resolve_caller`), not user group.
- **Writes are released only against a recorded approval**, never against a
  model-inferred "go ahead". Every write is idempotent. (Milestone 4.)
- **A model may propose or explain an action; only application code records that it
  happened.** Answers never claim access was granted.
- **The clock is pinned** to `config.AS_OF` (2026-07-01). Never call `date.today()`.
- **Never commit** `.env`, keys, `var/`, or the dataset (it contains restricted documents).

## Conventions

- Python 3.14, run everything from the repository root: `python -m server.server`,
  `python -m scripts.<name>`, `python -m pytest`.
- Use `.venv/Scripts/python.exe` on Windows. Set `PYTHONUTF8=1` when output is piped.
- Offline tests (no AWS) go in `tests/`; they must not call Bedrock. Use the fake
  embedder pattern in `tests/test_permissions.py`.
- Behavioral checks that need the model (multi-turn carry, idempotency, restart)
  go in `evals/`. They are part of the submission.
- Golden-dataset fields: `required_facts`, `forbidden_facts`, `forbidden_tools`,
  `forbidden_sources`, `expected_sources`, `should_use_tools` are BINDING. Tool names
  and routes in the golden data are illustrative; map them, do not chase them.
- When a change is accepted because a measurement moved, record the before/after in
  the commit message.

## Verify before claiming done

1. `python -m pytest -q` passes.
2. With the tool server up (`python -m server.server`), the milestone's smoke script
   passes (`python -m scripts.smoke_m1`, ...).
3. The README's claim-to-file map still matches the code.
