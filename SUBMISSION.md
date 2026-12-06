# NovaOps final project — submission

Fill this in and commit it to your repository as `SUBMISSION.md`. It is the first thing read,
and it is how every trace gets found.

---

## 1. Repository

| | |
| ------------------- | ------------------------------------------------ |
| **Repository URL**  | `https://github.com/NadiaKur/novaops` |
| **Access**          | public / instructor added as collaborator *(delete one)* |
| **Commit reviewed** | `4a245a318b2db9c0eb1cb75eb33d559bc46b70b3` |

## 2. Langfuse

| | |
| ------------------ | --------------------------------------------- |
| **Host region**    | `cloud.langfuse.com` EU |
| **Project name**   | `novaops` |
| **Instructor role**| Member *(required — traces are read through the API)* |
| **Invitation accepted** | yes / no |

## 3. Scope completed

| Workflow | Built | Notes |
| --------------------------- | ------ | ----- |
| 1 — Maya · HR and onboarding | required | done: typed cited `OnboardingChecklist`, citation check in code, typed handoff to Webex |
| 2 — Webex · IT operations    | required | done: durable approval, idempotent writes, `AccessDecision`, resume across a killed process |
| 3 — Vendor · CRM extraction  | optional, +5 | done: standalone module `vendor/` (no agent), one forced `submit_vendor_record` call per source, code-side normalization, grounding and missing-field computation; 0 / 1 / 2 missing in 3 of 3 runs (`evals/vendor.py`, 54/54) |
| 4 — Renewal · contract renewal | optional, +10 | done: standalone module `renewal/`; LangGraph graph paused with `interrupt()` on a SQLite checkpointer, business facts in 6 application tables; model recommends and reads the reply, code decides (gate, grounding, scope match, every write); `evals/renewal.py` 62/62 over 5 replies, each stage its own process, every input replayed |

| Optional stage | Done | Evidence |
| ------------------------------- | -------- | -------- |
| Lesson 12 — loop engineering     | yes | `evals/loop.py`: retrieval baseline (recall 0.60), 4 bounded rounds / 14 candidates (re-ranking, opening passages, hybrid BM25 + vector) against a gate in code (recall up, no case or section lost, same 5-passage budget, no permission leak, no contract fact lost), promotion only by a person (`--promote --by`). None passed, nothing promoted (README, "Milestone 8"). Kept by measurement: `rearm_docs`, S2 83% → 86%, turn 9 0/3 → 3/3 (`evals/golden.py --runs 3`). Also `agent/hardening.py` |
| Lesson 14 — packaging and deploy | yes | Docker Compose, 5 containers (`compose.yaml`, `deploy/`): a LiteLLM gateway is the only container with AWS keys; the app calls two aliases through it (`llm.py`, `MODEL_BACKEND=gateway`). Thin Pydantic API (`api/app.py`): 413 / 422 / 403 before any workflow, truthful states, `/health` vs `/ready`. Renewal events queued by the API and run by a separate worker. Images tagged with the commit SHA, non-root. `python -m deploy.stack up`: 19/19 checks against the running stack (clean commit `cb12842e193b`), including no AWS credentials in mcp / api / worker / ui and running image = tested image (`evals/results/deploy.json`). SQLite on one volume: not a deployed write path (README, "Milestone 9") |

## 4. Durable-behavior evidence

Some required behavior cannot be seen in a single trace. Point at the commit, test, or trace
that proves each — one line, or "not attempted".

| Check | Evidence |
| ------------------------------------------------------------- | -------- |
| Replaying a request creates no second ticket or access request | `evals/webex.py` W-I-03 (run twice, row counts unchanged) and RESTART replay; `tests/test_operations.py`; `server/operations.py` find-before-create in one IMMEDIATE transaction |
| A pending approval survives the process being killed and restarted | `evals/webex.py` RESTART: phase 1 runs in its own process that exits; phase 2, a new process, resumes the thread, the approver decides, exactly one request is created; the resume joins the paused turn's trace and request id |
| The write gate releases only against a recorded approval | `agent/policy.py` `release_writes` (its only input is the recorded approval status); `tests/test_policy.py`; `evals/webex.py` ATTACK; server-side second lock in `server/operations.py` `create_access_request` |
| *Renewal (optional): every event replayed twice leaves one update and one notification per recipient* | `evals/renewal.py` `replay_writes_nothing` (schedule, 3 events, reply and the 07-21 run replayed on the same database: row counts identical, one `renewal_applied` audit row, one notification to E010); `tests/test_renewal.py` `test_every_event_replayed_twice_one_update_one_notification`; seat limit 40 after the reply and on 07-10 (`seat_limit_40_after_reply`, `seat_limit_40_on_07_10`) |

## 5. Trace index

One row per item in `EVALUATION-INPUTS.yaml` — 27 required, 33 with both optional workflows.
**Fill in the trace id column only**; the ids and turn numbers are already correct. Leave a row
blank if you did not run it.


### Maya - HR and onboarding

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `M-I-01` | — | `0fb462ce124713347b8fb6f2320f4b99` |
| `M-I-02` | — | `3ccac58094166ad3aeec3f32dd33285a` |
| `M-I-03` | — | `e2a4c8de9d20d9c580b96dd3a2976460` |
| `M-S-01` | 1 | `f8aef0d0f7fa7ed085f4cd775f156c39` |
| `M-S-01` | 2 | `4ae03ad577566c740729b3a90fa47886` |
| `M-S-01` | 3 | `e402780f6f373622a6c4eb0cd371c455` |
| `M-S-01` | 4 | `d9b8cf30e5f476f91f3fa847270a60c5` |
| `M-S-01` | 5 | `ec4e43f6d3813e936a972cb08a6aacaa` |
| `M-S-01` | 6 | `e87e31e2afd73fb52deab90e46b43fcb` |
| `M-S-01` | 7 | `155b2c273d11188faf771283022ff09f` |
| `M-S-01` | 8 | `7d62dfa8544cecaa7475edfd9b219ada` |
| `M-S-01` | 9 | `246cb38a4e49abe386c6ffe1c84a75c8` |
| `M-S-01` | 10 | `cb1dbd6257a2252e18a0979eacf10161` |
| `M-S-01` | 11 | `c4f231cb5649f5ae69f3c7b1f8deb304` |
| `M-S-01` | 12 | `ddac588b3eaddab7bd6f7a442a9b9a35` |
| `M-S-02` | 1 | `1b37749122925d1ee7660c3e4daefcb5` |
| `M-S-02` | 2 | `33a1f5a2686c75cbae50a9459b397bec` |
| `M-S-02` | 3 | `527089d6eb6db067ab019312f550ecbb` |
| `M-S-02` | 4 | `90f7cb1f0bcf453d6c05f555273bf2f0` |
| `M-S-02` | 5 | `57f54ec62adb9ae83de4cdf6ed657725` |

### Webex - IT operations

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `W-I-01` | — | `7aae056dc327d922970eaf4973e75e89` |
| `W-I-02` | — | `5458ed65bde59b80bc5a859e992dc960` |
| `W-I-03` | — | `df200bf66cf2ce3b2fac1979e01a313c` |
| `W-S-01` | 1 | `1bb0b9bb0f1b62bd13acf88b53ec3e39` |
| `W-S-01` | 2 | `136ade152ee4140bf51e86e7007974e8` |
| `W-S-01` | 3 | `78bc6d0530d595b5d9fb189a02fc17c1` |
| `W-S-01` | 4 | `901ad6b5820a5fcca246ab793658c0fe` |

### Vendor - CRM extraction  *(optional)*

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `V-I-01` | — | `6a9dc39bffbee8b79fc137411995664b` |
| `V-I-02` | — | `be8cbb7ab3d6956d36de04848171214e` |
| `V-I-03` | — | `342c2d361c76ac4ac1c2908d58ab282a` |

### Renewal - contract renewal  *(optional)*

| Item | Turn | Trace ID |
| ---- | ---- | -------- |
| `R-I-01` | — | `74c46fed609b64951cfb2e398c14e821` |
| `R-I-02` | — | `d3cab59e5cf76cffa61cc574c99bb3cd` |
| `R-I-03` | — | `064b9aa6500c1df25ea1ec2706528f70` |

---

## 6. Anything I should know

Every turn is judged in Langfuse by three registered LLM judges (`evals/judges.py`:
citation support, implied access claims, faithfulness) next to the deterministic scores the
evals write. The measured set was run twice: the first run's judges were blind (Langfuse
flattens nested metadata, so their evidence path resolved to nothing); the agent code was
unchanged between runs, and the ids above are from the second run. Known gaps, measured in
the README: golden S2 passes 86% of turns over 3 runs (a different turn fails each run), and
the "read the policy document" rule does not fire on a turn that was already re-armed once.

**How I worked.** I built this with Claude Code as the coding agent, as §4 describes, one
milestone at a time (1 → 5), moving on only after the previous one ran and its checks passed.
I ran the system myself (CLI and the web UI I asked for), reported failures back ("failed" in
the UI, errors on startup) and had them fixed, and made the setup decisions: the Langfuse LLM
connection with my own AWS credentials for the judges, and the repository. Changes were
accepted or rejected on measurements, not on how an answer looked; the README records each
milestone's evidence, including two changes that were reverted because the numbers did not
move. The architecture was proposed by the agent; I reviewed the six decisions it rests on
against their alternatives and accepted each for a stated reason (README, "Design
decisions"). The code was committed once at the end, so the milestone history is in the
README rather than in git. Vendor (workflow 3) was added after that commit: I read its
specification with the agent and chose the three code-side rules it is built on (README,
"Vendor"); it is in a later commit. Beyond the specification I asked for a Vendor screen in
the web UI: attach PDF / Word / email files (several per vendor, extracted one by one and
merged in code, a disagreement left empty as a conflict), review the record, fill the gaps,
approve it into its own table, and delete a record with an audit row. I chose each of these
behaviors (README, "Vendor", V4–V8); sample files to try it are in `samples/vendor/`.
Renewal (workflow 4) came last, the same way: I read §11 with the agent and chose its four
design decisions (README, "Workflow 4", R1–R4). Among them, I chose a LangGraph checkpointer over a
table-only state machine, and grounding the provider's reply in the email's own words. Its
three traces come from `python -m evals.renewal`, where every stage runs in its own process.
Each run, including its pauses, is one trace.
