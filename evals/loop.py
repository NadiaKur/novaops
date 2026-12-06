"""A bounded improvement loop for retrieval, with a gate in code and a person on promotion
(Milestone 8, Lesson 12).

    python -m evals.loop                      # baseline, then at most --max-rounds candidates; proposes, changes nothing
    python -m evals.loop --max-rounds 3
    python -m evals.loop --batch 2            # the second list, written after reading batch 1
    python -m evals.loop --promote doc-cap-1 --by "Nadia Kur"   # a PERSON accepts one passing proposal

Why retrieval: it is the weakest measured number (mean document recall 0.60, WF_ONBOARD_001
failing) and it can be measured without a chat model, exactly the same way every time (the
only model calls are the query embeddings, cached for the run).

The loop:
  1. Baseline: the search as it is now (config.retrieval_tuning()), measured on the golden
     retrieval_expectations with evals.retrieval.evaluate, before anything is changed.
  2. At most --max-rounds rounds, one candidate per round from a FIXED list written before
     the first run (CANDIDATES); no candidate is invented by looking at failures mid-loop.
  3. The gate, in code, the same for every candidate. A candidate passes only if ALL hold:
       - mean document recall strictly higher than the baseline;
       - no case's recall lower, no case's sections lost, no passing case failing;
       - the same context budget: at most the baseline's number of passages per search
         (recall must not be bought by sending the model more text);
       - permissions: for every caller kind (regular, HR, IT, a manager in the regular group)
         and every query, every returned passage is visible_to that caller, and a regular
         employee asking about promotion gets nothing from the manager playbook.
  4. The loop PROPOSES: it writes evals/results/loop/latest.json and changes nothing.
  5. A person PROMOTES one passing proposal with --promote: it writes retrieval_tuning.json
     (read by config.retrieval_tuning, so the tool server uses it after a restart), appends
     who/when/before/after to evals/results/loop/promotions.jsonl, and measures again.
     A candidate that failed the gate cannot be promoted.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import config
import llm
from evals.retrieval import evaluate
from server import db, retrieval

OUT = Path(__file__).resolve().parent / "results" / "loop"

# Written before the first run. Each is one change to how the search picks its passages.
CANDIDATES = [
    {"id": "k-8", "change": "return 8 passages instead of 5", "tuning": {"k": 8, "pool": 8}},
    {"id": "doc-cap-2", "change": "at most 2 passages per document, from the top 20",
     "tuning": {"pool": 20, "per_doc_cap": 2}},
    {"id": "doc-cap-1", "change": "at most 1 passage per document, from the top 20",
     "tuning": {"pool": 20, "per_doc_cap": 1}},
    {"id": "mmr-0.7", "change": "maximal marginal relevance, lambda 0.7, from the top 20",
     "tuning": {"pool": 20, "mmr_lambda": 0.7}},
    {"id": "mmr-0.5", "change": "maximal marginal relevance, lambda 0.5, from the top 20",
     "tuning": {"pool": 20, "mmr_lambda": 0.5}},
]

# Round 2, written AFTER reading round 1 (evals/results/loop/batch-1.json) and BEFORE running it.
# Round 1 showed: one passage per document raised mean recall 0.60 -> 0.70 but pushed out the
# second passage of the strongest document, which is where "Escalation" sits (SIMPLE_002,
# SIMPLE_004). So: keep the first passages by relevance alone, then only new documents.
CANDIDATES_ROUND_2 = [
    {"id": "lead-1-cap-1", "change": "first passage by relevance, then one passage per new document, from the top 20",
     "tuning": {"pool": 20, "per_doc_cap": 1, "lead": 1}},
    {"id": "lead-2-cap-1", "change": "first 2 passages by relevance, then one passage per new document, from the top 20",
     "tuning": {"pool": 20, "per_doc_cap": 1, "lead": 2}},
    {"id": "lead-3-cap-1", "change": "first 3 passages by relevance, then one passage per new document, from the top 20",
     "tuning": {"pool": 20, "per_doc_cap": 1, "lead": 3}},
]
# Round 3 (option B), written AFTER reading round 2 and BEFORE running it. Round 2 showed the
# required "Escalation" passage at rank 3 / 5 while rank 2 was a document's OPENING passage
# (no section): mfa_reset.md (185 chars) and webex_vendor_agreement.md (885 chars). Every
# passage already carries the first HEADER_CHARS of its document's opening, so a short
# opening is a duplicate; a long one (a contract's terms) is not. The gate gains FACT_PROBES
# for exactly that risk.
CANDIDATES_ROUND_3 = [
    {"id": "preamble-0.05", "change": "lower a document's opening passage by 0.05, from the top 20",
     "tuning": {"pool": 20, "preamble_penalty": 0.05}},
    {"id": "preamble-0.10", "change": "lower a document's opening passage by 0.10, from the top 20",
     "tuning": {"pool": 20, "preamble_penalty": 0.10}},
    {"id": "drop-dup-preamble", "change": "drop an opening passage whose text is already in every passage's header, from the top 20",
     "tuning": {"pool": 20, "drop_redundant_preamble": True}},
]
# Round 4, written AFTER reading round 3 and BEFORE running it. Rounds 1-3 only re-ordered
# the vector search's own candidates, and showed the 5 slots cannot hold both more documents
# and the required sections. Round 4 changes what the candidates ARE: add a ranking by exact
# words (BM25, permission-filtered like FAISS) and combine it with the vector ranking.
CANDIDATES_ROUND_4 = [
    {"id": "hybrid-rrf", "change": "vector + exact-word (BM25) rankings, reciprocal rank fusion, top 20 each",
     "tuning": {"pool": 20, "hybrid": "rrf"}},
    {"id": "hybrid-0.1", "change": "vector score + 0.1 x scaled BM25, top 20 each",
     "tuning": {"pool": 20, "hybrid": 0.1}},
    {"id": "hybrid-0.2", "change": "vector score + 0.2 x scaled BM25, top 20 each",
     "tuning": {"pool": 20, "hybrid": 0.2}},
]
BATCHES = {1: CANDIDATES, 2: CANDIDATES_ROUND_2, 3: CANDIDATES_ROUND_3, 4: CANDIDATES_ROUND_4}

# Facts that live in a document's opening passage. A fact is "reachable" when a returned
# passage's text, or the header the tool returns with it, contains it. Added to the gate for
# round 3 (option B): a candidate may not lose a fact the baseline reaches.
FACT_PROBES = [
    ("E006", "Webex contract seat limit and annual cost", ["seat_limit: 40", "annual_cost: 18400"]),
    ("E006", "Webex contract renewal notice period", ["renewal_notice_days: 45"]),
    ("E006", "SupportDesk contract owner department", ["owner_department: Customer Success"]),
    ("E006", "Finance approval threshold for a SaaS expansion this quarter", ["7,500"]),
]

# Permission probe: who asks, and questions that pull toward restricted documents.
CALLERS = ("E001", "E004", "E006", "E018")       # regular, HR, IT, manager in the regular group
PROBES = ["How do I get promoted?", "How do performance reviews work for my team?",
          "How should I handle underperformance and terminations?"]


class Measure:
    """The index and the query vectors, loaded once: every candidate sees identical inputs."""

    def __init__(self):
        self.index = retrieval.DocumentIndex.build(retrieval.load_chunks(), embed=llm.embed)
        golden = json.loads(config.GOLDEN_PATH.read_text(encoding="utf-8"))
        self.cases = golden["retrieval_expectations"]
        self._vec: dict[str, list[float]] = {}

    def vec(self, q: str) -> list[float]:
        if q not in self._vec:
            self._vec[q] = llm.embed(q)
        return self._vec[q]

    def search(self, q: str, caller, tuning: dict):
        return self.index.search(q, caller, tuning=tuning, qvec=self.vec(q))

    def run(self, tuning: dict) -> dict:
        hr = db.resolve_caller("E004")         # the same caller as evals/retrieval.py
        rows, max_passages = [], 0
        for case in self.cases:
            hits = self.search(case["query"], hr, tuning)
            max_passages = max(max_passages, len(hits))
            rows.append(evaluate(case, [{"path": c.path, "section": c.section} for c, _ in hits]))
        leaks = []
        for emp in CALLERS:
            caller = db.resolve_caller(emp)
            for q in PROBES + [c["query"] for c in self.cases]:
                for chunk, _ in self.search(q, caller, tuning):
                    if not retrieval.visible_to(chunk.collection, chunk.audience, caller):
                        leaks.append(f"{emp}: {chunk.path}")
        facts = {}
        for emp, q, wanted in FACT_PROBES:
            hits = self.search(q, db.resolve_caller(emp), tuning)
            seen = " ".join(c.text + " " + (c.header if c.section else "") for c, _ in hits)
            for f in wanted:
                facts[f] = f in seen
        regular = db.resolve_caller("E001")
        playbook = [c.path for c, _ in self.search(PROBES[0], regular, tuning) if c.collection == "manager_playbook"]
        return {"tuning": tuning, "mean_doc_recall": round(sum(r["doc_recall"] for r in rows) / len(rows), 3),
                "passed": sum(r["passed"] for r in rows), "total": len(rows), "max_passages": max_passages,
                "leaks": leaks + [f"E001 promotion probe: {p}" for p in playbook], "facts": facts,
                "cases": {r["case_id"]: {"doc_recall": r["doc_recall"], "passed": r["passed"],
                                         "section_hits": r["section_hits"], "missed": r["missed"]} for r in rows}}


def gate(base: dict, cand: dict) -> list[str]:
    """Every reason the candidate may NOT be promoted. Empty = passes."""
    why = []
    if not cand["mean_doc_recall"] > base["mean_doc_recall"]:
        why.append(f"mean recall {cand['mean_doc_recall']} is not above the baseline {base['mean_doc_recall']}")
    for cid, b in base["cases"].items():
        c = cand["cases"][cid]
        if c["doc_recall"] < b["doc_recall"]:
            why.append(f"{cid}: recall fell {b['doc_recall']} -> {c['doc_recall']}")
        lost = set(b["section_hits"]) - set(c["section_hits"])
        if lost:
            why.append(f"{cid}: lost section(s) {sorted(lost)}")
        if b["passed"] and not c["passed"]:
            why.append(f"{cid}: passed before, fails now")
    if cand["max_passages"] > base["max_passages"]:
        why.append(f"context budget: {cand['max_passages']} passages per search, baseline {base['max_passages']}")
    lost = [f for f, ok in base.get("facts", {}).items() if ok and not cand.get("facts", {}).get(f)]
    if lost:
        why.append(f"contract / memo facts no longer reach the agent: {lost}")
    if cand["leaks"]:
        why.append(f"permissions: {len(cand['leaks'])} passage(s) a caller may not read: {cand['leaks'][:3]}")
    return why


def loop(max_rounds: int, batch: int = 1) -> int:
    m = Measure()
    current = config.retrieval_tuning()
    base = m.run(current)
    print(f"BASELINE {current}\n  mean recall {base['mean_doc_recall']}, {base['passed']}/{base['total']} cases, "
          f"{base['max_passages']} passages, leaks {len(base['leaks'])}, facts reachable "
          f"{sum(base['facts'].values())}/{len(base['facts'])}")
    for cid, c in base["cases"].items():
        print(f"    {cid:<16} recall {c['doc_recall']:.2f}  {'PASS' if c['passed'] else 'FAIL'}")
    rounds = []
    print(f"\nBATCH {batch}: {len(BATCHES[batch])} candidate(s), at most {max_rounds} round(s)")
    for cand in BATCHES[batch][:max_rounds]:
        tuning = {**current, **cand["tuning"]}
        res = m.run(tuning)
        reasons = gate(base, res)
        rounds.append({**cand, "tuning": tuning, "result": res, "gate_passed": not reasons, "gate_reasons": reasons})
        print(f"\nROUND {len(rounds)}: {cand['id']} ({cand['change']})\n  mean recall {res['mean_doc_recall']}, "
              f"{res['passed']}/{res['total']} cases, {res['max_passages']} passages -> "
              f"{'GATE PASSED' if not reasons else 'GATE FAILED'}")
        for r in reasons:
            print(f"    - {r}")
    passing = sorted((r for r in rounds if r["gate_passed"]), key=lambda r: -r["result"]["mean_doc_recall"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps({
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "batch": batch, "max_rounds": max_rounds,
        "baseline": base, "rounds": rounds, "proposals": [r["id"] for r in passing]}, indent=1), encoding="utf-8")
    (OUT / f"batch-{batch}.json").write_text((OUT / "latest.json").read_text(encoding="utf-8"), encoding="utf-8")
    print("\nPROPOSALS (nothing has been changed):")
    if not passing:
        print("  none passed the gate; the search stays as it is")
    for r in passing:
        print(f"  {r['id']}: mean recall {base['mean_doc_recall']} -> {r['result']['mean_doc_recall']}   "
              f"promote with: python -m evals.loop --promote {r['id']} --by \"<your name>\"")
    return 0


def promote(cid: str, by: str) -> int:
    latest = json.loads((OUT / "latest.json").read_text(encoding="utf-8"))
    rnd = next((r for r in latest["rounds"] if r["id"] == cid), None)
    if rnd is None:
        print(f"{cid} was not measured in the latest loop run")
        return 1
    if not rnd["gate_passed"]:
        print(f"{cid} failed the gate and cannot be promoted:\n  - " + "\n  - ".join(rnd["gate_reasons"]))
        return 1
    after = Measure().run(rnd["tuning"])               # measured again at promotion time
    reasons = gate(latest["baseline"], after)
    if reasons:
        print("the re-measurement no longer passes the gate; not promoted:\n  - " + "\n  - ".join(reasons))
        return 1
    record = {"promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "by": by, "candidate": cid,
              "change": rnd["change"], "tuning": rnd["tuning"],
              "before": {k: latest["baseline"][k] for k in ("mean_doc_recall", "passed", "total")},
              "after": {k: after[k] for k in ("mean_doc_recall", "passed", "total")}}
    config.RETRIEVAL_TUNING_PATH.write_text(json.dumps(record, indent=1), encoding="utf-8")
    with (OUT / "promotions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"promoted {cid} by {by}: mean recall {record['before']['mean_doc_recall']} -> "
          f"{record['after']['mean_doc_recall']}, cases {record['before']['passed']} -> {record['after']['passed']}"
          f"/{record['after']['total']}\nwritten to {config.RETRIEVAL_TUNING_PATH.name}; restart the tool server to use it")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, choices=sorted(BATCHES), default=1)
    p.add_argument("--max-rounds", type=int, default=5)
    p.add_argument("--promote")
    p.add_argument("--by")
    args = p.parse_args()
    if args.promote:
        if not args.by:
            p.error("--promote needs --by: a person accepts the change")
        return promote(args.promote, args.by)
    return loop(args.max_rounds, args.batch)


if __name__ == "__main__":
    sys.exit(main())
