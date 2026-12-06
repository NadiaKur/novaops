"""The improvement loop's pieces, offline (Milestone 8): the default search is the plain
top-k, the gate refuses what it should, and a candidate that failed the gate cannot be
promoted."""

import json

import numpy as np

from evals import loop
from server.retrieval import Chunk, adjust_preambles, rerank


def _chunks():
    mk = lambda i, path, section, text="x": Chunk(i, path, "it_kb", "t", section, None, None, text)
    return [mk(0, "a.md", "One"), mk(1, "a.md", ""), mk(2, "a.md", "Escalation"), mk(3, "b.md", "Two"),
            mk(4, "c.md", "", "y" * 1000)]


HITS = [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (4, 0.5)]


def test_default_rerank_is_plain_top_k():
    vecs = np.eye(5, dtype="float32")
    assert rerank(HITS, 3, _chunks(), vecs) == HITS[:3]


def test_per_doc_cap_and_lead():
    vecs = np.eye(5, dtype="float32")
    assert [i for i, _ in rerank(HITS, 3, _chunks(), vecs, per_doc_cap=1)] == [0, 3, 4]
    assert [i for i, _ in rerank(HITS, 3, _chunks(), vecs, per_doc_cap=1, lead=2)] == [0, 1, 3]


def test_preamble_adjustments():
    ch = _chunks()
    assert 1 not in [i for i, _ in adjust_preambles(HITS, ch, None, True)]      # short opening: duplicate of the header
    assert 4 in [i for i, _ in adjust_preambles(HITS, ch, None, True)]          # long opening: kept
    assert [i for i, _ in adjust_preambles(HITS, ch, 0.25, False)][:3] == [0, 2, 3]


def _result(mean, recall, sections, passed, passages=5, leaks=(), facts=None):
    return {"mean_doc_recall": mean, "max_passages": passages, "leaks": list(leaks),
            "facts": facts or {"seat_limit: 40": True},
            "cases": {"C1": {"doc_recall": recall, "section_hits": sections, "passed": passed}}}


def test_gate():
    base = _result(0.6, 0.6, ["Escalation"], True)
    assert loop.gate(base, _result(0.7, 0.7, ["Escalation"], True)) == []
    assert any("not above" in r for r in loop.gate(base, _result(0.6, 0.6, ["Escalation"], True)))
    assert any("lost section" in r for r in loop.gate(base, _result(0.7, 0.7, [], True)))
    assert any("context budget" in r for r in loop.gate(base, _result(0.7, 0.7, ["Escalation"], True, passages=8)))
    assert any("permissions" in r for r in loop.gate(base, _result(0.7, 0.7, ["Escalation"], True, leaks=["E001: x"])))
    assert any("facts" in r for r in loop.gate(base, _result(0.7, 0.7, ["Escalation"], True,
                                                               facts={"seat_limit: 40": False})))


def test_failed_candidate_cannot_be_promoted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(loop, "OUT", tmp_path)
    (tmp_path / "latest.json").write_text(json.dumps({"baseline": {}, "rounds": [
        {"id": "x", "gate_passed": False, "gate_reasons": ["mean recall 0.6 is not above the baseline 0.6"],
         "tuning": {}}]}), encoding="utf-8")
    assert loop.promote("x", "someone") == 1
    assert "failed the gate" in capsys.readouterr().out


def test_lexical_scores_only_allowed_chunks():
    from server.retrieval import Lexical, fuse
    ch = _chunks()
    lex = Lexical(ch)
    assert {i for i, _ in lex.top("escalation", [0, 1, 3], 10)} <= {0, 1, 3}   # chunk 2 matches, but is not allowed
    assert [i for i, _ in fuse([(0, 0.9), (3, 0.5)], [(3, 2.0)], "rrf")][0] == 3
