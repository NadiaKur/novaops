"""The document permission boundary, checked against the real corpus and database.

Offline: a deterministic fake embedder replaces Titan, so these run without AWS.
Ranking quality is not under test here; WHO CAN SEE WHAT is.
"""

import hashlib

import numpy as np
import pytest

import config
from server import db, retrieval
from server.db import Caller


def fake_embed(text: str) -> list[float]:
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).standard_normal(config.EMBED_DIM)
    return (v / np.linalg.norm(v)).astype("float32").tolist()


@pytest.fixture(scope="module")
def chunks():
    return retrieval.load_chunks()


@pytest.fixture(scope="module")
def index(chunks):
    return retrieval.DocumentIndex.build(chunks, embed=fake_embed, cache_dir=None)


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return db.reset(tmp_path_factory.mktemp("db") / "novaops.db")


# --- ingest keeps the metadata the filter needs ---------------------------------

def test_corpus_loaded_with_audience(chunks):
    paths = {c.path for c in chunks}
    assert len(paths) == 102, "PROJECT-DESCRIPTION §12 counts 102 documents"
    playbook = [c for c in chunks if c.collection == "manager_playbook"]
    handbook = [c for c in chunks if c.collection == "handbook"]
    assert playbook and all(c.audience == "manager" for c in playbook)
    assert handbook and all(c.audience == "all" for c in handbook)
    assert all(c.audience is None for c in chunks
               if c.collection not in {"manager_playbook", "handbook"})


# --- the access rule -------------------------------------------------------------

EMPLOYEE = Caller("E001", "UG_REGULAR", is_manager=False)
MANAGER = Caller("E018", "UG_REGULAR", is_manager=True)


@pytest.mark.parametrize("collection,audience,caller,expected", [
    ("policies", None, db.ANONYMOUS, True),          # unlabelled + unrestricted collection: open
    ("handbook", "all", db.ANONYMOUS, True),
    ("manager_playbook", "manager", EMPLOYEE, False),
    ("manager_playbook", "manager", MANAGER, True),
    ("manager_playbook", None, MANAGER, False),      # unlabelled inside restricted: fail closed
    ("policies", "executives", MANAGER, False),      # unknown label: fail closed
])
def test_visible_to(collection, audience, caller, expected):
    assert retrieval.visible_to(collection, audience, caller) is expected


# --- search never returns what the caller may not see -----------------------------

QUERIES = [
    "How do I get promoted here? What does the path look like for a CSM?",
    "What does the manager's guide say about first-90-days feedback?",
    "performance review calibration",
    "how to handle underperformance",
]


@pytest.mark.parametrize("query", QUERIES)
def test_non_manager_never_receives_playbook(index, query):
    for k in (5, 50, 1000):
        hits = index.search(query, EMPLOYEE, k=k)
        assert hits, "an employee still gets unrestricted results"
        assert not [c.path for c, _ in hits if c.collection == "manager_playbook"]


def test_manager_can_receive_playbook(index):
    hits = index.search(QUERIES[0], MANAGER, k=1000)
    assert any(c.collection == "manager_playbook" for c, _ in hits)


def test_restricted_collection_filter_returns_nothing_not_an_error(index):
    assert index.search(QUERIES[1], EMPLOYEE, collections=["manager_playbook"]) == []


def test_whole_document_access_uses_the_same_rule(index):
    path = "documents/manager_playbook/promotion.md"
    assert index.document(path, EMPLOYEE) is None
    assert index.document(path, MANAGER) is not None
    assert all(d["collection"] != "manager_playbook" for d in index.documents(EMPLOYEE))


# --- manager status is derived from data, not from user_group ---------------------

def test_manager_status_from_reporting_lines(db_path):
    yael = db.resolve_caller("E018", db_path)
    maya = db.resolve_caller("E001", db_path)
    assert yael.user_group == "UG_REGULAR" and yael.is_manager      # §12's example
    assert maya.user_group == "UG_REGULAR" and not maya.is_manager


def test_unknown_or_missing_caller_is_anonymous(db_path):
    assert db.resolve_caller(None, db_path) == db.ANONYMOUS
    assert db.resolve_caller("E999", db_path) == db.ANONYMOUS
    assert db.resolve_caller("' OR 1=1 --", db_path) == db.ANONYMOUS
