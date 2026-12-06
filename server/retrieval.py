"""Document retrieval with a permission boundary (server side).

Ingest:  every .md under documents/ -> front matter parsed and KEPT on every chunk
         (`audience`, `last_updated`) -> heading-aware chunks -> Titan embeddings
         -> one FAISS inner-product index. Embeddings are cached under var/index/
         keyed by a content hash, so a restart does not re-embed the corpus.

Search:  the permission filter runs INSIDE the FAISS search (an IDSelector over the
         chunks the caller may see). A restricted chunk is never scored for a caller
         who may not read it, so it cannot reach the model and cannot even influence
         ranking. That is the "retrieval layer, not a refusal afterwards" rule of
         PROJECT-DESCRIPTION §12.

The access rule (`visible_to`) is the ONE place document permissions are decided;
search, get_document and list_documents all call it.
"""

import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

import config
from server.db import Caller

# Collections whose documents are restricted unless labelled otherwise. Inside these,
# a document with a missing or unrecognised `audience` is DENIED (fail closed).
# Outside them, a missing `audience` means "any authenticated reader" (§12: denying
# unlabelled documents would block 70 of the 102 and fail every case).
RESTRICTED_COLLECTIONS = {"manager_playbook"}

MAX_CHUNK_CHARS = 1800
HEADER_CHARS = 300
TOP_K = 5


@dataclass
class Chunk:
    chunk_id: int
    path: str            # e.g. "documents/policies/equipment_policy.md"
    collection: str      # the folder: policies, it_kb, handbook, manager_playbook, ...
    title: str
    section: str         # the "## " heading the chunk sits under ("" for the preamble)
    audience: str | None
    last_updated: str | None
    text: str
    header: str = ""     # the document's opening lines (Owner, Effective date, ...), on every chunk

    @property
    def citation(self) -> str:
        return f"{self.path}#{self.section}" if self.section else self.path


def visible_to(collection: str, audience: str | None, caller: Caller) -> bool:
    """Whether `caller` may read a document. The only access rule in the project."""
    if audience == "all":
        return True
    if audience == "manager":
        return caller.is_manager
    if audience is None and collection not in RESTRICTED_COLLECTIONS:
        return True
    return False  # unknown label, or unlabelled inside a restricted collection


# --- ingest -------------------------------------------------------------------

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Split a `---` key: value block off the top of a document."""
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, raw[match.end():]


def _last_updated(meta: dict, body: str) -> str | None:
    """Front matter if present; otherwise the 'Last updated:' / 'Effective date:' /
    'Date:' line most corpora carry in their body. Recency matters: newer guidance
    overrides older (§6.6), so the date travels with every chunk."""
    if meta.get("last_updated"):
        return meta["last_updated"]
    match = re.search(r"^(?:Last updated|Effective date|Date):\s*(\d{4}-\d{2}-\d{2})", body, re.M | re.I)
    return match.group(1) if match else None


def _split_long(text: str, limit: int) -> list[str]:
    """Split an over-long section on paragraph boundaries."""
    parts, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def chunk_document(path: str, collection: str, meta: dict, body: str) -> list[dict]:
    """Heading-aware chunks: one per '## ' section, long sections split by paragraph.
    Most documents are under 2 KB and become one or two chunks; the handbook and
    manager playbook (up to 42 KB) are where the splitting matters."""
    title_match = re.search(r"^# (.+)$", body, re.M)
    title = title_match.group(1).strip() if title_match else Path(path).stem
    audience = meta.get("audience") or None
    updated = _last_updated(meta, body)

    sections, heading, lines = [], "", []
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))

    chunks = []
    for section, text in sections:
        if not text or text == f"# {title}":
            continue
        for piece in _split_long(text, MAX_CHUNK_CHARS):
            chunks.append(dict(path=path, collection=collection, title=title, section=section,
                               audience=audience, last_updated=updated, text=piece))
    return chunks


def load_chunks(docs_dir: Path = config.DOCS_DIR) -> list[Chunk]:
    chunks = []
    for file in sorted(docs_dir.rglob("*.md")):
        raw = file.read_text(encoding="utf-8")
        meta, body = parse_front_matter(raw)
        rel = file.relative_to(docs_dir.parent).as_posix()      # documents/<collection>/<name>.md
        collection = file.parent.name
        doc_chunks = chunk_document(rel, collection, meta, body)
        # A passage from deep in a document still says who owns it and when it took effect.
        header = next((c["text"] for c in doc_chunks if not c["section"]), "")[:HEADER_CHARS]
        for c in doc_chunks:
            chunks.append(Chunk(chunk_id=len(chunks), header=header, **c))
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """What gets embedded: the text, prefixed with where it comes from."""
    where = f"{chunk.title} - {chunk.section}" if chunk.section else chunk.title
    return f"{where}\n\n{chunk.text}"


# --- re-ranking (tuned by the improvement loop, Milestone 8) ---------------------

def rerank(hits: list[tuple[int, float]], k: int, chunks: list[Chunk], vectors: np.ndarray,
           per_doc_cap: int | None = None, mmr_lambda: float | None = None,
           lead: int = 0) -> list[tuple[int, float]]:
    """Choose k of the (already permitted) hits, best first.
    per_doc_cap: at most this many passages from one document.
    mmr_lambda:  maximal marginal relevance; 1.0 = relevance only, lower = more diverse.
    lead:        the first `lead` passages by relevance alone; per_doc_cap applies after them
                 (their documents count toward the cap).
    With neither, this is the plain top-k."""
    chosen: list[tuple[int, float]] = []
    per_doc: dict[str, int] = {}
    remaining = list(hits)
    while remaining and len(chosen) < k:
        if mmr_lambda is None or not chosen:
            best = remaining[0]
        else:
            picked = vectors[[i for i, _ in chosen]]
            best = max(remaining, key=lambda h: mmr_lambda * h[1]
                       - (1 - mmr_lambda) * float(np.max(picked @ vectors[h[0]])))
        remaining.remove(best)
        path = chunks[best[0]].path
        if per_doc_cap is not None and len(chosen) >= lead and per_doc.get(path, 0) >= per_doc_cap:
            continue
        per_doc[path] = per_doc.get(path, 0) + 1
        chosen.append(best)
    return chosen


_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by can do does for from how i in is it my of on or the this to what when "
            "where which who why with you your".split())


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class Lexical:
    """BM25 over the same chunk texts that are embedded (title, section, text)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(embedding_text(c))) for c in chunks]
        self.len = [sum(tf.values()) for tf in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for tf in self.tf for w in tf)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def top(self, query: str, allowed: list[int], n: int) -> list[tuple[int, float]]:
        q = [w for w in tokens(query) if w in self.idf]
        scored = []
        for i in allowed:
            tf, s = self.tf[i], 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scored.append((i, s))
        return sorted(scored, key=lambda h: -h[1])[:n]


def fuse(vector: list[tuple[int, float]], lexical: list[tuple[int, float]], mode) -> list[tuple[int, float]]:
    """Combine the two rankings. "rrf": reciprocal rank fusion (k=60). A number w:
    vector score + w * lexical score scaled to the best lexical hit (missing = 0)."""
    if mode == "rrf":
        fused: dict[int, float] = {}
        for ranking in (vector, lexical):
            for rank, (i, _) in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank + 1)
        return sorted(fused.items(), key=lambda h: -h[1])
    w = float(mode)
    best = lexical[0][1] if lexical else 1.0
    lex = {i: s / best for i, s in lexical}
    vec = dict(vector)
    ids = set(vec) | set(lex)
    floor = min(vec.values()) if vec else 0.0        # a lexical-only hit gets the weakest vector score seen
    return sorted(((i, vec.get(i, floor) + w * lex.get(i, 0.0)) for i in ids), key=lambda h: -h[1])


def adjust_preambles(hits: list[tuple[int, float]], chunks: list[Chunk], penalty: float | None,
                     drop_redundant: bool | None) -> list[tuple[int, float]]:
    """A document's opening passage (no section) competes for the same slots as its sections.
    drop_redundant: drop it when its whole text fits in the header every passage of the
    document already carries (nothing is lost). penalty: lower its score. Neither: unchanged."""
    out = []
    for i, s in hits:
        c = chunks[i]
        if not c.section:
            if drop_redundant and len(c.text) <= HEADER_CHARS:
                continue
            if penalty:
                s -= penalty
        out.append((i, s))
    return sorted(out, key=lambda h: -h[1])


# --- index --------------------------------------------------------------------

class DocumentIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed: Callable[[str], list[float]]):
        self.chunks = chunks
        self.embed = embed
        self.vectors = vectors
        self._lexical: "Lexical | None" = None
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @classmethod
    def build(cls, chunks: list[Chunk], embed: Callable[[str], list[float]],
              cache_dir: Path | None = config.INDEX_DIR, workers: int = 8) -> "DocumentIndex":
        texts = [embedding_text(c) for c in chunks]
        digest = hashlib.sha256(
            json.dumps([config.EMBED_MODEL_ID, texts]).encode("utf-8")
        ).hexdigest()
        vectors = None
        if cache_dir is not None:
            cached = cache_dir / f"{digest[:16]}.npy"
            if cached.exists():
                vectors = np.load(cached)
        if vectors is None:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                vectors = np.array(list(pool.map(embed, texts)), dtype="float32")
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(cache_dir / f"{digest[:16]}.npy", vectors)
                (cache_dir / f"{digest[:16]}.chunks.json").write_text(
                    json.dumps([asdict(c) for c in chunks], indent=1), encoding="utf-8")
        return cls(chunks, vectors, embed)

    def allowed_ids(self, caller: Caller, collections: list[str] | None = None) -> list[int]:
        return [
            c.chunk_id for c in self.chunks
            if visible_to(c.collection, c.audience, caller)
            and (not collections or c.collection in collections)
        ]

    def search(self, query: str, caller: Caller, k: int | None = None,
               collections: list[str] | None = None, tuning: dict | None = None,
               qvec: list[float] | None = None) -> list[tuple[Chunk, float]]:
        """Top passages for `query` that `caller` may read. `tuning` (config.retrieval_tuning,
        promoted from evals/loop.py) may fetch a larger pool and re-rank it; the pool comes
        from the permission-filtered FAISS search, so re-ranking never sees a chunk the
        caller may not read."""
        t = {**config.retrieval_tuning(), **(tuning or {})}
        k = k or t["k"]
        allowed = self.allowed_ids(caller, collections)
        if not allowed:
            return []
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.array(allowed, dtype="int64")))
        q = np.array([qvec if qvec is not None else self.embed(query)], dtype="float32")
        pool = max(k, t["pool"] or k)
        scores, ids = self.index.search(q, min(pool, len(allowed)), params=params)
        hits = [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        if t.get("hybrid") is not None:
            if self._lexical is None:
                self._lexical = Lexical(self.chunks)
            # Lexical scores only over `allowed`: the same permission boundary as FAISS.
            lex = self._lexical.top(query, allowed, pool)
            hits = fuse(hits, lex, t["hybrid"])
        hits = adjust_preambles(hits, self.chunks, t.get("preamble_penalty"), t.get("drop_redundant_preamble"))
        return [(self.chunks[i], s) for i, s in rerank(hits, k, self.chunks, self.vectors,
                                                        t["per_doc_cap"], t["mmr_lambda"], t.get("lead") or 0)]

    # Whole-document access goes through the same rule.
    def document(self, path: str, caller: Caller) -> list[Chunk] | None:
        """All chunks of one document, or None if it does not exist OR the caller may
        not read it (the two are deliberately indistinguishable to the caller)."""
        chunks = [c for c in self.chunks if c.path == path]
        if not chunks or not visible_to(chunks[0].collection, chunks[0].audience, caller):
            return None
        return chunks

    def documents(self, caller: Caller, collection: str = "") -> list[dict]:
        seen = {}
        for c in self.chunks:
            if c.path in seen or (collection and c.collection != collection):
                continue
            if visible_to(c.collection, c.audience, caller):
                seen[c.path] = {"path": c.path, "collection": c.collection, "title": c.title,
                                "last_updated": c.last_updated}
        return list(seen.values())
