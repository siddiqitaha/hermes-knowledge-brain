"""The cognitive layer: remember, recall, reason — over a knowledge graph."""
from __future__ import annotations

from dataclasses import dataclass

from . import store
from .embed import rank


@dataclass
class Recollection:
    kind: str          # "episode" | "fact"
    text: str
    score: float
    when: str


class Brain:
    def __init__(self, path: str = ":memory:"):
        self.conn = store.connect(path)

    # -- write ---------------------------------------------------------------
    def remember(self, text: str, source: str | None = None) -> int:
        """Store a raw, timestamped observation."""
        cur = self.conn.execute(
            "INSERT INTO episodes(text, source) VALUES (?, ?)", (text, source)
        )
        self.conn.commit()
        return cur.lastrowid

    def _ensure_entity(self, name: str, kind: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO entities(name, kind) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET kind=COALESCE(excluded.kind, entities.kind)",
            (name, kind),
        )

    def remember_fact(self, subject: str, predicate: str, object: str,
                      source: str | None = None) -> int:
        """Store a structured triple. Supersedes any current (subject, predicate)
        fact — the old one is kept but marked invalid (time-aware update)."""
        self.conn.execute(
            "UPDATE facts SET valid=0 WHERE subject=? AND predicate=? AND valid=1",
            (subject, predicate),
        )
        self._ensure_entity(subject)
        self._ensure_entity(object)
        cur = self.conn.execute(
            "INSERT INTO facts(subject, predicate, object, source) VALUES (?, ?, ?, ?)",
            (subject, predicate, object, source),
        )
        self.conn.commit()
        return cur.lastrowid

    # -- read ----------------------------------------------------------------
    def _corpus(self):
        rows = []
        for r in self.conn.execute("SELECT text, created_at FROM episodes"):
            rows.append(("episode", r["text"], r["created_at"]))
        for r in self.conn.execute(
            "SELECT subject, predicate, object, created_at FROM facts WHERE valid=1"
        ):
            rows.append(("fact", f'{r["subject"]} {r["predicate"]} {r["object"]}', r["created_at"]))
        return rows

    def recall(self, query: str, k: int = 5) -> list[Recollection]:
        """Semantic recall across episodes and current facts."""
        corpus = self._corpus()
        docs = [c[1] for c in corpus]
        out = []
        for idx, score in rank(query, docs)[:k]:
            if score <= 0:
                continue
            kind, text, when = corpus[idx]
            out.append(Recollection(kind, text, round(score, 4), when))
        return out

    def reason(self, entity: str, depth: int = 1) -> dict:
        """Return the neighbourhood of an entity: facts where it is subject or
        object, plus the entities one hop away (graph traversal)."""
        seen = {entity}
        frontier = {entity}
        facts: list[tuple] = []
        for _ in range(depth):
            nxt = set()
            for name in frontier:
                for r in self.conn.execute(
                    "SELECT subject, predicate, object FROM facts "
                    "WHERE valid=1 AND (subject=? OR object=?)", (name, name)
                ):
                    triple = (r["subject"], r["predicate"], r["object"])
                    if triple not in facts:
                        facts.append(triple)
                    nxt.update({r["subject"], r["object"]})
            nxt -= seen
            seen |= nxt
            frontier = nxt
        return {
            "entity": entity,
            "facts": [f"{s} {p} {o}" for (s, p, o) in facts],
            "connected": sorted(seen - {entity}),
        }

    # -- introspection -------------------------------------------------------
    def stats(self) -> dict:
        q = lambda sql: self.conn.execute(sql).fetchone()[0]
        return {
            "episodes": q("SELECT COUNT(*) FROM episodes"),
            "facts": q("SELECT COUNT(*) FROM facts WHERE valid=1"),
            "superseded_facts": q("SELECT COUNT(*) FROM facts WHERE valid=0"),
            "entities": q("SELECT COUNT(*) FROM entities"),
        }
