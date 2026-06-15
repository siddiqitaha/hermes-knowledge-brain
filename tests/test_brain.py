from hermes import Brain


def test_recall_finds_relevant_episode():
    b = Brain(":memory:")
    b.remember("The TLS certificate for the API expired and broke the deploy.")
    b.remember("Lunch options were discussed at standup.")
    top = b.recall("why did the deployment fail?", k=1)
    assert top and "certificate" in top[0].text.lower()


def test_facts_are_time_aware():
    b = Brain(":memory:")
    b.remember_fact("rag", "owned_by", "platform-team")
    b.remember_fact("rag", "owned_by", "ml-team")     # supersedes
    s = b.stats()
    assert s["facts"] == 1 and s["superseded_facts"] == 1
    current = [r.text for r in b.recall("rag owned_by") if "owned_by" in r.text]
    assert any("ml-team" in t for t in current)
    assert all("platform-team" not in t for t in current)


def test_reason_traverses_graph():
    b = Brain(":memory:")
    b.remember_fact("api", "depends_on", "auth")
    b.remember_fact("auth", "depends_on", "db")
    out = b.reason("api", depth=2)
    assert "db" in out["connected"]
    assert "auth depends_on db" in out["facts"]
