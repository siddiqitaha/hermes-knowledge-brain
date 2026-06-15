# Hermes — Knowledge Brain

A **model-agnostic memory substrate** for AI agents: a persistent knowledge graph plus a small
cognitive layer — **recall · remember · reason** — that lets an agent accumulate knowledge and query
it on demand, independent of which LLM is driving it.

> Runs on the Python **standard library only** — SQLite for storage, a built-in TF-IDF ranker for
> semantic recall. No external services or models required, so it works anywhere out of the box.

## Why

LLMs are stateless. Hermes gives them durable memory: instead of stuffing everything into the prompt,
the agent **writes** structured knowledge and **reads** it back by relevance. Because the substrate is
model-agnostic, you can swap the underlying LLM (or the embedder) without losing what was learned.

## Concepts

| Store | What it holds |
| --- | --- |
| **Episodes** | Raw, timestamped observations ("the deploy failed because the cert expired") |
| **Facts** | Structured `(subject, predicate, object)` triples — **time-aware**: updating a fact keeps the old one, marked superseded |
| **Entities** | The graph nodes referenced by facts |

## The cognitive layer

```python
from hermes import Brain

brain = Brain("hermes.db")               # persistent (or ":memory:")

brain.remember("The TLS cert for the API expired and broke the deploy.")
brain.remember_fact("api-gateway", "depends_on", "auth-service")
brain.remember_fact("auth-service", "depends_on", "postgres")

brain.recall("why did the deployment fail?")   # semantic search → ranked recollections
brain.reason("api-gateway", depth=2)           # graph traversal → {facts, connected entities}
```

- **recall(query)** — relevance-ranked search across episodes + current facts.
- **remember / remember_fact** — durable writes; fact updates supersede (never lose history).
- **reason(entity, depth)** — walk the graph N hops from an entity and return its neighbourhood.

## Run the demo

```bash
python demo.py
```
Seeds sample knowledge (including a superseded ownership fact) and shows recall + reason.

## CLI

```bash
pip install -e .
hermes remember "We migrated the vector store to a graph DB."
hermes fact rag-pipeline uses vector-store
hermes recall "what changed about the vector store?"
hermes reason rag-pipeline --depth 2
hermes stats
```

## Model-agnostic by design

`hermes/embed.py` implements `rank(query, docs)` with TF-IDF. Swap it for sentence-transformers or
Ollama embeddings and nothing else changes — the cognitive layer is decoupled from the model.

## Tests

```bash
pip install pytest && pytest
```

## License

MIT
