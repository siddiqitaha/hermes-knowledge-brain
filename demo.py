#!/usr/bin/env python3
"""Seed a brain with sample knowledge and show recall / remember / reason."""
from hermes import Brain


def main() -> None:
    brain = Brain(":memory:")  # in-memory for the demo

    # Episodes — raw observations.
    brain.remember("The deploy failed because the TLS certificate for the API had expired.")
    brain.remember("We migrated the vector store from Qdrant to a managed graph database.")
    brain.remember("Standup: the team agreed to ship the RAG pipeline behind a feature flag.")

    # Facts — structured, time-aware triples.
    brain.remember_fact("api-gateway", "depends_on", "auth-service")
    brain.remember_fact("auth-service", "depends_on", "postgres")
    brain.remember_fact("rag-pipeline", "uses", "vector-store")
    brain.remember_fact("rag-pipeline", "owned_by", "platform-team")

    # Time-aware update: ownership changes — old fact is kept but superseded.
    brain.remember_fact("rag-pipeline", "owned_by", "ml-team")

    print("== stats ==")
    print(brain.stats())

    print("\n== recall: 'why did the deployment break?' ==")
    for r in brain.recall("why did the deployment break?"):
        print(f"  [{r.kind} {r.score}] {r.text}")

    print("\n== recall: 'what does the rag pipeline depend on?' ==")
    for r in brain.recall("rag pipeline vector store"):
        print(f"  [{r.kind} {r.score}] {r.text}")

    print("\n== reason: neighbourhood of 'api-gateway' (depth 2) ==")
    result = brain.reason("api-gateway", depth=2)
    for f in result["facts"]:
        print("  -", f)
    print("  connected:", result["connected"])

    print("\n== current owner of rag-pipeline (superseded fact hidden) ==")
    for r in brain.recall("rag-pipeline owned_by"):
        if "owned_by" in r.text:
            print("  ->", r.text)


if __name__ == "__main__":
    main()
