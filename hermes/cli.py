"""`hermes` CLI — interact with a persistent brain from the shell."""
from __future__ import annotations

import argparse
import json

from .brain import Brain

DEFAULT_DB = "hermes.db"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes", description="Hermes knowledge brain")
    parser.add_argument("--db", default=DEFAULT_DB, help="sqlite path (default hermes.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("remember", help="store an observation")
    p.add_argument("text")
    p.add_argument("--source")

    p = sub.add_parser("fact", help="store a triple: subject predicate object")
    p.add_argument("subject"); p.add_argument("predicate"); p.add_argument("object")
    p.add_argument("--source")

    p = sub.add_parser("recall", help="semantic recall")
    p.add_argument("query"); p.add_argument("-k", type=int, default=5)

    p = sub.add_parser("reason", help="explore an entity's neighbourhood")
    p.add_argument("entity"); p.add_argument("--depth", type=int, default=1)

    sub.add_parser("stats", help="show counts")

    args = parser.parse_args(argv)
    brain = Brain(args.db)

    if args.command == "remember":
        print("stored episode", brain.remember(args.text, args.source))
    elif args.command == "fact":
        print("stored fact", brain.remember_fact(args.subject, args.predicate, args.object, args.source))
    elif args.command == "recall":
        for r in brain.recall(args.query, args.k):
            print(f"  [{r.kind:7} {r.score:.3f}] {r.text}")
    elif args.command == "reason":
        print(json.dumps(brain.reason(args.entity, args.depth), indent=2))
    elif args.command == "stats":
        print(json.dumps(brain.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
