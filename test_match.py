import sys
import json
import argparse
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

from core.matcher import TarpSpaceMatcher

DEMO_QUERIES = [
    "I need a React developer for a 3-month fintech contract",
    "Looking for a machine learning study partner",
    "I am an angel investor interested in African healthtech startups",
    "Need a co-founder for a logistics startup, I handle the tech",
    "Looking for a Python tutor, complete beginner",
    "Afrobeats vocalist looking for a producer to collaborate with",
    "Need help with bookkeeping and Nigerian tax compliance",
    "Looking for a running partner in Victoria Island Lagos",
]


def pretty_print(result: dict):
    print("\n" + "=" * 70)
    print(f"QUERY: {result['query']}")
    print(f"Latency: {result['latency_ms']}ms")
    print("-" * 70)

    validated = result["validated"]
    matches     = [v for v in validated if v.get("match") is True]
    non_matches = [v for v in validated if v.get("match") is False]
    unknown     = [v for v in validated if v.get("match") is None]

    if matches:
        print(f"\nMATCHES ({len(matches)}):")
        for m in matches:
            print(f"\n  [{m['id']}] {m['name']}  |  {m['category']}")
            print(f"  Score:  {m['score']:.2f}  (vector: {m['vector_score']:.3f})")
            print(f"  Reason: {m['reason']}")
            if m.get("caveat"):
                print(f"  Caveat: {m['caveat']}")
            mandate = m['mandate']
            print(f"  Mandate: {mandate[:120]}..." if len(mandate) > 120 else f"  Mandate: {mandate}")

    if non_matches:
        print(f"\nNOT A MATCH ({len(non_matches)}):")
        for m in non_matches:
            print(f"  [{m['id']}] {m['name']}  -  {m['reason']}")

    if unknown:
        print(f"\nVECTOR-ONLY ({len(unknown)}):")
        for m in unknown:
            print(f"  [{m['id']}] {m['name']}  |  similarity: {m['vector_score']:.3f}")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mandate", nargs="?", default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    print("Loading matcher...")
    matcher = TarpSpaceMatcher()

    if args.demo:
        for query in DEMO_QUERIES:
            result = matcher.match(query, top_k=args.top_k)
            print(json.dumps(result, indent=2) if args.json else pretty_print(result))
        return

    mandate = args.mandate or input("Enter mandate: ").strip()
    if not mandate:
        print("No mandate provided.")
        sys.exit(1)

    result = matcher.match(mandate, top_k=args.top_k)
    print(json.dumps(result, indent=2) if args.json else pretty_print(result))


if __name__ == "__main__":
    main()
