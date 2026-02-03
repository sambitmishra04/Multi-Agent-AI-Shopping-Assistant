"""
CLI entry point — run the pipeline directly from the command line.

Usage:
    python main.py --query "best smartphones under 20000"
    python main.py --query "best laptops under 50000" --json
"""

import argparse
import json
import sys

# Ensure project root is in path for module imports
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.config import config
from utils.logger import get_logger

logger = get_logger("main")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent AI Shopping Assistant — CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "best smartphones under 20000"
  python main.py --query "best wireless earbuds under 3000" --json
        """,
    )
    parser.add_argument(
        "--query",
        "-q",
        required=True,
        help='Natural language shopping query (e.g. "best phones under 20000")',
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as formatted JSON",
    )
    parser.add_argument(
        "--use-crewai",
        action="store_true",
        default=False,
        help="Run via CrewAI manager agent (slower, more verbose)",
    )
    args = parser.parse_args()

    # Validate environment
    try:
        config.validate()
    except EnvironmentError as e:
        print(f"\n❌ Configuration error: {e}\n")
        sys.exit(1)

    print(f"\n🛒 Multi-Agent AI Shopping Assistant")
    print(f"   Query: {args.query}")
    print(f"   Mode: {'CrewAI Manager' if args.use_crewai else 'Pipeline'}\n")

    try:
        if args.use_crewai:
            from agents.manager_agent import run_manager
            result = run_manager(args.query)
        else:
            from workflows.pipeline import run_pipeline
            result = run_pipeline(args.query)

        if args.json:
            print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        else:
            _pretty_print(result)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        print(f"\n❌ Error: {e}\n")
        sys.exit(1)


def _pretty_print(result) -> None:
    """Pretty-print recommendation output to terminal."""
    best = result.best_product
    print("=" * 60)
    print(f"🏆 BEST RECOMMENDATION: {best.name}")
    print("=" * 60)
    print(f"  💰 Price       : ₹{best.price:,}")
    print(f"  ⭐ Rating      : {best.rating}/5")
    print(f"  🎯 Score       : {best.final_score:.3f}")
    print(f"  📚 Sources     : {best.source_count}")
    print(f"  🎯 Confidence  : {result.confidence_score * 100:.1f}%")
    print()

    if best.pros:
        print("  ✅ Pros:")
        for p in best.pros[:5]:
            print(f"     • {p}")

    if best.cons:
        print("  ❌ Cons:")
        for c in best.cons[:3]:
            print(f"     • {c}")

    if best.specs:
        print("  📋 Specs:")
        for k, v in list(best.specs.items())[:5]:
            print(f"     {k}: {v}")

    print()
    print("🧠 REASONING")
    print("-" * 60)
    print(result.reasoning)
    print()

    if result.alternatives:
        print("🥈 ALTERNATIVES")
        print("-" * 60)
        for i, alt in enumerate(result.alternatives[:3], 2):
            print(f"  #{i} {alt.name} — ₹{alt.price:,} · ⭐{alt.rating}/5")
        print()

    print("📚 SOURCES")
    print("-" * 60)
    for src in result.sources:
        print(f"  • {src}")
    print()


if __name__ == "__main__":
    main()
