"""
Main pipeline orchestrator — calls each agent function in sequence.

This is the functional core of the system. The CrewAI Manager Agent
wraps this for portfolio presentation, but this module provides
the reliable, testable pipeline logic.
"""

from typing import List
from schemas.product import Product
from schemas.output import RecommendationOutput
from utils.logger import get_logger

logger = get_logger(__name__)


def run_pipeline(query: str) -> RecommendationOutput:
    """
    Execute the full multi-agent pipeline.

    Pipeline stages:
        1. Search Agent  → retrieve blog articles via Tavily
        2. Extraction Agent → extract structured products from content
        3. Comparison Agent → deduplicate and normalize
        4. RAG Agent → build FAISS index, retrieve relevant products
        5. Recommendation Agent → score, rank, and explain

    Args:
        query: Natural language shopping query.

    Returns:
        RecommendationOutput with ranked recommendations.
    """
    from agents.search_agent import run_search
    from agents.extraction_agent import run_extraction
    from agents.comparison_agent import run_comparison
    from agents.rag_agent import run_rag
    from agents.recommendation_agent import run_recommendation

    logger.info(f"Pipeline START — query='{query}'")

    # ── Stage 1: Search ───────────────────────────────────────────────
    logger.info("Pipeline [1/5]: Search Agent")
    articles = run_search(query)
    if not articles:
        raise RuntimeError(
            "Search Agent returned no results. Check your TAVILY_API_KEY."
        )
    source_urls = [a["url"] for a in articles if a.get("url")]

    # ── Stage 2: Extraction ───────────────────────────────────────────
    logger.info("Pipeline [2/5]: Extraction Agent")
    raw_products: List[Product] = run_extraction(articles, query)
    if not raw_products:
        raise RuntimeError(
            "Extraction Agent found no products. Try a more specific query."
        )

    # ── Stage 3: Comparison ───────────────────────────────────────────
    logger.info("Pipeline [3/5]: Comparison Agent")
    unique_products = run_comparison(raw_products)

    # ── Stage 4: RAG ──────────────────────────────────────────────────
    logger.info("Pipeline [4/5]: RAG Agent")
    rag_products = run_rag(unique_products, query)
    # Merge RAG results back with unique list (RAG may reorder/filter)
    rag_names = {p.name for p in rag_products}
    final_products = rag_products + [
        p for p in unique_products if p.name not in rag_names
    ]

    # ── Stage 5: Recommendation ───────────────────────────────────────
    logger.info("Pipeline [5/5]: Recommendation Agent")
    output = run_recommendation(final_products, query, source_urls)

    logger.info(
        f"Pipeline COMPLETE — best='{output.best_product.name}', "
        f"confidence={output.confidence_score:.2f}, "
        f"products={output.total_products_analyzed}"
    )
    return output
