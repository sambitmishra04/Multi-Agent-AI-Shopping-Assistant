"""Comparison Agent — deduplicates, normalizes, and merges product data."""

from typing import List, Dict, Tuple
from difflib import SequenceMatcher

from schemas.product import Product
from utils.logger import get_logger

logger = get_logger(__name__)

# Similarity threshold above which two products are considered duplicates
_SIMILARITY_THRESHOLD = 0.72


def _normalize_name(name: str) -> str:
    """Lowercase and strip common noise words for comparison."""
    noise = {"the", "best", "new", "latest", "review", "edition"}
    tokens = name.lower().split()
    return " ".join(t for t in tokens if t not in noise).strip()


def _similarity(a: str, b: str) -> float:
    """Return string similarity ratio between two strings."""
    return SequenceMatcher(None, _normalize_name(a), _normalize_name(b)).ratio()


def _merge_products(base: Product, duplicate: Product) -> Product:
    """Merge a duplicate product's data into the base product."""
    # Merge pros/cons (deduplicated)
    merged_pros = list(dict.fromkeys(base.pros + duplicate.pros))
    merged_cons = list(dict.fromkeys(base.cons + duplicate.cons))

    # Merge specs (base takes priority for conflicts)
    merged_specs = {**duplicate.specs, **base.specs}

    # Weighted average rating
    total_sources = base.source_count + duplicate.source_count
    merged_rating = (
        base.rating * base.source_count + duplicate.rating * duplicate.source_count
    ) / total_sources

    merged = base.model_copy(
        update={
            "pros": merged_pros[:8],
            "cons": merged_cons[:5],
            "specs": merged_specs,
            "rating": round(merged_rating, 2),
            "source_count": total_sources,
            "source": base.source,  # keep primary source
        }
    )
    merged.sentiment_score = merged.compute_sentiment()
    return merged


class ComparisonAgent:
    """
    Deduplicates products matched across multiple sources and normalizes values.
    """

    def deduplicate(self, products: List[Product]) -> List[Product]:
        """
        Merge similar products into single entries, preserving source counts.

        Args:
            products: Raw list of products (may contain duplicates).

        Returns:
            Deduplicated, merged product list.
        """
        logger.info(f"Comparison: deduplicating {len(products)} raw products")
        merged: List[Product] = []

        for product in products:
            matched = False
            for i, existing in enumerate(merged):
                if _similarity(product.name, existing.name) >= _SIMILARITY_THRESHOLD:
                    merged[i] = _merge_products(existing, product)
                    matched = True
                    break
            if not matched:
                merged.append(product.model_copy())

        logger.info(f"Comparison: {len(merged)} unique products after deduplication")
        return merged

    def normalize_prices(self, products: List[Product]) -> List[Product]:
        """Filter products with price=0 and add price normalization flag."""
        # Keep products without price (set to median later in scoring)
        prices = [p.price for p in products if p.price > 0]
        if not prices:
            return products
        median_price = sorted(prices)[len(prices) // 2]
        for p in products:
            if p.price == 0:
                p.price = median_price  # fallback
        return products


def run_comparison(products: List[Product]) -> List[Product]:
    """Deduplicate and normalize a list of products."""
    agent = ComparisonAgent()
    unique = agent.deduplicate(products)
    normalized = agent.normalize_prices(unique)
    return normalized
