"""Recommendation Agent — scores products and generates final recommendation."""

from typing import List, Tuple
import time
import google.generativeai as genai

from schemas.product import Product
from schemas.output import RecommendationOutput
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)
genai.configure(api_key=config.GOOGLE_API_KEY)

_REASONING_PROMPT = """You are a helpful product recommendation assistant. Based on the analysis below,
write a concise, friendly 3-4 sentence explanation of why the top product was recommended.
Mention the key strengths, price competitiveness, and how it compares to alternatives.
Keep it natural and conversational — avoid technical jargon overload.

Query: {query}

Best Product: {best_name} at ₹{best_price:,} with a score of {best_score:.3f}
Key Pros: {pros}

Alternative Products: {alternatives}

Write only the reasoning paragraph, no headers or bullet points.
"""


def _price_score(price: int, max_price: int, min_price: int) -> float:
    """Inverse normalized price: cheaper = higher score."""
    if max_price == min_price:
        return 1.0
    return 1.0 - (price - min_price) / (max_price - min_price)


def _source_boost(source_count: int, max_sources: int) -> float:
    """Boost score for products mentioned in multiple sources."""
    if max_sources == 0:
        return 0.0
    return source_count / max_sources


def score_product(
    product: Product,
    max_price: int,
    min_price: int,
    max_sources: int,
) -> float:
    """
    Scoring formula:
        Score = (0.35 × Rating) + (0.30 × PriceScore) + (0.20 × SentimentScore) + (0.15 × SourceBoost)

    All components are normalized to [0, 1].
    """
    rating_norm = product.rating / 5.0
    ps = _price_score(product.price, max_price, min_price)
    sentiment = product.sentiment_score
    boost = _source_boost(product.source_count, max_sources)

    score = (0.35 * rating_norm) + (0.30 * ps) + (0.20 * sentiment) + (0.15 * boost)
    return round(score, 4)


class RecommendationAgent:
    """
    Applies the scoring formula to rank products and generates
    a natural language explanation using Gemini.
    """

    def __init__(self):
        self._model = genai.GenerativeModel(config.GEMINI_MODEL)

    def rank(self, products: List[Product]) -> List[Product]:
        """Rank products by composite score, descending."""
        if not products:
            return []

        prices = [p.price for p in products if p.price > 0]
        max_price = max(prices) if prices else 1
        min_price = min(prices) if prices else 0
        max_sources = max(p.source_count for p in products)

        for product in products:
            product.final_score = score_product(
                product, max_price, min_price, max_sources
            )

        ranked = sorted(products, key=lambda p: p.final_score, reverse=True)
        logger.info(f"Ranking: top product = {ranked[0].name} (score={ranked[0].final_score})")
        return ranked

    def _generate_reasoning(self, query: str, ranked: List[Product]) -> str:
        """Generate a natural language recommendation explanation via Gemini."""
        best = ranked[0]
        alternatives = ", ".join(
            f"{p.name} (₹{p.price:,})" for p in ranked[1:4]
        )
        prompt = _REASONING_PROMPT.format(
            query=query,
            best_name=best.name,
            best_price=best.price,
            best_score=best.final_score,
            pros=", ".join(best.pros[:4]) if best.pros else "N/A",
            alternatives=alternatives or "None",
        )
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=512,
                ),
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Reasoning generation failed: {e}")
            return (
                f"{best.name} is recommended based on its balance of price "
                f"(₹{best.price:,}), rating ({best.rating}/5), and user sentiment."
            )

    def recommend(
        self, products: List[Product], query: str, source_urls: List[str]
    ) -> RecommendationOutput:
        """
        Produce final recommendation output.

        Args:
            products: Scored and ranked product list.
            query: Original user query.
            source_urls: All source URLs used.

        Returns:
            RecommendationOutput with best product, alternatives, table, reasoning.
        """
        if not products:
            raise ValueError("No products available to recommend")

        ranked = self.rank(products)
        best = ranked[0]
        alternatives = ranked[1:5]

        reasoning = self._generate_reasoning(query, ranked)

        # Confidence: fraction of sources that mentioned the best product
        total_sources = len(source_urls)
        confidence = (
            min(best.source_count / total_sources, 1.0) if total_sources > 0 else 0.5
        )

        comparison_table = [p.to_comparison_row() for p in ranked[:8]]

        return RecommendationOutput(
            best_product=best,
            alternatives=alternatives,
            comparison_table=comparison_table,
            reasoning=reasoning,
            confidence_score=round(confidence, 3),
            sources=source_urls,
            query=query,
            total_products_analyzed=len(products),
        )


def run_recommendation(
    products: List[Product], query: str, source_urls: List[str]
) -> RecommendationOutput:
    """Convenience function for the pipeline."""
    agent = RecommendationAgent()
    return agent.recommend(products, query, source_urls)
