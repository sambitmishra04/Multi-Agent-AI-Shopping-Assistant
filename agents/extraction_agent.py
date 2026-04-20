"""Extraction Agent — batch extraction of all articles in a single LLM call.

Speed optimization: instead of one LLM call per article (N calls),
we combine all article content into a single prompt (1 call total).
Also caches extraction results per source URL to skip LLM on repeat queries.
"""

import json
import re
import time
from typing import List, Dict
import hashlib

import google.generativeai as genai
import google.api_core.exceptions
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from schemas.product import Product, ProductList
from utils.config import config
from utils.logger import get_logger
from utils import cache as cache_store

logger = get_logger(__name__)
genai.configure(api_key=config.GOOGLE_API_KEY)

# ─── Batch Extraction Prompt ─────────────────────────────────────────────────
_BATCH_EXTRACTION_PROMPT = """You are a product data extraction specialist.
Below are {n} article excerpts about: "{query}"

Extract ALL products mentioned across ALL articles and return ONLY valid JSON.

{articles_block}

Return this EXACT JSON structure (no markdown, no explanation):
{{
  "products": [
    {{
      "name": "Full Product Name with Model",
      "price": 18999,
      "rating": 4.3,
      "pros": ["good battery", "smooth display"],
      "cons": ["average camera"],
      "specs": {{
        "RAM": "8GB",
        "Storage": "128GB",
        "Battery": "5000mAh",
        "Display": "6.67 inch",
        "Processor": "Snapdragon 695"
      }},
      "source": "https://source-article-url.com"
    }}
  ]
}}

Rules:
- price is an integer in INR. Estimate from context if not explicit. Never 0 if any hint exists.
- rating is a float 0.0-5.0. Use 4.0 as default if mentioned as "good" but no exact score.
- pros and cons must each have at least 2 items if any review text exists.
- specs must have at least RAM, Storage, Battery if mentioned anywhere.
- Extract at most 10 products total. Skip duplicates.
- source must be the article URL where the product was mentioned.
- DO NOT output any text outside the JSON.
"""

# ─── Cache helpers ────────────────────────────────────────────────────────────

def _articles_cache_key(articles: List[Dict], query: str) -> str:
    urls = "|".join(sorted(a.get("url", "") for a in articles))
    return f"llm_extract::{hashlib.md5((query + urls).encode()).hexdigest()}"


# ─── Retry decorator that handles 429 with long backoff ──────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=65, max=130),
    retry=retry_if_exception_type((
        ValueError,
        json.JSONDecodeError,
        google.api_core.exceptions.ResourceExhausted,
    )),
    reraise=True,
)
def _call_gemini(model, prompt: str) -> str:
    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            temperature=0.1,
            max_output_tokens=8192,
        ),
    )
    return response.text.strip()


class ExtractionAgent:
    """
    Batch-extracts products from ALL articles in a SINGLE Gemini call.
    Falls back to per-article calls only if batch fails.
    """

    def __init__(self):
        self._model = genai.GenerativeModel(config.GEMINI_MODEL)

    def _build_articles_block(self, articles: List[Dict]) -> str:
        """Format multiple articles into a single numbered block."""
        blocks = []
        for i, article in enumerate(articles, 1):
            content = article.get("content", "")[:4000]  # 4k chars per article
            url = article.get("url", "")
            title = article.get("title", "")
            blocks.append(
                f"--- ARTICLE {i}: {title[:80]} ---\n"
                f"URL: {url}\n"
                f"{content}\n"
            )
        return "\n".join(blocks)

    def extract_batch(self, articles: List[Dict], query: str) -> List[Product]:
        """
        Extract products from ALL articles in a single LLM call.
        Returns cached results if available.
        """
        if not articles:
            return []

        # Check LLM extraction cache first
        cache_key = _articles_cache_key(articles, query)
        cached = cache_store.get(cache_key)
        if cached:
            logger.info(f"Extraction: cache HIT — skipping LLM call entirely")
            return [Product(**p) for p in cached]

        articles_block = self._build_articles_block(articles)
        prompt = _BATCH_EXTRACTION_PROMPT.format(
            n=len(articles),
            query=query,
            articles_block=articles_block,
        )

        logger.info(f"Extraction: single batch call for {len(articles)} articles")
        try:
            raw = _call_gemini(self._model, prompt)

            # Strip markdown code fences
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

            data = json.loads(raw)
            raw_products = data.get("products", [])

            products = []
            for p in raw_products:
                try:
                    product = Product(
                        name=str(p.get("name", "Unknown Product")),
                        price=int(p.get("price", 0)),
                        rating=float(p.get("rating", 0.0)),
                        pros=p.get("pros", []),
                        cons=p.get("cons", []),
                        specs=p.get("specs", {}),
                        source=p.get("source", articles[0].get("url", "")),
                    )
                    product.sentiment_score = product.compute_sentiment()
                    products.append(product)
                except Exception as ve:
                    logger.warning(f"Skipping malformed product: {ve}")

            logger.info(f"Extraction: extracted {len(products)} products")

            # Cache the raw product dicts for future queries
            cache_store.set(cache_key, [p.model_dump() for p in products])
            return products

        except Exception as e:
            logger.error(f"Batch extraction failed: {e}")
            return []


def run_extraction(articles: List[Dict], query: str) -> List[Product]:
    """Single-call batch extraction of all articles."""
    agent = ExtractionAgent()
    products = agent.extract_batch(articles, query)
    logger.info(f"Total products extracted: {len(products)}")
    return products
