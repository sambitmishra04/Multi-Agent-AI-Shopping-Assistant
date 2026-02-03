"""Extraction Agent — converts raw blog content to structured Product objects."""

import json
import re
from typing import List, Dict
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import google.generativeai as genai

from schemas.product import Product, ProductList
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

genai.configure(api_key=config.GOOGLE_API_KEY)

_EXTRACTION_PROMPT = """You are a product data extraction specialist. Extract ALL products mentioned in the article below and return ONLY valid JSON — no markdown, no explanation.

User Query Context: {query}
Source URL: {url}

Article Content:
{content}

Return this exact JSON structure:
{{
  "products": [
    {{
      "name": "Full Product Name with Model",
      "price": 15999,
      "rating": 4.2,
      "pros": ["advantage 1", "advantage 2"],
      "cons": ["disadvantage 1"],
      "specs": {{
        "RAM": "8GB",
        "Storage": "128GB",
        "Battery": "5000mAh",
        "Display": "6.5 inch"
      }},
      "source": "{url}"
    }}
  ]
}}

Rules:
- price must be an integer (INR). If not found, estimate from context or use 0.
- rating must be a float 0.0–5.0. If not found, use 0.0.
- Extract at most 8 products.
- Only include products relevant to the query.
- Return [] in products array if no products are found.
- DO NOT include any text outside the JSON object.
"""


class ExtractionAgent:
    """
    Uses Google Gemini to extract structured Product data from raw article text.
    Validates output against Pydantic schema with retry logic.
    """

    def __init__(self):
        self._model = genai.GenerativeModel(config.GEMINI_MODEL)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ValueError, json.JSONDecodeError)),
        reraise=True,
    )
    def _extract_with_retry(self, prompt: str) -> List[Dict]:
        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                max_output_tokens=4096,
            ),
        )
        raw = response.text.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        data = json.loads(raw)
        if "products" not in data:
            raise ValueError("Response missing 'products' key")
        return data["products"]

    def extract(self, article: Dict, query: str) -> ProductList:
        """
        Extract products from a single article dict.

        Args:
            article: {title, url, content, score}
            query: Original user query for context.

        Returns:
            ProductList with validated Product objects.
        """
        content = article.get("content", "")
        url = article.get("url", "")
        title = article.get("title", "")

        if not content or len(content) < 100:
            logger.warning(f"Skipping short/empty content from {url}")
            return ProductList(source_url=url, source_title=title)

        # Truncate to avoid token limits (~8000 chars ≈ 2000 tokens)
        content = content[:8000]

        prompt = _EXTRACTION_PROMPT.format(
            query=query,
            url=url,
            content=content,
        )

        logger.info(f"Extracting products from: {title[:60]} ({url[:50]})")

        try:
            raw_products = self._extract_with_retry(prompt)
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
                        source=url,
                    )
                    product.sentiment_score = product.compute_sentiment()
                    products.append(product)
                except Exception as ve:
                    logger.warning(f"Skipping malformed product entry: {ve}")

            logger.info(f"Extracted {len(products)} products from {url[:50]}")
            return ProductList(
                products=products,
                source_url=url,
                source_title=title,
            )

        except Exception as e:
            logger.error(f"Extraction failed for {url}: {e}")
            return ProductList(source_url=url, source_title=title)


def run_extraction(articles: List[Dict], query: str) -> List[Product]:
    """Extract and flatten products from all articles."""
    agent = ExtractionAgent()
    all_products: List[Product] = []
    for article in articles:
        pl = agent.extract(article, query)
        all_products.extend(pl.products)
    logger.info(f"Total raw products extracted: {len(all_products)}")
    return all_products
