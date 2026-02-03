"""Search Agent — retrieves blog articles using Tavily API."""

from typing import List, Dict
from tavily import TavilyClient

from utils.config import config
from utils.logger import get_logger
from utils import cache as cache_store

logger = get_logger(__name__)


class SearchAgent:
    """
    Searches the web for product-related blog articles via Tavily.
    Returns structured article data (url, title, content).
    """

    def __init__(self):
        self._client = TavilyClient(api_key=config.TAVILY_API_KEY)

    def search(self, query: str) -> List[Dict]:
        """
        Run a Tavily search and return list of article dicts.

        Args:
            query: Natural language search query.

        Returns:
            List of dicts: [{title, url, content, score}, ...]
        """
        cache_key = f"tavily::{query}"
        cached = cache_store.get(cache_key)
        if cached:
            logger.info(f"Search: using cached results for '{query}'")
            return cached

        logger.info(f"Search: querying Tavily for '{query}'")
        try:
            response = self._client.search(
                query=query,
                search_depth="advanced",
                max_results=config.TAVILY_MAX_RESULTS,
                include_raw_content=True,
            )
            results = response.get("results", [])
            articles = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("raw_content") or r.get("content", ""),
                    "score": r.get("score", 0.0),
                }
                for r in results
                if r.get("url")
            ]
            logger.info(f"Search: got {len(articles)} articles")
            cache_store.set(cache_key, articles)
            return articles

        except Exception as e:
            logger.error(f"Search: Tavily API error — {e}")
            raise


def run_search(query: str) -> List[Dict]:
    """Convenience function for the pipeline."""
    agent = SearchAgent()
    return agent.search(query)
