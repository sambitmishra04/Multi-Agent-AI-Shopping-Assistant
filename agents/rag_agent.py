"""RAG Agent — FAISS-backed retrieval for product context augmentation."""

from typing import List, Optional
from pathlib import Path

from schemas.product import Product
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "faiss_index"


class RAGAgent:
    """
    Embeds product descriptions into a FAISS vector store and retrieves
    relevant product context for a given query.

    This agent augments the recommendation pipeline by finding semantically
    related products, enabling cross-query reasoning.
    """

    def __init__(self):
        self._vectorstore = None
        self._texts: List[str] = []
        self._products: List[Product] = []
        self._embeddings = None
        self._initialized = False

    def _get_embeddings(self):
        """Lazy-load Gemini embeddings."""
        if self._embeddings is None:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=config.GEMINI_EMBEDDING_MODEL,
                google_api_key=config.GOOGLE_API_KEY,
            )
        return self._embeddings

    def _product_to_text(self, product: Product) -> str:
        """Convert a product to a descriptive text for embedding."""
        pros_text = "; ".join(product.pros) if product.pros else "N/A"
        cons_text = "; ".join(product.cons) if product.cons else "N/A"
        specs_text = ", ".join(f"{k}: {v}" for k, v in product.specs.items())
        return (
            f"Product: {product.name}\n"
            f"Price: ₹{product.price:,}\n"
            f"Rating: {product.rating}/5\n"
            f"Pros: {pros_text}\n"
            f"Cons: {cons_text}\n"
            f"Specs: {specs_text}\n"
            f"Source: {product.source}"
        )

    def index(self, products: List[Product]) -> None:
        """
        Build FAISS index from a list of products.

        Args:
            products: Deduplicated product list.
        """
        if not products:
            logger.warning("RAG: no products to index")
            return

        logger.info(f"RAG: indexing {len(products)} products into FAISS")
        try:
            from langchain_community.vectorstores import FAISS

            texts = [self._product_to_text(p) for p in products]
            self._texts = texts
            self._products = products
            embeddings = self._get_embeddings()

            self._vectorstore = FAISS.from_texts(
                texts=texts,
                embedding=embeddings,
                metadatas=[{"index": i, "name": p.name} for i, p in enumerate(products)],
            )
            self._initialized = True
            logger.info("RAG: FAISS index built successfully")

        except Exception as e:
            logger.error(f"RAG: indexing failed — {e}")
            self._initialized = False

    def retrieve(self, query: str, k: int = 4) -> List[Product]:
        """
        Retrieve top-k most relevant products for a query.

        Args:
            query: User's original query.
            k: Number of results to retrieve.

        Returns:
            List of relevant Product objects.
        """
        if not self._initialized or self._vectorstore is None:
            logger.warning("RAG: index not initialized, returning all products")
            return self._products[:k]

        try:
            docs = self._vectorstore.similarity_search(query, k=k)
            retrieved = []
            for doc in docs:
                idx = doc.metadata.get("index")
                if idx is not None and idx < len(self._products):
                    retrieved.append(self._products[idx])
            logger.info(f"RAG: retrieved {len(retrieved)} relevant products")
            return retrieved
        except Exception as e:
            logger.error(f"RAG: retrieval failed — {e}")
            return self._products[:k]


# Module-level singleton
_rag_agent: Optional[RAGAgent] = None


def get_rag_agent() -> RAGAgent:
    global _rag_agent
    if _rag_agent is None:
        _rag_agent = RAGAgent()
    return _rag_agent


def run_rag(products: List[Product], query: str) -> List[Product]:
    """Index products and return query-relevant subset.
    
    Skips FAISS embedding for small product sets (< 8) to save API calls.
    """
    if len(products) < 8:
        logger.info(f"RAG: only {len(products)} products — skipping embedding, returning as-is")
        return products
    agent = get_rag_agent()
    agent.index(products)
    return agent.retrieve(query, k=min(len(products), 8))
