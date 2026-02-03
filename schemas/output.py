from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from schemas.product import Product


class ComparisonRow(BaseModel):
    """A single row in the product comparison table."""

    product_name: str
    price_inr: int
    rating: float
    score: float
    sources: int
    key_specs: str
    sentiment: float


class RecommendationOutput(BaseModel):
    """Final structured output returned by the pipeline."""

    best_product: Product = Field(..., description="Top-ranked product")
    alternatives: List[Product] = Field(
        default_factory=list, description="Runner-up products (up to 4)"
    )
    comparison_table: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Flat comparison rows for all ranked products",
    )
    reasoning: str = Field(
        ..., description="Natural language explanation of the recommendation"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence based on source coverage"
    )
    sources: List[str] = Field(
        default_factory=list, description="All source URLs used"
    )
    query: str = Field(default="", description="Original user query")
    total_products_analyzed: int = Field(default=0)


class QueryInput(BaseModel):
    """Input schema for the FastAPI /query endpoint."""

    query: str = Field(
        ...,
        min_length=5,
        max_length=500,
        examples=["best smartphones under 20000"],
    )
