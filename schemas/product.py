from pydantic import BaseModel, Field
from typing import List, Dict, Optional


class Product(BaseModel):
    """Structured product data extracted from blog/review content."""

    name: str = Field(..., description="Full product name including model number")
    price: int = Field(..., description="Price in INR (integer)")
    rating: float = Field(
        ..., ge=0.0, le=5.0, description="Aggregate rating out of 5.0"
    )
    pros: List[str] = Field(default_factory=list, description="List of advantages")
    cons: List[str] = Field(default_factory=list, description="List of disadvantages")
    specs: Dict[str, str] = Field(
        default_factory=dict,
        description="Key-value pairs of technical specifications",
    )
    source: str = Field(..., description="URL of the source article")
    source_count: int = Field(
        default=1, description="Number of sources mentioning this product"
    )
    sentiment_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Sentiment score derived from pros/cons ratio",
    )
    final_score: float = Field(
        default=0.0, description="Computed recommendation score"
    )

    def compute_sentiment(self) -> float:
        """Compute sentiment from pros/cons count."""
        total = len(self.pros) + len(self.cons)
        if total == 0:
            return 0.5
        return len(self.pros) / total

    def to_comparison_row(self) -> Dict:
        """Return a flat dict for the comparison table."""
        return {
            "Product": self.name,
            "Price (₹)": f"₹{self.price:,}",
            "Rating": f"{self.rating}/5",
            "Sources": self.source_count,
            "Score": round(self.final_score, 3),
            "Key Specs": ", ".join(
                f"{k}: {v}" for k, v in list(self.specs.items())[:3]
            ),
        }


class ProductList(BaseModel):
    """Wrapper for a list of products extracted from a single source."""

    products: List[Product] = Field(default_factory=list)
    source_url: str = Field(default="")
    source_title: str = Field(default="")
