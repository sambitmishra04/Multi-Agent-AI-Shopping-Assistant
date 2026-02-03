"""FastAPI backend — exposes the multi-agent pipeline via REST API."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas.output import QueryInput, RecommendationOutput
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup validation."""
    try:
        config.validate()
        logger.info("API: environment validated — keys found")
    except EnvironmentError as e:
        logger.error(f"API startup warning: {e}")
    yield


app = FastAPI(
    title="Multi-Agent AI Shopping Assistant",
    description=(
        "A CrewAI-powered multi-agent system that retrieves, extracts, "
        "and ranks products from the web using Tavily + Google Gemini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow Streamlit frontend on any origin during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "Multi-Agent AI Shopping Assistant"}


@app.post(
    "/query",
    response_model=RecommendationOutput,
    tags=["Recommendations"],
    summary="Get product recommendations for a natural language query",
)
async def query_products(body: QueryInput) -> RecommendationOutput:
    """
    Run the full multi-agent pipeline for a shopping query.

    **Example request:**
    ```json
    {"query": "best smartphones under 20000"}
    ```

    **Returns:** Ranked product recommendations with reasoning and sources.
    """
    logger.info(f"API POST /query — '{body.query}'")

    try:
        # Run the pipeline in a thread pool to not block the event loop
        loop = asyncio.get_event_loop()
        from workflows.pipeline import run_pipeline

        result: RecommendationOutput = await loop.run_in_executor(
            None, run_pipeline, body.query
        )
        return result

    except RuntimeError as e:
        logger.warning(f"API: pipeline runtime error — {e}")
        raise HTTPException(status_code=422, detail=str(e))

    except EnvironmentError as e:
        logger.error(f"API: configuration error — {e}")
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:
        logger.error(f"API: unexpected error — {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal error: {str(e)[:200]}",
        )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Check server logs."},
    )
