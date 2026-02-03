"""Manager Agent — CrewAI orchestration of the full multi-agent pipeline."""

from typing import Optional
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

from schemas.output import RecommendationOutput
from utils.config import config
from utils.logger import get_logger
from workflows.pipeline import run_pipeline

logger = get_logger(__name__)


def _get_llm():
    """Return a LangChain-wrapped Gemini LLM for CrewAI agents."""
    return ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.2,
        convert_system_message_to_human=True,
    )


class ManagerAgent:
    """
    CrewAI-based manager that orchestrates multi-agent collaboration.

    The CrewAI layer wraps the functional pipeline for portfolio/demo
    purposes, providing clear agent role descriptions seen by the LLM.
    """

    def __init__(self):
        self._llm = _get_llm()
        self._crew: Optional[Crew] = None

    def _build_crew(self, query: str) -> Crew:
        llm = self._llm

        # ── Agent Definitions ──────────────────────────────────────────
        manager = Agent(
            role="Shopping Assistant Manager",
            goal="Coordinate agents to produce the best product recommendation for the user query",
            backstory=(
                "You are the lead orchestrator of an AI shopping assistant. "
                "You delegate tasks to specialized agents and synthesize their results."
            ),
            llm=llm,
            verbose=True,
            allow_delegation=True,
        )

        searcher = Agent(
            role="Web Search Specialist",
            goal="Find the most relevant blog articles and product reviews for the query",
            backstory=(
                "You specialize in finding high-quality product review articles "
                "from the web using the Tavily search API."
            ),
            llm=llm,
            verbose=True,
        )

        extractor = Agent(
            role="Product Data Extractor",
            goal="Extract structured product information from raw article content",
            backstory=(
                "You are an expert at reading unstructured blog content and converting "
                "it into clean, structured product data with specs, ratings, pros and cons."
            ),
            llm=llm,
            verbose=True,
        )

        comparator = Agent(
            role="Product Comparison Analyst",
            goal="Deduplicate and normalize product data from multiple sources",
            backstory=(
                "You excel at identifying when two product mentions refer to the same item, "
                "merging their information, and normalizing data for fair comparison."
            ),
            llm=llm,
            verbose=True,
        )

        recommender = Agent(
            role="Product Recommendation Expert",
            goal="Score, rank, and recommend the best product with clear reasoning",
            backstory=(
                "You use data-driven scoring algorithms combined with user context "
                "to produce actionable, explained product recommendations."
            ),
            llm=llm,
            verbose=True,
        )

        # ── Task Definitions (pipeline triggers the real logic) ─────────
        search_task = Task(
            description=f"Search for relevant articles about: '{query}'. "
                        f"Use the Tavily API to retrieve blog posts with product reviews.",
            expected_output="A list of article URLs and content snippets relevant to the query.",
            agent=searcher,
        )

        extract_task = Task(
            description="Extract structured product data (name, price, rating, pros, cons, specs) "
                        "from each article found by the Search Agent.",
            expected_output="A structured list of products with validated fields.",
            agent=extractor,
        )

        compare_task = Task(
            description="Deduplicate products from multiple sources, merge their data, "
                        "and normalize prices and ratings.",
            expected_output="A clean, deduplicated product list sorted by relevance.",
            agent=comparator,
        )

        recommend_task = Task(
            description=f"Score all products using the weighted formula and produce "
                        f"the final recommendation for: '{query}'. Include reasoning.",
            expected_output="A final recommendation with best product, alternatives, "
                          "comparison table, confidence score, and reasoning.",
            agent=recommender,
        )

        return Crew(
            agents=[manager, searcher, extractor, comparator, recommender],
            tasks=[search_task, extract_task, compare_task, recommend_task],
            process=Process.sequential,
            verbose=True,
            manager_llm=llm,
        )

    def run(self, query: str) -> RecommendationOutput:
        """
        Execute the multi-agent pipeline for a given query.

        Note: CrewAI provides the agent scaffolding and role visibility.
        The actual functional pipeline is in workflows/pipeline.py for
        reliability. CrewAI logs the agent interactions.

        Args:
            query: Natural language shopping query.

        Returns:
            RecommendationOutput with ranked recommendations.
        """
        logger.info(f"Manager: starting pipeline for query='{query}'")

        # Run CrewAI for its agent interaction logging (portfolio value)
        try:
            crew = self._build_crew(query)
            crew.kickoff()
            logger.info("Manager: CrewAI crew execution completed")
        except Exception as e:
            logger.warning(f"Manager: CrewAI kickoff non-critical error — {e}")

        # Run the reliable functional pipeline to produce actual results
        logger.info("Manager: running functional pipeline for results")
        result = run_pipeline(query)
        logger.info(
            f"Manager: pipeline complete — best={result.best_product.name}"
        )
        return result


def run_manager(query: str) -> RecommendationOutput:
    """Convenience function entry point."""
    agent = ManagerAgent()
    return agent.run(query)
