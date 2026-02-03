# 🛒 Multi-Agent AI Shopping Assistant

> A production-ready multi-agent AI system that intelligently retrieves, extracts, and ranks product recommendations from real web sources using **CrewAI**, **Tavily**, and **Google Gemini**.

---

## 🎯 Overview

The Multi-Agent AI Shopping Assistant takes a natural language query like *"best smartphones under ₹20,000"* and returns structured, explainable product recommendations by:

1. **Searching** the web for relevant blog articles and reviews via Tavily
2. **Extracting** structured product data from unstructured blog content using Gemini LLM + Pydantic schemas
3. **Comparing** and deduplicating products across multiple sources
4. **Retrieving** contextually relevant products via a FAISS vector store (RAG)
5. **Ranking** products using a weighted scoring algorithm and generating natural language reasoning

---

## ✨ Key Features

| Feature | Technology |
|---------|-----------|
| Multi-agent orchestration | CrewAI (Manager, Search, Extraction, Comparison, Recommendation) |
| Real-time web retrieval | Tavily Search API (advanced depth) |
| Structured extraction | Google Gemini 1.5 Flash + Pydantic schemas |
| Vector similarity search | FAISS + LangChain + Gemini Embeddings |
| Scoring algorithm | Weighted composite (Rating × Price × Sentiment × Sources) |
| REST API | FastAPI with async processing |
| Interactive UI | Streamlit with glassmorphism dark theme |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Manager Agent (CrewAI)
    │
    ├──► Search Agent (Tavily API)
    │        └── Blog articles + content
    │
    ├──► Extraction Agent (Gemini LLM + Pydantic)
    │        └── Structured Product objects
    │
    ├──► Comparison Agent (Fuzzy deduplication)
    │        └── Normalized, merged product list
    │
    ├──► RAG Agent (FAISS + Gemini Embeddings)
    │        └── Semantically relevant products
    │
    └──► Recommendation Agent (Scoring + Gemini)
             └── Final JSON output
```

**Scoring Formula:**
```
Score = (0.35 × Rating) + (0.30 × PriceScore) + (0.20 × SentimentScore) + (0.15 × SourceBoost)
Confidence = product_sources / total_sources
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **CrewAI** — Multi-agent framework
- **Tavily** — Web search API
- **Google Gemini 1.5 Flash** — LLM for extraction and reasoning
- **LangChain + FAISS** — RAG pipeline
- **FastAPI** — Async REST backend
- **Streamlit** — Interactive web frontend
- **Pydantic v2** — Schema validation
- **Tenacity** — Retry logic

---

## 🚀 Setup

### 1. Clone & Install

```bash
git clone <repo-url>
cd "multi-agent ai shopping assistant"
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env and add your keys:
# TAVILY_API_KEY=tvly-xxxxx   (https://tavily.com)
# GOOGLE_API_KEY=AIzaSyxxx   (https://aistudio.google.com)
```

### 3. Run the Backend

```bash
uvicorn api.main:app --reload --port 8000
```

### 4. Run the Frontend

```bash
streamlit run frontend/app.py
```

### 5. (Optional) CLI Usage

```bash
# Simple pipeline
python main.py --query "best smartphones under 20000"

# With CrewAI orchestration
python main.py --query "best laptops under 50000" --use-crewai

# JSON output
python main.py --query "best wireless earbuds under 3000" --json
```

---

## 🌐 API Usage

**`POST /query`**

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "best smartphones under 20000"}'
```

**Response schema:**
```json
{
  "best_product": {
    "name": "Samsung Galaxy M34 5G",
    "price": 18999,
    "rating": 4.3,
    "pros": ["Great battery life", "Smooth 120Hz display"],
    "cons": ["Average cameras"],
    "specs": {"RAM": "8GB", "Storage": "128GB", "Battery": "6000mAh"},
    "source": "https://example.com/review",
    "source_count": 3,
    "final_score": 0.742
  },
  "alternatives": [...],
  "comparison_table": [...],
  "reasoning": "The Samsung Galaxy M34 5G stands out as the best value...",
  "confidence_score": 0.833,
  "sources": ["https://...", "https://..."],
  "total_products_analyzed": 14
}
```

---

## 📁 Project Structure

```
multi-agent ai shopping assistant/
├── agents/
│   ├── search_agent.py        # Tavily web search
│   ├── extraction_agent.py    # Gemini LLM extraction
│   ├── comparison_agent.py    # Deduplication & normalization
│   ├── rag_agent.py           # FAISS vector retrieval
│   ├── recommendation_agent.py # Scoring & ranking
│   └── manager_agent.py       # CrewAI orchestrator
├── workflows/
│   └── pipeline.py            # Sequential pipeline runner
├── api/
│   └── main.py                # FastAPI backend
├── frontend/
│   └── app.py                 # Streamlit UI
├── schemas/
│   ├── product.py             # Product Pydantic schema
│   └── output.py              # RecommendationOutput schema
├── utils/
│   ├── config.py              # Environment configuration
│   ├── logger.py              # Logging setup
│   └── cache.py               # Tavily response cache
├── data/                      # Auto-generated (FAISS index, cache)
├── requirements.txt
├── .env.example
└── main.py                    # CLI entry point
```

---

## 💡 Example Queries

| Query | Description |
|-------|-------------|
| `best smartphones under 20000` | Budget phones in India |
| `laptops under 50000 for students` | Student-oriented laptops |
| `best wireless earbuds under 3000` | Budget audio gear |
| `gaming monitors under 15000` | Entry-level gaming displays |
| `best air purifiers under 10000` | Home appliances |

---

## 🔮 Future Improvements

- [ ] Add product image scraping and display
- [ ] Support for Amazon/Flipkart direct price lookup
- [ ] User preference learning (persistent history)
- [ ] Category-aware SpecScore (dynamic spec weighting)
- [ ] Multi-language query support
- [ ] Export results as PDF/CSV
- [ ] Docker deployment with docker-compose

---

## 📸 Screenshots

> *Run the system and add screenshots of the Streamlit UI here.*

---

## 📄 License

MIT License
