"""
Streamlit frontend for the Multi-Agent AI Shopping Assistant.
Sends queries to the FastAPI backend and presents structured results.
"""

import sys
import time
from pathlib import Path
import json

import streamlit as st
import httpx

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Shopping Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

/* Hero title */
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

/* Cards */
.product-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
    transition: border-color 0.3s;
}
.product-card:hover { border-color: rgba(167,139,250,0.7); }

.best-card {
    background: linear-gradient(135deg, rgba(167,139,250,0.18), rgba(96,165,250,0.12));
    border: 2px solid rgba(167,139,250,0.6);
    border-radius: 20px;
    padding: 2rem;
    margin-bottom: 1.5rem;
}

.badge {
    display: inline-block;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border-radius: 999px;
    padding: 0.2rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.7rem;
}
.confidence-badge {
    background: linear-gradient(90deg, #059669, #0d9488);
    color: white;
    border-radius: 999px;
    padding: 0.3rem 1rem;
    font-size: 0.85rem;
    font-weight: 600;
}
.metric-pill {
    background: rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 0.5rem 1rem;
    text-align: center;
    margin: 0.25rem;
}

/* Section headers */
.section-header {
    font-size: 1.3rem;
    font-weight: 700;
    color: #e2e8f0;
    border-left: 4px solid #7c3aed;
    padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0;
}

/* Pros / cons */
.pro-tag { color: #34d399; font-size: 0.9rem; }
.con-tag { color: #f87171; font-size: 0.9rem; }
.spec-tag { color: #94a3b8; font-size: 0.85rem; }

/* Source links */
.source-link a { color: #60a5fa !important; text-decoration: none; }
.source-link a:hover { text-decoration: underline; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    api_url = st.text_input(
        "Backend URL",
        value="http://localhost:8000",
        help="URL of the FastAPI backend",
    )
    st.markdown("---")
    st.markdown("### 💡 Example Queries")
    examples = [
        "Best smartphones under ₹20,000",
        "Laptops under 50000 for students",
        "Best wireless earbuds under 3000",
        "Budget gaming monitors under ₹15,000",
        "Best air purifiers under 10000",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["query_input"] = ex

    st.markdown("---")
    st.markdown(
        "<small style='color:#64748b'>Powered by CrewAI · Tavily · Gemini</small>",
        unsafe_allow_html=True,
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🛒 Multi-Agent AI Shopping Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Powered by CrewAI · Tavily Web Search · Google Gemini · FAISS RAG</div>',
    unsafe_allow_html=True,
)

# ── Query input ───────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "🔍 What are you looking for?",
        value=st.session_state.get("query_input", ""),
        placeholder="e.g. best smartphones under 20000",
        label_visibility="collapsed",
        key="query_box",
    )
with col_btn:
    search_clicked = st.button("Search", type="primary", use_container_width=True)


# ── Helper renderers ──────────────────────────────────────────────────────────

def render_best_product(product: dict) -> None:
    with st.container():
        st.markdown('<div class="best-card">', unsafe_allow_html=True)
        st.markdown('<span class="badge">🏆 Best Pick</span>', unsafe_allow_html=True)
        st.markdown(f"### {product.get('name', 'N/A')}")

        cols = st.columns(4)
        with cols[0]:
            st.markdown('<div class="metric-pill">', unsafe_allow_html=True)
            st.metric("💰 Price", f"₹{product.get('price', 0):,}")
            st.markdown('</div>', unsafe_allow_html=True)
        with cols[1]:
            st.markdown('<div class="metric-pill">', unsafe_allow_html=True)
            st.metric("⭐ Rating", f"{product.get('rating', 0)}/5")
            st.markdown('</div>', unsafe_allow_html=True)
        with cols[2]:
            st.markdown('<div class="metric-pill">', unsafe_allow_html=True)
            st.metric("📚 Sources", product.get('source_count', 1))
            st.markdown('</div>', unsafe_allow_html=True)
        with cols[3]:
            st.markdown('<div class="metric-pill">', unsafe_allow_html=True)
            st.metric("🎯 Score", round(product.get('final_score', 0), 3))
            st.markdown('</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Pros**")
            for pro in product.get("pros", [])[:5]:
                st.markdown(f'<span class="pro-tag">✓ {pro}</span>', unsafe_allow_html=True)
                st.write("")
        with c2:
            st.markdown("**❌ Cons**")
            for con in product.get("cons", [])[:4]:
                st.markdown(f'<span class="con-tag">✗ {con}</span>', unsafe_allow_html=True)
                st.write("")

        if product.get("specs"):
            st.markdown("**📋 Key Specs**")
            spec_cols = st.columns(3)
            for i, (k, v) in enumerate(list(product["specs"].items())[:6]):
                with spec_cols[i % 3]:
                    st.markdown(f'<span class="spec-tag">**{k}:** {v}</span>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


def render_alternative(product: dict, rank: int) -> None:
    with st.expander(
        f"#{rank + 2} {product.get('name', 'N/A')} — ₹{product.get('price', 0):,} · ⭐{product.get('rating', 0)}/5"
    ):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Pros**")
            for pro in product.get("pros", [])[:4]:
                st.markdown(f"• {pro}")
        with c2:
            st.markdown("**❌ Cons**")
            for con in product.get("cons", [])[:3]:
                st.markdown(f"• {con}")
        if product.get("specs"):
            st.markdown("**Specs:**")
            for k, v in list(product["specs"].items())[:4]:
                st.markdown(f"• **{k}:** {v}")
        if product.get("source"):
            st.markdown(f"[🔗 Source]({product['source']})")


# ── Search execution ──────────────────────────────────────────────────────────

if search_clicked and query.strip():
    with st.spinner("🤖 Agents working... Searching, extracting, ranking... (30-60s)"):
        try:
            resp = httpx.post(
                f"{api_url.rstrip('/')}/query",
                json={"query": query.strip()},
                timeout=180.0,
            )
            resp.raise_for_status()
            data = resp.json()
            st.session_state["last_result"] = data
            st.session_state["last_query"] = query

        except httpx.ConnectError:
            st.error(
                "❌ Cannot connect to the backend. "
                "Start it with: `uvicorn api.main:app --reload`"
            )
            st.stop()
        except httpx.HTTPStatusError as e:
            st.error(f"❌ Backend error {e.response.status_code}: {e.response.text[:300]}")
            st.stop()
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")
            st.stop()

# ── Results display ───────────────────────────────────────────────────────────

if "last_result" in st.session_state:
    data = st.session_state["last_result"]
    original_query = st.session_state.get("last_query", "")

    st.markdown("---")

    # Confidence + stats bar
    conf = data.get("confidence_score", 0)
    total = data.get("total_products_analyzed", 0)
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f'<span class="confidence-badge">🎯 Confidence: {conf * 100:.1f}%</span>',
        unsafe_allow_html=True,
    )
    c2.metric("Products Analyzed", total)
    c3.metric("Sources Used", len(data.get("sources", [])))

    st.markdown('<div class="section-header">🏆 Best Recommendation</div>', unsafe_allow_html=True)
    if data.get("best_product"):
        render_best_product(data["best_product"])

    # Alternatives
    if data.get("alternatives"):
        st.markdown('<div class="section-header">🥈 Alternatives</div>', unsafe_allow_html=True)
        for i, alt in enumerate(data["alternatives"]):
            render_alternative(alt, i)

    # Comparison table
    if data.get("comparison_table"):
        st.markdown('<div class="section-header">📊 Comparison Table</div>', unsafe_allow_html=True)
        import pandas as pd
        df = pd.DataFrame(data["comparison_table"])
        st.dataframe(df, use_container_width=True, hide_index=True)

    # Reasoning
    if data.get("reasoning"):
        st.markdown('<div class="section-header">🧠 AI Reasoning</div>', unsafe_allow_html=True)
        st.info(data["reasoning"])

    # Sources
    if data.get("sources"):
        st.markdown('<div class="section-header">📚 Sources</div>', unsafe_allow_html=True)
        for i, src in enumerate(data["sources"], 1):
            st.markdown(
                f'<div class="source-link">{i}. <a href="{src}" target="_blank">{src}</a></div>',
                unsafe_allow_html=True,
            )

elif not search_clicked:
    # Landing placeholder
    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(3)
    features = [
        ("🌐", "Web-Powered Search", "Tavily retrieves fresh blog reviews in real-time"),
        ("🤖", "Multi-Agent AI", "CrewAI orchestrates 5 specialized agents"),
        ("📊", "Smart Rankings", "Scored by price, rating, sentiment & sources"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(
                f"""<div class="product-card" style="text-align:center">
                    <div style="font-size:2rem">{icon}</div>
                    <div style="font-weight:600;color:#e2e8f0;margin:0.5rem 0">{title}</div>
                    <div style="color:#94a3b8;font-size:0.9rem">{desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )
