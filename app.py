import os
import streamlit as st
from dotenv import load_dotenv

from agent import MarketResearchAgent

load_dotenv()

st.set_page_config(
    page_title="AI Market Research Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")

    st.subheader("API Keys")

    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Recommended. Get one at platform.openai.com",
    )

    google_key = st.text_input(
        "Google Gemini API Key (optional)",
        value=os.getenv("GOOGLE_API_KEY", ""),
        type="password",
        help="Fallback if you prefer Gemini or OpenAI has issues",
    )

    st.markdown("---")

    provider = st.radio(
        "LLM Provider",
        options=["openai", "gemini"],
        index=0,
        format_func=lambda x: (
            "OpenAI (gpt-4o-mini)"
            if x == "openai"
            else "Google Gemini"
        ),
        help="Gemini will only work if you provide a valid GOOGLE_API_KEY",
    )

    st.markdown("---")

    st.caption("Built with LangChain + DuckDuckGo + Streamlit")
    st.caption("Reports include competitor tables & source citations")


# ---------- Main UI ----------
st.title("📊 AI Market Research Agent")

st.markdown(
    "Enter any market, industry, product, or company topic. "
    "The agent will plan research questions, search the web, "
    "and generate a structured report with **competitor comparison** "
    "and **source links**."
)

topic = st.text_input(
    "Research Topic",
    placeholder=(
        "e.g. AI coding assistants market 2026, "
        "competitors of Notion, electric vehicle battery market"
    ),
    help="Be specific for better results",
)

col1, col2 = st.columns([1, 5])

with col1:
    run_button = st.button(
        "🚀 Run Research",
        type="primary",
        use_container_width=True,
    )


# ---------- Validation ----------
if run_button:

    if not topic.strip():
        st.error("Please enter a research topic.")
        st.stop()

    if provider == "openai" and not openai_key:
        st.error(
            "OpenAI API Key is required when using OpenAI provider."
        )
        st.stop()

    if provider == "gemini" and not google_key:
        st.error(
            "Google API Key is required when using Gemini provider."
        )
        st.stop()

    # ---------- Run Agent ----------
    progress_placeholder = st.empty()

    status = st.status(
        "Starting research...",
        expanded=True,
    )

    def update_progress(msg: str):
        status.write(msg)
        progress_placeholder.info(msg)

    try:

        agent = MarketResearchAgent(
            openai_api_key=openai_key or None,
            tavily_api_key=None,
            google_api_key=google_key or None,
            model_provider=provider,
        )

        result = agent.run(
            topic.strip(),
            progress_callback=update_progress,
        )

        status.update(
            label="Research complete",
            state="complete",
            expanded=False,
        )

        progress_placeholder.empty()

        if result.get("error"):
            st.error(f"❌ Error: {result['error']}")
            st.stop()

        # ---------- Display Results ----------

        st.success(
            f"✅ Research finished • "
            f"{result['unique_sources']} unique sources • "
            f"{len(result['sub_queries'])} sub-queries"
        )

        # Planned queries
        with st.expander(
            "🔍 Planned Sub-Queries",
            expanded=False,
        ):
            for i, q in enumerate(
                result["sub_queries"],
                1,
            ):
                st.markdown(f"{i}. {q}")

        # Main report
        st.markdown("---")
        st.markdown(result["report"])

        # Download button
        st.download_button(
            label="⬇️ Download Report (Markdown)",
            data=result["report"],
            file_name=(
                f"market_research_"
                f"{topic[:40].replace(' ', '_')}.md"
            ),
            mime="text/markdown",
        )

    except Exception as e:

        status.update(
            label="Failed",
            state="error",
        )

        st.error(
            f"Unexpected error: {str(e)}"
        )

        st.exception(e)


# ---------- Footer ----------
st.markdown("---")

st.caption(
    "This agent uses live DuckDuckGo web search. "
    "Always double-check critical facts. "
    "API costs may apply for OpenAI/Gemini usage."
)