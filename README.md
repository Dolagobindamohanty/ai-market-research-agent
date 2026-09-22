# AI Market Research Agent

Autonomous market & competitor research agent built with **Python, LangChain, DuckDuckGo, OpenAI/Gemini, and Streamlit**.

Given a topic, the agent:

1. Plans focused sub-queries
2. Searches the web in parallel with DuckDuckGo
3. Deduplicates & ranks sources
4. Synthesizes a structured report containing:
   - Executive Summary
   - Key Trends
   - **Competitor Comparison Table**
   - Detailed Findings with inline citations
   - **Sources with clickable links**

---

## Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
