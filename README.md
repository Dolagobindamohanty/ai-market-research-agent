# AI Market Research Agent

Autonomous market and competitor research agent built with **Python, LangChain, DuckDuckGo, OpenAI/Gemini, and Streamlit**.

Given a topic, the agent:

1. Plans 4-6 focused sub-queries
2. Searches the web in parallel with DuckDuckGo (no search API key required)
3. Deduplicates and ranks sources
4. Synthesizes a structured markdown report containing:
   - Executive Summary
   - Key Trends
   - **Competitor Comparison Table**
   - Detailed Findings (with inline citations)
   - **Sources with clickable links**

## Project structure

```
agent.py        # Planning, search, ranking, and report synthesis
app.py          # Streamlit UI
prompts.py      # Planner and synthesis prompts
requirements.txt
.env.example    # Placeholder keys; copy to .env
```

## Quick Start

### 1. Enter the project folder

```bash
cd ai_market_research_agent
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add at least one provider key:

```dotenv
OPENAI_API_KEY=your-openai-api-key
# or
GOOGLE_API_KEY=your-google-gemini-api-key
```

Never commit real keys. `.env` is git-ignored.

### 5. Run the app

```bash
streamlit run app.py
```

Alternatively, run the agent directly:

```bash
python -c "from agent import MarketResearchAgent; r = MarketResearchAgent().run('AI coding assistants market 2026'); print(r['report'])"
```

## Configuration

- **OpenAI provider** uses `gpt-4o-mini` and requires `OPENAI_API_KEY`.
- **Gemini provider** uses `gemini-3.8-flash` by default and requires `GOOGLE_API_KEY`.
- Set `GEMINI_MODEL` in `.env` to use a different Gemini model.
- Keys can also be entered in the app sidebar instead of `.env`.

If a model name is unavailable for your account, set `GEMINI_MODEL` or change the default in `_init_llm()` in `agent.py`.

## How ranking works

DuckDuckGo results are deduplicated by normalized URL (tracking parameters and fragments removed), then scored from 0-1 using:

- **Relevance** - keyword overlap with the sub-query
- **Source trust** - weighting for established outlets, government, and academic domains
- **Depth** - longer result snippets score slightly higher
- **Recency** - a small boost when the current year appears

Ranking is local and deterministic, so it adds no extra API calls or cost.

## Notes and limitations

- DuckDuckGo occasionally rate-limits requests; searches are retried up to 3 times with exponential backoff.
- The report is only as good as the retrieved snippets. Always verify critical figures and claims.
- API usage for OpenAI/Gemini may incur costs.
