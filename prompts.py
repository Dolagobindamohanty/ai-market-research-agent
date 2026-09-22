PLANNER_PROMPT = """You are an expert market research planner.
Given a research topic, break it down into 4-6 highly focused, searchable sub-queries that together will cover:
- Market overview & size
- Key trends & drivers
- Main competitors / players
- Competitive differentiation
- Recent news / developments
- Customer pain points or opportunities (if relevant)

Return ONLY a valid JSON list of strings, nothing else.
Example: ["query 1", "query 2", "query 3"]

Topic: {topic}
"""

SYNTHESIS_PROMPT = """You are a senior market research analyst.
Using the search results provided below, produce a comprehensive yet concise market research report.

**Strict rules:**
1. Only use information present in the search results. Do not invent facts.
2. Every important claim must be backed by a source.
3. Prefer recent and high-quality sources.
4. Be objective and balanced.

**Required report structure (use exactly these headings):**

## Executive Summary
(3-5 sentences overview)

## Key Trends
- Bullet points of the most important trends (with short evidence)

## Competitor Snapshot
Create a markdown table comparing the main competitors/players.
Columns should include: Company | Positioning / Focus | Strengths | Weaknesses / Gaps | Notable Recent Moves
(If exact data is missing for a cell, write "Not found in sources")

## Detailed Findings
Organized by sub-topic. Use bullet points. Cite sources inline like [1], [2] etc.

## Sources
Numbered list of all unique sources used, with title and full URL.
Format:
1. Title – URL
2. Title – URL

Search Results:
{search_results}

Research Topic: {topic}
"""

RE_RANK_PROMPT = """You are a research quality filter.
Given a list of search results for a specific query, select and rank the most relevant and trustworthy ones.
Remove near-duplicates and low-quality content.
Return the top results as a clean JSON list of objects with keys: title, url, content, score (1-10).

Query: {query}
Results:
{results}
"""