import os
import re
import json
import concurrent.futures
from typing import List, Dict, Any, Optional
from datetime import datetime
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from ddgs import DDGS
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from prompts import PLANNER_PROMPT, SYNTHESIS_PROMPT


STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "were", "has", "have", "had", "will", "can", "may", "not", "but",
    "you", "your", "its", "our", "their", "about", "into", "over", "than",
    "then", "they", "them", "these", "those", "what", "when", "where",
    "which", "who", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "own", "same", "too",
    "very", "just", "also", "market", "markets", "industry", "report",
    "reports",
}

# Relative trust weights for well-known sources. Unlisted domains use 0.5.
TRUSTED_DOMAINS = {
    "reuters.com": 1.0,
    "bloomberg.com": 0.95,
    "ft.com": 0.95,
    "wsj.com": 0.95,
    "economist.com": 0.9,
    "mckinsey.com": 0.9,
    "gartner.com": 0.9,
    "statista.com": 0.9,
    "forbes.com": 0.85,
    "wikipedia.org": 0.85,
    "techcrunch.com": 0.8,
    "crunchbase.com": 0.8,
    "gov": 0.9,
    "edu": 0.85,
}


class MarketResearchAgent:
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        model_provider: str = "openai",
        temperature: float = 0.2,
    ):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
        self.model_provider = model_provider

        self.llm = self._init_llm(temperature)

        # DuckDuckGo search - no API key required
        self.search_max_results = 6

    def _init_llm(self, temperature: float):
        if self.model_provider == "gemini" and self.google_api_key:
            return ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
                google_api_key=self.google_api_key,
                temperature=temperature,
            )

        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when using OpenAI"
            )

        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=self.openai_api_key,
            temperature=temperature,
        )

    def _call_llm(self, messages: List) -> str:
        response = self.llm.invoke(messages)
        content = response.content

        if isinstance(content, list):
            content = " ".join(str(part) for part in content)

        return str(content).strip()

    def plan_subqueries(self, topic: str) -> List[str]:
        prompt = PLANNER_PROMPT.format(topic=topic)

        messages = [
            SystemMessage(
                content=(
                    "You are a precise research planner. "
                    "Always return valid JSON list only."
                )
            ),
            HumanMessage(content=prompt),
        ]

        raw = self._call_llm(messages)

        # Remove markdown code fences if LLM adds them
        if "```" in raw:
            raw = raw.split("```")[1]

            if raw.startswith("json"):
                raw = raw[4:]

        raw = raw.strip()

        try:
            queries = json.loads(raw)

            if isinstance(queries, list):
                return [str(q) for q in queries][:6]

        except Exception:
            pass

        # Fallback
        lines = [
            line.strip("-• ").strip()
            for line in raw.split("\n")
            if line.strip()
        ]

        return lines[:6] if lines else [topic]

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _search_once(self, query: str) -> List[Dict[str, Any]]:
        """
        Single DuckDuckGo request. Raises on failure (including an empty
        result set) so tenacity can retry transient rate limits.
        """
        results = DDGS().text(
            query,
            max_results=self.search_max_results
        )

        if not results:
            raise RuntimeError("DuckDuckGo returned no results")

        return results

    def search(self, query: str) -> List[Dict[str, Any]]:
        """
        Search DuckDuckGo directly using the ddgs package with retries.
        Returns structured results.
        """

        try:
            print(f"Searching DuckDuckGo: {query}")

            results = self._search_once(query)

            cleaned = [
                {
                    "title": item.get("title", "Untitled"),
                    "url": item.get("href", ""),
                    "content": item.get("body", ""),
                    # Real score is assigned during dedupe/ranking.
                    "score": 0.0,
                }
                for item in results
            ]

            print(
                f"Found {len(cleaned)} results for: {query}"
            )

            return cleaned

        except Exception as e:
            print(
                f"Search failed for '{query}': {e}"
            )
            return []

    def parallel_search(
        self,
        queries: List[str]
    ) -> Dict[str, List[Dict]]:

        results = {}

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=3
        ) as executor:

            future_to_query = {
                executor.submit(
                    self.search,
                    q
                ): q
                for q in queries
            }

            for future in concurrent.futures.as_completed(
                future_to_query
            ):

                q = future_to_query[future]

                try:
                    results[q] = future.result()

                except Exception as e:
                    print(
                        f"Query failed '{q}': {e}"
                    )

                    results[q] = []

        return results

    @staticmethod
    def _normalize_url(url: str) -> str:
        """
        Normalize a URL for dedupe: lowercase host, drop www, trailing
        slash, fragment, and tracking parameters (utm_*).
        """
        parsed = urlparse((url or "").strip())

        host = parsed.netloc.lower()
        if host.startswith("www."):
            host = host[4:]

        query = urlencode(
            [
                (key, value)
                for key, value in parse_qsl(
                    parsed.query,
                    keep_blank_values=True
                )
                if not key.lower().startswith("utm_")
            ]
        )

        return urlunparse(
            (
                parsed.scheme.lower(),
                host,
                parsed.path.rstrip("/"),
                "",
                query,
                "",
            )
        )

    @staticmethod
    def _tokenize(text: str) -> set:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if len(token) > 2 and token not in STOPWORDS
        }

    def _score_result(
        self,
        item: Dict[str, Any],
        query: str
    ) -> float:
        """
        Score a result from 0-1 using query relevance, source trust,
        content depth, and recency. Deterministic and API-free.
        """
        title = item.get("title") or ""
        content = item.get("content") or ""
        url = item.get("url") or ""

        query_tokens = self._tokenize(query)

        if query_tokens:
            haystack = self._tokenize(f"{title} {title} {content}")
            relevance = len(query_tokens & haystack) / len(query_tokens)
        else:
            relevance = 0.0

        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]

        trust = 0.5
        for domain, domain_score in TRUSTED_DOMAINS.items():
            if host == domain or host.endswith(f".{domain}"):
                trust = domain_score
                break

        depth = min(len(content) / 600, 1.0)

        current_year = str(datetime.now().year)
        recency = 0.1 if current_year in f"{content} {url}" else 0.0

        score = 0.5 * relevance + 0.3 * trust + 0.2 * depth + recency

        return round(min(score, 1.0), 3)

    def deduplicate_and_rank(
        self,
        all_results: Dict[str, List[Dict]]
    ) -> List[Dict]:

        seen_urls = set()
        unique = []

        for query, items in all_results.items():

            for item in items:

                normalized = self._normalize_url(
                    item.get("url") or ""
                )

                if not normalized:
                    continue

                if normalized in seen_urls:
                    continue

                seen_urls.add(normalized)

                item["source_query"] = query
                item["score"] = self._score_result(item, query)

                unique.append(item)

        unique.sort(
            key=lambda x: x.get(
                "score",
                0
            ),
            reverse=True
        )

        return unique

    def synthesize_report(
        self,
        topic: str,
        search_results: List[Dict]
    ) -> str:

        formatted = []

        for i, r in enumerate(
            search_results,
            1
        ):

            formatted.append(
                f"[{i}] Title: "
                f"{r.get('title')}\n"
                f"URL: "
                f"{r.get('url')}\n"
                f"Content: "
                f"{r.get('content', '')[:1000]}\n"
            )

        search_text = "\n\n".join(
            formatted
        )

        prompt = SYNTHESIS_PROMPT.format(
            topic=topic,
            search_results=search_text
        )

        messages = [
            SystemMessage(
                content=(
                    "You are a professional market "
                    "research analyst. Today's date is "
                    f"{datetime.now().strftime('%B %d, %Y')}."
                )
            ),
            HumanMessage(
                content=prompt
            ),
        ]

        return self._call_llm(messages)

    def run(
        self,
        topic: str,
        progress_callback=None
    ) -> Dict[str, Any]:

        result = {
            "topic": topic,
            "sub_queries": [],
            "raw_results_count": 0,
            "unique_sources": 0,
            "report": "",
            "error": None,
        }

        try:

            if progress_callback:
                progress_callback(
                    "Planning research questions..."
                )

            # --------------------------------
            # STEP 1: PLAN
            # --------------------------------

            sub_queries = self.plan_subqueries(
                topic
            )

            result["sub_queries"] = sub_queries

            if progress_callback:
                progress_callback(
                    f"Searching {len(sub_queries)} queries..."
                )

            # --------------------------------
            # STEP 2: SEARCH
            # --------------------------------

            all_results = self.parallel_search(
                sub_queries
            )

            total_raw = sum(
                len(v)
                for v in all_results.values()
            )

            result["raw_results_count"] = total_raw

            print(
                f"Total raw search results: "
                f"{total_raw}"
            )

            if progress_callback:
                progress_callback(
                    "Cleaning and ranking sources..."
                )

            # --------------------------------
            # STEP 3: CLEAN
            # --------------------------------

            unique_results = (
                self.deduplicate_and_rank(
                    all_results
                )
            )

            result["unique_sources"] = len(
                unique_results
            )

            print(
                f"Unique sources: "
                f"{len(unique_results)}"
            )

            if not unique_results:

                result["error"] = (
                    "No search results found. "
                    "Please try a different topic."
                )

                return result

            if progress_callback:
                progress_callback(
                    "Writing the final report..."
                )

            # --------------------------------
            # STEP 4: SYNTHESIZE
            # --------------------------------

            report = self.synthesize_report(
                topic,
                unique_results
            )

            result["report"] = report

            if progress_callback:
                progress_callback(
                    "Done!"
                )

        except Exception as e:

            print(
                f"Agent error: {e}"
            )

            result["error"] = str(e)

        return result