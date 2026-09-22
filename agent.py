import os
import json
import concurrent.futures
from typing import List, Dict, Any, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from ddgs import DDGS
from langchain_core.messages import HumanMessage, SystemMessage

from prompts import PLANNER_PROMPT, SYNTHESIS_PROMPT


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
                model="gemini-3.5-flash",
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

    def search(self, query: str) -> List[Dict[str, Any]]:
        """
        Search DuckDuckGo directly using the ddgs package.
        Returns structured results.
        """

        try:
            print(f"Searching DuckDuckGo: {query}")

            results = DDGS().text(
                query,
                max_results=self.search_max_results
            )

            cleaned = []

            for item in results:
                cleaned.append(
                    {
                        "title": item.get(
                            "title",
                            "Untitled"
                        ),
                        "url": item.get(
                            "href",
                            ""
                        ),
                        "content": item.get(
                            "body",
                            ""
                        ),
                        "score": 0.7,
                    }
                )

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

    def deduplicate_and_rank(
        self,
        all_results: Dict[str, List[Dict]]
    ) -> List[Dict]:

        seen_urls = set()
        unique = []

        for query, items in all_results.items():

            for item in items:

                url = (
                    item.get("url") or ""
                ).rstrip("/")

                if not url:
                    continue

                if url in seen_urls:
                    continue

                seen_urls.add(url)

                item["source_query"] = query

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