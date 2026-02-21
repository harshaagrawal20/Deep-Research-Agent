import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
from memory import search_source_cache, cache_sources


USER_AGENT = "Mozilla/5.0 (compatible; TechnicalResearchAgent/1.0)"

RAG_ANCHOR_TERMS = [
    "rag",
    "retrieval augmented generation",
    "retrieval-augmented generation",
    "retrieval",
    "llm",
    "embedding",
    "vector",
    "faiss",
    "hnsw",
    "semantic chunk",
    "context window",
    "retriever",
]

RAG_OFF_TOPIC_TERMS = [
    "image generation",
    "vision transformer",
    "speech",
    "audio",
    "online go",
    "board game",
    "particle physics",
    "lhcb",
]

RAG_TRUSTED_DOMAIN_HINTS = [
    "arxiv.org",
    "weaviate.io",
    "langchain.com",
    "docs.llamaindex.ai",
    "community.databricks.com",
    "snowflake.com",
    "medium.com",
]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _build_topic_constraints(query: str) -> Dict:
    query_lower = query.lower()

    rag_signals = any(
        term in query_lower
        for term in [
            "rag",
            "retrieval augmented generation",
            "retrieval-augmented generation",
            "vector search",
            "faiss",
            "hnsw",
            "llm",
            "retriever",
            "semantic chunk",
            "context window",
        ]
    )

    chunk_followup_signal = "chunk" in query_lower and (
        "earlier report" in query_lower
        or "go deeper" in query_lower
        or "tradeoff" in query_lower
        or "retrieval" in query_lower
    )

    if rag_signals or chunk_followup_signal:
        return {
            "topic": "rag_chunking",
            "must_match_any": RAG_ANCHOR_TERMS,
            "query_boost": "RAG retrieval augmented generation vector embedding FAISS HNSW context window",
        }

    return {
        "topic": "general",
        "must_match_any": [],
        "query_boost": "",
    }


def _source_text(source: Dict) -> str:
    combined = " ".join(
        [
            source.get("title", ""),
            source.get("snippet", ""),
            source.get("url", ""),
            source.get("source_type", ""),
        ]
    )
    return _normalize_whitespace(combined).lower()


def _query_terms(query: str) -> List[str]:
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", query.lower())
    stopwords = {
        "from", "your", "with", "that", "this", "have", "what", "when", "where", "which",
        "about", "into", "than", "then", "also", "more", "less", "been", "were", "them",
        "they", "their", "there", "earlier", "report", "deeper", "go", "size", "tradeoffs",
    }
    return [term for term in terms if term not in stopwords]


def _contains_term(text: str, term: str) -> bool:
    normalized_text = text.lower()
    normalized_term = term.lower().strip()

    if not normalized_term:
        return False

    if " " in normalized_term or "-" in normalized_term:
        return normalized_term in normalized_text

    pattern = rf"\b{re.escape(normalized_term)}\b"
    return re.search(pattern, normalized_text) is not None


def _score_source(source: Dict, query: str, constraints: Dict) -> float:
    text = _source_text(source)
    terms = _query_terms(query)
    url = (source.get("url", "") or "").lower()

    lexical_hits = sum(1 for term in terms if _contains_term(text, term))
    anchor_terms = constraints.get("must_match_any", [])
    anchor_hits = sum(1 for term in anchor_terms if _contains_term(text, term))

    score = float(lexical_hits)
    if constraints.get("topic") == "rag_chunking":
        score += anchor_hits * 3.0
        if anchor_hits == 0:
            score -= 100.0

        off_topic_hits = sum(1 for term in RAG_OFF_TOPIC_TERMS if _contains_term(text, term))
        score -= off_topic_hits * 8.0

        trusted_hits = sum(1 for domain in RAG_TRUSTED_DOMAIN_HINTS if domain in url)
        score += trusted_hits * 2.0

        if "retrieval-augmented generation" not in text and "rag" not in text and "llm" not in text:
            score -= 12.0

    if source.get("source_type") in {"documentation", "research_paper", "code_repository"}:
        score += 1.5

    return score


def _is_off_topic_for_rag_chunking(source: Dict, query: str) -> bool:
    text = _source_text(source)
    query_text = query.lower()

    for term in RAG_OFF_TOPIC_TERMS:
        if _contains_term(text, term) and not _contains_term(query_text, term):
            return True
    return False


def _rerank_and_filter_sources(sources: List[Dict], query: str, target_count: int, constraints: Dict) -> Tuple[List[Dict], int]:
    if not sources:
        return [], 0

    scored = []
    strict_filtered = []
    for source in sources:
        score = _score_source(source, query, constraints)
        scored.append((source, score))

        if constraints.get("topic") == "rag_chunking":
            text = _source_text(source)
            anchor_hits = sum(1 for term in constraints.get("must_match_any", []) if _contains_term(text, term))
            if anchor_hits > 0 and not _is_off_topic_for_rag_chunking(source, query):
                strict_filtered.append((source, score))

    scored.sort(key=lambda item: item[1], reverse=True)

    if constraints.get("topic") == "rag_chunking":
        strict_filtered.sort(key=lambda item: item[1], reverse=True)
        filtered = [source for source, score in strict_filtered if score > -50.0]
    else:
        filtered = [source for source, score in scored if score > -50.0]

    if not filtered and constraints.get("topic") != "rag_chunking":
        filtered = [source for source, _ in scored]

    trimmed = filtered[:target_count]
    filtered_out = max(0, len(sources) - len(trimmed))
    return trimmed, filtered_out


def _http_get(url: str, timeout_seconds: int = 8, headers: Dict[str, str] | None = None) -> str:
    request_headers = {"User-Agent": USER_AGENT}
    if headers:
        request_headers.update(headers)

    request = urllib.request.Request(url, headers=request_headers)
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return response.read().decode("utf-8", errors="ignore")


def _strip_html(text: str) -> str:
    text = re.sub(r"<script[\\s\\S]*?</script>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<style[\\s\\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def _truncate(text: str, max_len: int = 600) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _extract_domain(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc.lower()
    except Exception:
        return ""


def _infer_source_type(url: str, title: str = "") -> str:
    domain = _extract_domain(url)
    title_lower = title.lower()

    if "github.com" in domain:
        return "code_repository"
    if "arxiv.org" in domain:
        return "research_paper"
    if "readthedocs" in domain or "docs." in domain or "/docs" in url.lower() or "documentation" in title_lower:
        return "documentation"
    if "medium.com" in domain or "dev.to" in domain or "substack" in domain or "blog." in domain:
        return "blog"
    return "web"


def _extract_duckduckgo_results(html: str, max_results: int) -> List[Dict]:
    results: List[Dict] = []
    pattern = re.compile(
        r'<a[^>]*class="[^\"]*result__a[^\"]*"[^>]*href="([^\"]+)"[^>]*>(.*?)</a>',
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(html):
        raw_href = match.group(1)
        title_html = match.group(2)
        title = _strip_html(title_html)

        if "uddg=" in raw_href:
            parsed = urllib.parse.urlparse(raw_href)
            query = urllib.parse.parse_qs(parsed.query)
            href = urllib.parse.unquote(query.get("uddg", [raw_href])[0])
        else:
            href = raw_href

        if not href.startswith("http"):
            continue

        results.append(
            {
                "title": title or href,
                "url": href,
                "snippet": "",
                "source_type": _infer_source_type(href, title),
            }
        )

        if len(results) >= max_results:
            break

    return results


def search_web(query: str, max_results: int = 6, timeout_seconds: int = 8) -> List[Dict]:
    encoded_query = urllib.parse.quote_plus(query)
    ddg_url = f"https://duckduckgo.com/html/?q={encoded_query}"

    try:
        html = _http_get(ddg_url, timeout_seconds=timeout_seconds)
        return _extract_duckduckgo_results(html, max_results=max_results)
    except Exception:
        return []


def search_arxiv(query: str, max_results: int = 3, timeout_seconds: int = 8) -> List[Dict]:
    encoded_query = urllib.parse.quote_plus(query)
    url = (
        "http://export.arxiv.org/api/query?"
        f"search_query=all:{encoded_query}&start=0&max_results={max_results}"
    )

    try:
        xml_data = _http_get(url, timeout_seconds=timeout_seconds)
        root = ET.fromstring(xml_data)
    except Exception:
        return []

    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    results: List[Dict] = []

    for entry in root.findall("atom:entry", namespace):
        title = (entry.findtext("atom:title", default="", namespaces=namespace) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=namespace) or "").strip()
        link = ""
        for link_elem in entry.findall("atom:link", namespace):
            href = link_elem.attrib.get("href", "")
            rel = link_elem.attrib.get("rel", "")
            if rel == "alternate" and href:
                link = href
                break
        if not link:
            link = "https://arxiv.org"

        results.append(
            {
                "title": title,
                "url": link,
                "snippet": _truncate(summary, 500),
                "source_type": "research_paper",
            }
        )

    return results


def search_github_repositories(query: str, max_results: int = 3, timeout_seconds: int = 8) -> List[Dict]:
    encoded_query = urllib.parse.quote_plus(query)
    url = f"https://api.github.com/search/repositories?q={encoded_query}&sort=stars&order=desc&per_page={max_results}"

    try:
        response = _http_get(url, timeout_seconds=timeout_seconds)
        payload = json.loads(response)
        items = payload.get("items", [])
    except Exception:
        return []

    results: List[Dict] = []
    for item in items:
        full_name = item.get("full_name", "")
        repo_url = item.get("html_url", "")
        description = item.get("description", "") or ""
        readme_snippet = ""

        if full_name:
            readme_api_url = f"https://api.github.com/repos/{full_name}/readme"
            try:
                readme_raw = _http_get(
                    readme_api_url,
                    timeout_seconds=timeout_seconds,
                    headers={"Accept": "application/vnd.github.raw+json"},
                )
                readme_snippet = _truncate(_strip_html(readme_raw), 500)
            except Exception:
                readme_snippet = ""

        snippet_parts = [description.strip(), readme_snippet.strip()]
        snippet = " ".join([part for part in snippet_parts if part])

        results.append(
            {
                "title": full_name or repo_url,
                "url": repo_url,
                "snippet": _truncate(snippet, 500),
                "source_type": "code_repository",
            }
        )

    return results


def _enrich_with_page_excerpt(source: Dict, timeout_seconds: int = 6) -> Dict:
    if source.get("source_type") == "code_repository":
        return source

    if source.get("snippet"):
        return source

    url = source.get("url", "")
    if not url.startswith("http"):
        return source

    try:
        html = _http_get(url, timeout_seconds=timeout_seconds)
        text = _strip_html(html)
        source["snippet"] = _truncate(text, 500)
    except Exception:
        source["snippet"] = ""

    return source


def gather_sources_with_stats(query: str, target_count: int = 10, time_budget_seconds: int = 18) -> Tuple[List[Dict], Dict]:
    deadline = time.time() + time_budget_seconds
    gathered: List[Dict] = []
    seen_urls = set()
    constraints = _build_topic_constraints(query)
    retrieval_query = query
    if constraints.get("query_boost"):
        retrieval_query = f"{query} {constraints['query_boost']}"

    stats = {
        "cache_hits": 0,
        "live_calls": 0,
        "enrichment_calls": 0,
        "total_sources": 0,
        "topic": constraints.get("topic", "general"),
        "filtered_out": 0,
    }

    def add_sources(sources: List[Dict]):
        for source in sources:
            url = source.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            gathered.append(source)
            if len(gathered) >= target_count:
                break

    if time.time() < deadline:
        cached_sources = search_source_cache(retrieval_query, limit=max(3, target_count // 2))
        stats["cache_hits"] = len(cached_sources)
        add_sources(cached_sources)

    if len(gathered) < target_count and time.time() < deadline:
        stats["live_calls"] += 1
        add_sources(search_arxiv(retrieval_query, max_results=3, timeout_seconds=6))

    if len(gathered) < target_count and time.time() < deadline:
        stats["live_calls"] += 1
        add_sources(search_github_repositories(retrieval_query, max_results=3, timeout_seconds=6))

    if len(gathered) < target_count and time.time() < deadline:
        stats["live_calls"] += 1
        add_sources(search_web(retrieval_query, max_results=8, timeout_seconds=6))

    enriched: List[Dict] = []
    for source in gathered:
        if time.time() >= deadline:
            break
        stats["enrichment_calls"] += 1
        enriched.append(_enrich_with_page_excerpt(source, timeout_seconds=4))

    reranked, filtered_out = _rerank_and_filter_sources(
        enriched,
        query=query,
        target_count=target_count,
        constraints=constraints,
    )

    final_sources = reranked
    stats["filtered_out"] = filtered_out
    cache_sources(retrieval_query, final_sources)
    stats["total_sources"] = len(final_sources)

    for index, source in enumerate(final_sources, start=1):
        source["citation_id"] = f"S{index}"

    return final_sources, stats


def gather_sources(query: str, target_count: int = 10, time_budget_seconds: int = 18) -> List[Dict]:
    sources, _ = gather_sources_with_stats(
        query,
        target_count=target_count,
        time_budget_seconds=time_budget_seconds,
    )
    return sources
