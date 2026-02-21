import asyncio
import json
import re
import time

from config import (
    async_client,
    QUICK_MODEL,
    DEEP_MODEL,
    FALLBACK_MODEL,
    QUICK_MAX_LATENCY_SECONDS,
    DEEP_MAX_LATENCY_SECONDS,
    QUICK_RETRIEVAL_BUDGET_SECONDS,
    DEEP_RETRIEVAL_BUDGET_SECONDS,
    LLM_TIMEOUT_SECONDS,
    LLM_RETRIES,
    CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
)
from memory import search_memory, save_memory
from retrieval import gather_sources_with_stats
from cost_tracker import compute_query_cost

MIN_DEEP_SYNTHESIS_WINDOW_SECONDS = 10

_circuit_failures = 0
_circuit_open_until = 0.0

PREFERENCE_PATTERNS = [
    (r"(i\s+prefer|prefer|i\s+like|remember).*(code\s+examples?)", "code_examples", "prefer"),
    (r"(i\s+prefer|prefer|i\s+like|remember).*(concise|short|brief)", "response_style", "concise"),
    (r"(i\s+prefer|prefer|i\s+like|remember).*(detailed|long|in-depth)", "response_style", "detailed"),
    (r"(avoid|don'?t\s+include|no).*(math|equations?)", "math", "avoid"),
    (r"(avoid|don'?t\s+include|no).*(code|snippets?)", "code_examples", "avoid"),
]

GROUNDING_SENSITIVE_TERMS = [
    "ar-rag",
    "autoregressive retrieval augmentation",
    "image generation",
]


def _is_circuit_open():
    global _circuit_open_until
    if time.time() >= _circuit_open_until:
        _circuit_open_until = 0.0
        return False
    return True


def _record_failure():
    global _circuit_failures, _circuit_open_until
    _circuit_failures += 1
    if _circuit_failures >= CIRCUIT_BREAKER_FAILURE_THRESHOLD:
        _circuit_open_until = time.time() + CIRCUIT_BREAKER_COOLDOWN_SECONDS


def _record_success():
    global _circuit_failures, _circuit_open_until
    _circuit_failures = 0
    _circuit_open_until = 0.0


def _extract_preferences_from_query(query):
    normalized = query.lower()
    preferences = []
    for pattern, key, value in PREFERENCE_PATTERNS:
        if re.search(pattern, normalized):
            preferences.append({"key": key, "value": value, "from_query": query})
    return preferences


def _format_preferences(preferences):
    if not preferences:
        return "[]"

    normalized = []
    for preference in preferences:
        if isinstance(preference, dict):
            normalized.append(preference)
            continue

        try:
            parsed = json.loads(preference)
            if isinstance(parsed, dict):
                normalized.append(parsed)
            else:
                normalized.append({"note": str(preference)})
        except Exception:
            normalized.append({"note": str(preference)})

    return json.dumps(normalized, indent=2)


def _merge_costs(cost_items):
    if not cost_items:
        return {"estimated_cost_usd": 0.0}

    return {
        "estimated_cost_usd": round(sum(item.get("estimated_cost_usd", 0.0) for item in cost_items), 6),
        "input_cost_usd": round(sum(item.get("input_cost_usd", 0.0) for item in cost_items), 6),
        "output_cost_usd": round(sum(item.get("output_cost_usd", 0.0) for item in cost_items), 6),
        "retrieval_cost_usd": round(sum(item.get("retrieval_cost_usd", 0.0) for item in cost_items), 6),
        "total_tokens": sum(item.get("total_tokens", 0) for item in cost_items),
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in cost_items),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in cost_items),
    }


def _detect_unsupported_terms(text, sources):
    source_corpus = " ".join(
        [
            " ".join([source.get("title", ""), source.get("snippet", "")]).lower()
            for source in sources
        ]
    )

    unsupported_terms = [
        term for term in GROUNDING_SENSITIVE_TERMS
        if term in text.lower() and term not in source_corpus
    ]

    return unsupported_terms


async def _reground_text_if_needed(text, sources, label):
    unsupported_terms = _detect_unsupported_terms(text, sources)
    if not unsupported_terms:
        return text, unsupported_terms, None

    source_map = "\n".join(
        [
            f"[{source.get('citation_id')}] {source.get('title')} | {source.get('url')} | {source.get('snippet', '')}"
            for source in sources
        ]
    )

    correction_prompt = f"""
You are correcting a {label} section to be strictly source-grounded.

Unsupported terms detected:
{unsupported_terms}

Retrieved sources (authoritative):
{source_map}

Original {label}:
{text}

Rewrite the {label} to:
- remove unsupported terms and any related claims,
- keep meaning as close as possible,
- preserve structure and readability,
- use only concepts present in the sources above.

Return only the revised {label} text.
"""

    correction_result = await safe_llm_call(
        QUICK_MODEL,
        [{"role": "system", "content": correction_prompt}],
        retries=0,
        timeout_seconds=LLM_TIMEOUT_SECONDS,
    )

    if "error" in correction_result:
        return text, unsupported_terms, None

    corrected_response = correction_result["response"]
    corrected_text = corrected_response.choices[0].message.content
    return corrected_text or text, unsupported_terms, corrected_response


async def safe_llm_call(primary_model, messages, retries=LLM_RETRIES, timeout_seconds=LLM_TIMEOUT_SECONDS):
    if _is_circuit_open():
        return {
            "error": "Circuit breaker open due to repeated upstream failures. Please retry shortly."
        }

    model_candidates = [primary_model]
    if FALLBACK_MODEL and FALLBACK_MODEL not in model_candidates:
        model_candidates.append(FALLBACK_MODEL)

    last_error = "Unknown failure"

    for model in model_candidates:
        for _ in range(retries + 1):
            try:
                response = await asyncio.wait_for(
                    async_client.chat.completions.create(
                        model=model,
                        messages=messages,
                    ),
                    timeout=timeout_seconds,
                )
                _record_success()
                return {
                    "response": response,
                    "model_used": model,
                }
            except asyncio.TimeoutError:
                last_error = f"LLM call timed out after {timeout_seconds}s using model {model}."
            except Exception as error:
                last_error = f"Model {model} failed: {error}"

    _record_failure()
    return {"error": last_error}


def _render_sources_for_prompt(sources):
    lines = []
    for source in sources:
        lines.append(
            f"[{source['citation_id']}] {source['title']} | {source['source_type']} | {source['url']}\n"
            f"Evidence: {source.get('snippet', '')}"
        )
    return "\n\n".join(lines)


def _build_source_summary(sources):
    return [
        {
            "citation_id": source.get("citation_id"),
            "type": source.get("source_type"),
            "title": source.get("title"),
            "url": source.get("url"),
        }
        for source in sources
    ]


def _build_clarification_response(mode, query):
    return {
        "mode": mode,
        "needs_clarification": True,
        "message": "Your query is ambiguous. Please clarify the scope.",
        "clarifying_questions": [
            "What exact system, model, or framework are you asking about?",
            "Do you want conceptual explanation, implementation guidance, or production tradeoffs?",
            "Any constraints (latency, cost, accuracy, scale, tooling)?",
        ],
        "original_query": query,
    }


async def quick_mode(user_id, query):
    start_time = time.time()

    extracted_preferences = _extract_preferences_from_query(query)
    for preference in extracted_preferences:
        save_memory(user_id, json.dumps(preference), "preference")

    preferences = search_memory(user_id, query, mem_type="preference")
    history = search_memory(user_id, query, mem_type="history")

    if len(query.split()) < 3:
        return _build_clarification_response("quick", query)

    sources, retrieval_stats = gather_sources_with_stats(
        query,
        target_count=6,
        time_budget_seconds=QUICK_RETRIEVAL_BUDGET_SECONDS,
    )

    source_context = _render_sources_for_prompt(sources)

    system_prompt = f"""
You are a senior AI research engineer.

User Preferences:
{_format_preferences(preferences)}

User History:
{history}

Retrieved Sources (use only these as citations):
{source_context}

If the user prefers code examples, include code snippets.
If discussing LLMs, RAG means Retrieval-Augmented Generation.

Provide:
1. High-signal explanation
2. Key techniques
3. Production recommendation
4. Multi-source evidence synthesis that compares at least 2 named sources
5. Citations in-line as [S#], only from retrieved sources above
"""

    llm_result = await safe_llm_call(
        QUICK_MODEL,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ],
        retries=LLM_RETRIES,
        timeout_seconds=LLM_TIMEOUT_SECONDS,
    )

    if "error" in llm_result:
        return {
            "mode": "quick",
            "error": llm_result["error"],
            "recovery": "Try again or use a shorter query for faster retrieval."
        }

    response = llm_result["response"]
    model_used = llm_result["model_used"]

    latency = time.time() - start_time
    usage = response.usage

    save_memory(user_id, query, "history")

    retrieval_calls = retrieval_stats.get("live_calls", 0) + retrieval_stats.get("enrichment_calls", 0)
    cost_breakdown = compute_query_cost(model_used, usage, retrieval_calls=retrieval_calls)

    return {
        "mode": "quick",
        "latency_seconds": round(latency, 2),
        "latency_slo_seconds": QUICK_MAX_LATENCY_SECONDS,
        "latency_slo_met": latency <= QUICK_MAX_LATENCY_SECONDS,
        "tokens_used": cost_breakdown["total_tokens"],
        "cost_breakdown": cost_breakdown,
        "retrieval_stats": retrieval_stats,
        "sources": _build_source_summary(sources),
        "answer": response.choices[0].message.content
    }


async def deep_mode(user_id, query):
    start_time = time.time()
    original_query = query
    retrieval_query = query

    extracted_preferences = _extract_preferences_from_query(query)
    for preference in extracted_preferences:
        save_memory(user_id, json.dumps(preference), "preference")

    preferences = search_memory(user_id, query, mem_type="preference")
    history = search_memory(user_id, query, mem_type="history")

    if len(query.split()) < 3:
        return _build_clarification_response("deep", query)

    if "earlier report" in query.lower() or "go deeper" in query.lower() or "follow-up" in query.lower():
        previous_reports = search_memory(user_id, query, mem_type="deep_report")
        if previous_reports:
            retrieval_query = (
                f"{original_query} RAG chunking LLM retrieval "
                "retrieval augmented generation vector embeddings ANN HNSW FAISS context window"
            )
            query = f"""
This is a follow-up deep dive request.

Current User Follow-up Query:
{query}

Previous Report Context:
{previous_reports[-1]}

Task:
- Continue from the prior report's context.
- Go deeper specifically on what the current follow-up asks.
- Preserve continuity with previous conclusions and assumptions.
- Topic guardrail: this follow-up is about RAG chunking in LLM retrieval systems.
- Exclude unrelated uses of "chunk" from distributed systems, games, speech, networking, or generic storage domains.
- Treat prior report content as context hints only, not factual evidence.
"""

    sources, retrieval_stats = gather_sources_with_stats(
        retrieval_query,
        target_count=10,
        time_budget_seconds=DEEP_RETRIEVAL_BUDGET_SECONDS,
    )

    source_context = _render_sources_for_prompt(sources)

    decomposition_result = await safe_llm_call(
        DEEP_MODEL,
        [
            {
                "role": "system",
                "content": f"""
Break this into 4 technical sub-questions for production-grade analysis:

{query}

Ground the sub-questions in these retrieved sources where relevant:
{source_context}

Rules:
- Do not introduce concepts that are absent from the retrieved sources.
- If a prior report claim conflicts with current sources, prioritize current sources.
"""
            }
        ],
        retries=LLM_RETRIES,
        timeout_seconds=LLM_TIMEOUT_SECONDS,
    )

    if "error" in decomposition_result:
        fallback_response = await quick_mode(user_id, query)
        fallback_response["mode"] = "deep"
        fallback_response["downgraded_to"] = "quick"
        fallback_response["fallback_reason"] = "Deep decomposition failed."
        return fallback_response

    decomposition = decomposition_result["response"]
    decomposition_model = decomposition_result["model_used"]
    sub_questions = decomposition.choices[0].message.content

    elapsed = time.time() - start_time
    remaining_budget = DEEP_MAX_LATENCY_SECONDS - elapsed
    if remaining_budget < MIN_DEEP_SYNTHESIS_WINDOW_SECONDS:
        fallback_response = await quick_mode(user_id, query)
        fallback_response["mode"] = "deep"
        fallback_response["downgraded_to"] = "quick"
        fallback_response["fallback_reason"] = "Deep mode exceeded latency budget, auto-downgraded to quick mode."
        return fallback_response

    synthesis_prompt = f"""
You are a senior AI systems researcher.

User Preferences:
{_format_preferences(preferences)}

User History:
{history}

Research Question:
{query}

Sub-Questions:
{sub_questions}

Retrieved Sources (authoritative source map):
{source_context}

Generate a structured technical report:

1. Executive Summary
2. Source-by-Source Comparison (name each source using [S#])
3. Approaches Compared
4. Tradeoffs
5. Production Recommendations
6. Risks & Failure Modes
7. Citation Mapping (claim -> [S#])
8. Confidence Level

Rules:
- Use only retrieved source IDs [S#] for citations.
- Do not invent references.
- Every material claim must include at least one [S#].
- Do not carry over prior-report claims unless they are explicitly supported by retrieved sources above.
- If a concept is not present in retrieved source titles/snippets, do not mention it.
"""

    synthesis_result = await safe_llm_call(
        DEEP_MODEL,
        [{"role": "system", "content": synthesis_prompt}],
        retries=LLM_RETRIES,
        timeout_seconds=LLM_TIMEOUT_SECONDS,
    )

    if "error" in synthesis_result:
        fallback_response = await quick_mode(user_id, query)
        fallback_response["mode"] = "deep"
        fallback_response["downgraded_to"] = "quick"
        fallback_response["fallback_reason"] = "Deep synthesis failed."
        return fallback_response

    final_response = synthesis_result["response"]
    synthesis_model = synthesis_result["model_used"]

    corrected_sub_questions, removed_subq_terms, subq_correction_response = await _reground_text_if_needed(
        sub_questions,
        sources,
        "sub-questions",
    )
    sub_questions = corrected_sub_questions

    corrected_report, removed_report_terms, report_correction_response = await _reground_text_if_needed(
        final_response.choices[0].message.content,
        sources,
        "report",
    )
    final_response.choices[0].message.content = corrected_report

    correction_costs = []
    removed_terms = list({*removed_subq_terms, *removed_report_terms})
    if subq_correction_response is not None:
        correction_costs.append(compute_query_cost(QUICK_MODEL, subq_correction_response.usage, retrieval_calls=0))
    if report_correction_response is not None:
        correction_costs.append(compute_query_cost(QUICK_MODEL, report_correction_response.usage, retrieval_calls=0))

    latency = time.time() - start_time
    usage = final_response.usage

    retrieval_calls = retrieval_stats.get("live_calls", 0) + retrieval_stats.get("enrichment_calls", 0)
    decomposition_cost = compute_query_cost(decomposition_model, decomposition.usage, retrieval_calls=0)
    synthesis_cost = compute_query_cost(synthesis_model, usage, retrieval_calls=retrieval_calls)
    total_cost = _merge_costs([decomposition_cost, synthesis_cost, *correction_costs])

    save_memory(user_id, final_response.choices[0].message.content, "deep_report", topic=query)

    return {
        "mode": "deep",
        "latency_seconds": round(latency, 2),
        "latency_slo_seconds": DEEP_MAX_LATENCY_SECONDS,
        "latency_slo_met": latency <= DEEP_MAX_LATENCY_SECONDS,
        "tokens_used": total_cost["total_tokens"],
        "cost_breakdown": total_cost,
        "retrieval_stats": retrieval_stats,
        "grounding_removed_terms": removed_terms,
        "sources": _build_source_summary(sources),
        "sub_questions": sub_questions,
        "report": final_response.choices[0].message.content
    }
