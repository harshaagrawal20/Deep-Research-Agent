from fastapi import FastAPI
from research import quick_mode, deep_mode
from memory import create_collection
from models import ResearchRequest
from config import QUICK_HARD_TIMEOUT_SECONDS, DEEP_HARD_TIMEOUT_SECONDS
import asyncio

app = FastAPI(title="Technical Deep Research Agent")

# Create collection once at startup
create_collection()

@app.get("/")
def health():
    return {"status": "Research Agent Running"}


@app.post("/research")
async def research_endpoint(request: ResearchRequest):

    if request.mode == "quick":
        try:
            return await asyncio.wait_for(
                quick_mode(request.user_id, request.query),
                timeout=QUICK_HARD_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            return {
                "mode": "quick",
                "error": "Quick mode timed out.",
                "timeout_seconds": QUICK_HARD_TIMEOUT_SECONDS,
                "recovery": "Please narrow the query or retry.",
            }

    elif request.mode == "deep":
        try:
            return await asyncio.wait_for(
                deep_mode(request.user_id, request.query),
                timeout=DEEP_HARD_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            try:
                quick_fallback = await asyncio.wait_for(
                    quick_mode(request.user_id, request.query),
                    timeout=QUICK_HARD_TIMEOUT_SECONDS,
                )
                quick_fallback["mode"] = "deep"
                quick_fallback["downgraded_to"] = "quick"
                quick_fallback["fallback_reason"] = "Deep mode hit hard timeout at API level."
                quick_fallback["timeout_seconds"] = DEEP_HARD_TIMEOUT_SECONDS
                return quick_fallback
            except asyncio.TimeoutError:
                return {
                    "mode": "deep",
                    "error": "Deep mode timed out and quick fallback also timed out.",
                    "deep_timeout_seconds": DEEP_HARD_TIMEOUT_SECONDS,
                    "quick_timeout_seconds": QUICK_HARD_TIMEOUT_SECONDS,
                    "recovery": "Please reduce scope and retry.",
                }

    else:
        return {"error": "Invalid mode. Use 'quick' or 'deep'."}