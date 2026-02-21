from pydantic import BaseModel


class ResearchRequest(BaseModel):
    user_id: str
    mode: str  # "quick" or "deep"
    query: str