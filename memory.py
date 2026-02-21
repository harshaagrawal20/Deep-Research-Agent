from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from sentence_transformers import SentenceTransformer
import uuid
import os
import time

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

qdrant = QdrantClient(url=QDRANT_URL)
model = SentenceTransformer("all-MiniLM-L6-v2")

COLLECTION_NAME = "user_memory"
SOURCE_COLLECTION_NAME = "source_cache"

def _ensure_collection(collection_name):
    try:
        collections = qdrant.get_collections().collections
        existing = {collection.name for collection in collections}
        if collection_name in existing:
            return
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    except Exception:
        return


def create_collection():
    _ensure_collection(COLLECTION_NAME)
    _ensure_collection(SOURCE_COLLECTION_NAME)

def get_embedding(text):
    return model.encode(text).tolist()

def save_memory(user_id, text, mem_type="history", topic=None):
    try:
        vector = get_embedding(text)

        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                {
                    "id": str(uuid.uuid4()),
                    "vector": vector,
                    "payload": {
                        "user_id": user_id,
                        "type": mem_type,
                        "text": text,
                        "topic": topic
                    }
                }
            ]
        )
    except Exception:
        return


def search_memory(user_id, query, mem_type=None):
    try:
        vector = get_embedding(query)

        hits = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=5
        )
    except Exception:
        return []

    results = []

    for point in hits.points:
        if point.payload["user_id"] == user_id:
            if mem_type is None or point.payload["type"] == mem_type:
                results.append(point.payload["text"])

    return results


def cache_sources(query, sources):
    try:
        points = []
        for source in sources:
            text_for_embedding = " ".join(
                [
                    query,
                    source.get("title", ""),
                    source.get("snippet", ""),
                    source.get("source_type", ""),
                ]
            )
            points.append(
                {
                    "id": str(uuid.uuid4()),
                    "vector": get_embedding(text_for_embedding),
                    "payload": {
                        "query": query,
                        "title": source.get("title", ""),
                        "url": source.get("url", ""),
                        "snippet": source.get("snippet", ""),
                        "source_type": source.get("source_type", "web"),
                        "cached_at": time.time(),
                    },
                }
            )

        if not points:
            return

        qdrant.upsert(
            collection_name=SOURCE_COLLECTION_NAME,
            points=points,
        )
    except Exception:
        return


def search_source_cache(query, limit=6):
    try:
        vector = get_embedding(query)
        hits = qdrant.query_points(
            collection_name=SOURCE_COLLECTION_NAME,
            query=vector,
            limit=limit,
        )
    except Exception:
        return []

    results = []
    seen = set()

    for point in hits.points:
        payload = point.payload or {}
        url = payload.get("url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "title": payload.get("title", url),
                "url": url,
                "snippet": payload.get("snippet", ""),
                "source_type": payload.get("source_type", "web"),
            }
        )

    return results