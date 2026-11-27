"""vector_store.py – Qdrant Vector Store for semantic knowledge retrieval"""
import os
import uuid
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_local")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "hospital_knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"


class VectorStore:
    """Qdrant-backed semantic vector store for facts and corrections."""

    def __init__(self, host=None, port=None):
        self.host = host or QDRANT_HOST
        self.port = int(port or QDRANT_PORT)

        # Connect to Qdrant server (Docker), or fall back to local Qdrant storage
        try:
            client = QdrantClient(host=self.host, port=self.port, timeout=3)
            client.get_collections()
            self.client = client
            self.mode = f"server ({self.host}:{self.port})"
        except Exception:
            self.client = QdrantClient(path=QDRANT_PATH)
            self.mode = f"local ({QDRANT_PATH})"

        # Use sentence-transformers if available, otherwise Gemini embeddings
        if SentenceTransformer is not None:
            self.encoder = SentenceTransformer(EMBEDDING_MODEL)
            self.vector_size = 384
        elif GEMINI_API_KEY:
            self.encoder = None
            self.vector_size = len(self._embed_gemini("init"))
        else:
            raise RuntimeError("Neither sentence-transformers nor GEMINI_API_KEY is available")

        self._ensure_collection()
        print(f"[qdrant] Connected ({self.mode}), collection='{COLLECTION_NAME}'")

    def _embed_gemini(self, text):
        resp = requests.post(
            f"{GEMINI_EMBED_URL}?key={GEMINI_API_KEY}",
            json={"content": {"parts": [{"text": text}]}},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]["values"]

    def _encode(self, text):
        if self.encoder is not None:
            return self.encoder.encode(text).tolist()
        return self._embed_gemini(text)

    def _ensure_collection(self):
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            print(f"[qdrant] Created collection '{COLLECTION_NAME}' ({self.mode})")

    def add_fact(self, text, category="general", source="conversation"):
        """Embed and store a learned fact in Qdrant."""
        vector = self._encode(text)
        point_id = str(uuid.uuid4())
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "text": text,
                        "category": category,
                        "source": source,
                    },
                )
            ],
        )
        print(f"[qdrant] UPSERT fact ({point_id[:8]}): {text[:80]}")
        print(f"[qdrant] UPSERT correction ({point_id[:8]}): {text[:80]}")
        return point_id

    def add_correction(self, question, wrong_answer, correct_answer):
        """Embed and store a user correction in Qdrant."""
        text = f"Q: {question} | Correct: {correct_answer}"
        vector = self._encode(text)
        point_id = str(uuid.uuid4())
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "text": text,
                        "question": question,
                        "wrong_answer": wrong_answer,
                        "correct_answer": correct_answer,
                        "category": "correction",
                        "source": "user_feedback",
                    },
                )
            ],
        )
        print(f"[qdrant] UPSERT fact ({point_id[:8]}): {text[:80]}")
        print(f"[qdrant] UPSERT correction ({point_id[:8]}): {text[:80]}")
        return point_id

    def search(self, query, category=None, limit=5, score_threshold=0.3):
        """Search Qdrant for semantically similar entries."""
        vector = self._encode(query)
        query_filter = None
        if category:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="category",
                        match=MatchValue(value=category),
                    )
                ]
            )
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold,
            )
            results = response.points
        else:
            results = self.client.search(
                collection_name=COLLECTION_NAME,
                query_vector=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold,
            )

        hits = [
            {
                "text": r.payload.get("text", ""),
                "score": r.score,
                "payload": r.payload,
            }
            for r in results
        ]
        print(f"[qdrant] SEARCH category={category or 'all'} query='{query[:40]}' -> {len(hits)} hit(s)")
        return hits

    def search_corrections(self, query, limit=3):
        """Retrieve relevant corrections formatted like KnowledgeBase corrections."""
        hits = self.search(query, category="correction", limit=limit)
        return [
            {
                "question": h["payload"].get("question", ""),
                "wrong_answer": h["payload"].get("wrong_answer", ""),
                "correct_answer": h["payload"].get("correct_answer", ""),
                "score": h["score"],
            }
            for h in hits
        ]

    def search_facts(self, query, limit=5):
        """Retrieve relevant facts."""
        return self.search(query, category="general", limit=limit)

    def get_collection_info(self):
        """Return Qdrant collection statistics."""
        info = self.client.get_collection(COLLECTION_NAME)
        return {
            "collection": COLLECTION_NAME,
            "mode": self.mode,
            "total_points": info.points_count,
        }

    def list_points(self, limit=20):
        """Return stored points and payloads from Qdrant."""
        points, _ = self.client.scroll(
            collection_name=COLLECTION_NAME,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            {"id": str(p.id), "payload": p.payload}
            for p in points
        ]
