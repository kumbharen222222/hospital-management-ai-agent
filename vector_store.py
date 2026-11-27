"""vector_store.py – Qdrant Vector Store for semantic knowledge retrieval"""
import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from sentence_transformers import SentenceTransformer


QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "hospital_knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
VECTOR_SIZE = 384


class VectorStore:
    """Qdrant-backed semantic vector store for facts and corrections."""

    def __init__(self, host=None, port=None):
        self.host = host or QDRANT_HOST
        self.port = int(port or QDRANT_PORT)
        self.client = QdrantClient(host=self.host, port=self.port, timeout=10)
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        self._ensure_collection()

    def _ensure_collection(self):
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )
            print(f"[qdrant] Created collection '{COLLECTION_NAME}'")

    def add_fact(self, text, category="general", source="conversation"):
        """Embed and store a learned fact in Qdrant."""
        vector = self.encoder.encode(text).tolist()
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
        return point_id

    def add_correction(self, question, wrong_answer, correct_answer):
        """Embed and store a user correction in Qdrant."""
        text = f"Q: {question} | Correct: {correct_answer}"
        vector = self.encoder.encode(text).tolist()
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
        return point_id

    def search(self, query, category=None, limit=5, score_threshold=0.3):
        """Search Qdrant for semantically similar entries."""
        vector = self.encoder.encode(query).tolist()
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

        return [
            {
                "text": r.payload.get("text", ""),
                "score": r.score,
                "payload": r.payload,
            }
            for r in results
        ]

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
            "total_points": info.points_count,
        }
