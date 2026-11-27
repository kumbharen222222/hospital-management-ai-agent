"""
agent.py – Self-Learning Hospital Management AI Agent

Integrates Google Gemini API with Mem0 memory and a local knowledge base
that grows smarter with every interaction through:
  1. Feedback-based learning (user rates responses)
  2. Correction learning (remembers and avoids past mistakes)
  3. Fact extraction (mines conversations for reusable knowledge)
  4. FAQ caching (caches high-quality answers for common questions)
  5. User preference learning (adapts to individual user styles)
"""
import os
import json
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from knowledge_base import KnowledgeBase
from learner import Learner

try:
    from vector_store import VectorStore
except ImportError:
    VectorStore = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MEM0_API_KEY = os.getenv("MEM0_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
SYSTEM_PROMPT = os.getenv(
    "AGENT_SYSTEM_PROMPT",
    (
        "You are a helpful AI assistant for a hospital management system. "
        "You can help with patient queries, appointment scheduling, "
        "hospital policies, resource management, and general medical "
        "information. Keep responses concise, accurate, and professional. "
        "If you have learned corrections or facts from past interactions, "
        "incorporate them into your answers."
    ),
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MEM0_BASE_URL = "https://api.mem0.ai/v1"


# ---------------------------------------------------------------------------
# Mem0 Cloud Memory
# ---------------------------------------------------------------------------
class Mem0CloudMemory:
    def __init__(self, api_key, user_id="hospital_user"):
        self.api_key = api_key
        self.user_id = user_id
        self.headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }

    def add(self, messages, user_id=None):
        uid = user_id or self.user_id
        try:
            resp = requests.post(
                f"{MEM0_BASE_URL}/memories/",
                headers=self.headers,
                json={"messages": messages, "user_id": uid},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f"  [mem0 add] {e}")
            return {}

    def search(self, query, user_id=None, limit=5):
        uid = user_id or self.user_id
        try:
            resp = requests.post(
                f"{MEM0_BASE_URL}/memories/search/",
                headers=self.headers,
                json={"query": query, "user_id": uid, "limit": limit},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f"  [mem0 search] {e}")
            return []


class LocalMemory:
    def __init__(self):
        self.history = []

    def add(self, messages, user_id=None):
        self.history.extend(messages)

    def search(self, query, user_id=None, limit=5):
        return self.history[-limit * 2:] if self.history else []


# ---------------------------------------------------------------------------
# Self-Learning Hospital Agent
# ---------------------------------------------------------------------------
class HospitalAgent:
    def __init__(self, user_id="hospital_user"):
        self.user_id = user_id
        self.model = GEMINI_MODEL
        self.last_question = ""
        self.last_answer = ""

        # Memory layer (Mem0)
        if MEM0_API_KEY:
            print("[memory]  Mem0 Cloud ✓")
            self.memory = Mem0CloudMemory(api_key=MEM0_API_KEY, user_id=user_id)
        else:
            print("[memory]  Local (in-process)")
            self.memory = LocalMemory()

        # Knowledge base (self-learning store)
        self.kb = KnowledgeBase(db_path="./knowledge_base.json")
        print(f"[knowledge] {self.kb.data['metadata']['total_interactions']} past interactions loaded")

        # Qdrant vector store (semantic search, falls back to JSON KB if unavailable)
        self.vector_store = None
        self.use_vectors = False
        if VectorStore is not None:
            try:
                self.vector_store = VectorStore()
                self.use_vectors = True
                print("[vectors] Qdrant vector store ✓")
            except Exception as e:
                print(f"[vectors] Qdrant unavailable ({e}), using JSON fallback")
        else:
            print("[vectors] Qdrant client not installed, using JSON fallback")

        # Learner (LLM-powered fact extraction)
        self.learner = Learner()
        print("[learner] Self-learning engine ✓")

    # ---- Main ask method --------------------------------------------------
    def ask(self, question):
        """Answer a question using memory + knowledge base + Gemini."""

        self.kb.record_interaction()

        # 1. Check FAQ cache first (instant response for known good answers)
        cached = self.kb.find_faq_answer(question)
        if cached:
            print("  [learning] Using cached high-quality answer")
            self.last_question = question
            self.last_answer = cached
            return cached

        # 2. Retrieve past corrections & learned facts (Qdrant or JSON fallback)
        if self.use_vectors:
            corrections = self.vector_store.search_corrections(question, limit=3)
            facts_results = self.vector_store.search_facts(question, limit=5)
            facts = [r["text"] for r in facts_results]
        else:
            corrections = self.kb.find_corrections(question)
            facts = self.kb.get_relevant_facts(question)

        # 4. Retrieve mem0 conversational context
        mem_context = self.memory.search(question, user_id=self.user_id, limit=5)
        memory_text = self._format_memory(mem_context)

        # 5. Retrieve user preferences
        user_prefs = self.kb.get_user_preferences(self.user_id)

        # 6. Build the enriched prompt
        messages = self._build_messages(
            question, corrections, facts, memory_text, user_prefs
        )

        # 7. Call Gemini
        answer = self._gemini_generate(messages)

        # 8. Store in mem0
        self.memory.add(
            messages=[
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
            user_id=self.user_id,
        )

        # 9. Background: extract and store new facts
        self._learn_from_conversation(question, answer)

        self.last_question = question
        self.last_answer = answer
        return answer

    # ---- Feedback handling ------------------------------------------------
    def handle_feedback(self, is_positive, correction_text=None):
        """Process user feedback on the last response."""
        if not self.last_question:
            return

        self.kb.record_feedback(is_positive)
        self.kb.update_faq(self.last_question, self.last_answer, is_positive)

        if not is_positive and correction_text:
            # Store the correction for future use
            self.kb.add_correction(
                question=self.last_question,
                wrong_answer=self.last_answer,
                correct_answer=correction_text,
            )
            if self.use_vectors:
                self.vector_store.add_correction(
                    question=self.last_question,
                    wrong_answer=self.last_answer,
                    correct_answer=correction_text,
                )
            print("  [learning] ✓ Correction stored – I won't repeat this mistake")

        elif is_positive:
            print("  [learning] ✓ Positive feedback recorded")

    def get_learning_stats(self):
        """Return learning statistics."""
        stats = self.kb.get_stats()
        stats["qdrant_enabled"] = self.use_vectors
        if self.use_vectors:
            try:
                stats["qdrant"] = self.vector_store.get_collection_info()
            except Exception:
                pass
        return stats

    # ---- Internal ---------------------------------------------------------
    def _build_messages(self, question, corrections, facts, memory_text, prefs):
        """Build the message list with all learning context injected."""
        system_parts = [SYSTEM_PROMPT]

        if corrections:
            correction_text = "\n".join(
                f"- When asked about '{c['question']}', the correct answer is: "
                f"{c['correct_answer']}"
                for c in corrections
            )
            system_parts.append(
                f"\n\nIMPORTANT CORRECTIONS FROM PAST INTERACTIONS:\n{correction_text}"
            )

        if facts:
            facts_text = "\n".join(f"- {f}" for f in facts)
            system_parts.append(
                f"\n\nLEARNED FACTS FROM PAST CONVERSATIONS:\n{facts_text}"
            )

        if prefs:
            prefs_text = ", ".join(f"{k}: {v}" for k, v in prefs.items())
            system_parts.append(f"\n\nUSER PREFERENCES: {prefs_text}")

        full_system = "".join(system_parts)

        # Build content parts
        user_parts = []
        if memory_text:
            user_parts.append(
                f"Context from previous conversations:\n{memory_text}\n\n"
            )
        user_parts.append(question)
        user_text = "".join(user_parts)

        return full_system, user_text

    def _gemini_generate(self, messages):
        """Call the Gemini generateContent API."""
        system_text, user_text = messages
        url = (
            f"{GEMINI_BASE_URL}/models/{self.model}:generateContent"
            f"?key={GEMINI_API_KEY}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip()
        return "[No response from Gemini]"

    def _learn_from_conversation(self, question, answer):
        """Extract facts from the conversation and store them."""
        try:
            conversation = f"User: {question}\nAssistant: {answer}"
            facts = self.learner.extract_facts(conversation)
            for fact in facts:
                self.kb.add_fact(fact, source="conversation")
                if self.use_vectors:
                    self.vector_store.add_fact(fact, source="conversation")
            if facts:
                print(f"  [learning] Extracted {len(facts)} new fact(s)")
        except Exception:
            pass  # Don't break the main flow

    @staticmethod
    def _format_memory(items):
        if not items:
            return ""
        lines = []
        for item in items:
            if isinstance(item, dict):
                mem = item.get("memory", item.get("content", str(item)))
                lines.append(f"- {mem}")
            else:
                lines.append(f"- {item}")
        return "\n".join(lines)
