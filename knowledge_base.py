"""
knowledge_base.py – Self-Learning Knowledge Base

Stores and retrieves learned facts, corrections, and FAQ entries.
Persists to a local JSON file so knowledge survives across restarts.
"""
import os
import json
import time
from datetime import datetime


class KnowledgeBase:
    """A growing, persistent knowledge store for the hospital agent."""

    def __init__(self, db_path="./knowledge_base.json"):
        self.db_path = db_path
        self.data = {
            "corrections": [],       # User corrections to wrong answers
            "learned_facts": [],     # Facts extracted from conversations
            "faq": {},               # question_hash -> {question, answer, score, count}
            "user_preferences": {},  # user_id -> preferences dict
            "metadata": {
                "total_interactions": 0,
                "total_corrections": 0,
                "total_positive_feedback": 0,
                "total_negative_feedback": 0,
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
            },
        }
        self._load()

    # ---- Persistence ------------------------------------------------------
    def _load(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r") as f:
                    self.data = json.load(f)
            except (json.JSONDecodeError, IOError):
                pass  # start fresh if corrupted

    def save(self):
        self.data["metadata"]["last_updated"] = datetime.now().isoformat()
        with open(self.db_path, "w") as f:
            json.dump(self.data, f, indent=2, default=str)

    # ---- Corrections (learn from mistakes) --------------------------------
    def add_correction(self, question, wrong_answer, correct_answer):
        """Store a user correction so the agent never repeats the mistake."""
        self.data["corrections"].append({
            "question": question,
            "wrong_answer": wrong_answer,
            "correct_answer": correct_answer,
            "timestamp": datetime.now().isoformat(),
        })
        self.data["metadata"]["total_corrections"] += 1
        self.save()

    def find_corrections(self, question, limit=3):
        """Search for past corrections relevant to a question."""
        results = []
        q_lower = question.lower()
        for c in self.data["corrections"]:
            # Simple keyword overlap scoring
            c_words = set(c["question"].lower().split())
            q_words = set(q_lower.split())
            overlap = len(c_words & q_words)
            if overlap >= 2:
                results.append((overlap, c))
        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in results[:limit]]

    # ---- Learned Facts (extracted from conversations) ---------------------
    def add_fact(self, fact, source="conversation"):
        """Store a newly learned fact."""
        # Avoid duplicates
        for existing in self.data["learned_facts"]:
            if existing["fact"].lower() == fact.lower():
                existing["reinforced"] = existing.get("reinforced", 0) + 1
                self.save()
                return
        self.data["learned_facts"].append({
            "fact": fact,
            "source": source,
            "reinforced": 1,
            "timestamp": datetime.now().isoformat(),
        })
        self.save()

    def get_relevant_facts(self, question, limit=5):
        """Find facts relevant to a question using keyword matching."""
        results = []
        q_words = set(question.lower().split())
        for f in self.data["learned_facts"]:
            f_words = set(f["fact"].lower().split())
            overlap = len(q_words & f_words)
            if overlap >= 2:
                score = overlap * f.get("reinforced", 1)
                results.append((score, f["fact"]))
        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] for r in results[:limit]]

    # ---- FAQ Cache (auto-build from repeated questions) -------------------
    def update_faq(self, question, answer, was_helpful):
        """Track questions and cache high-quality answers."""
        key = self._hash_question(question)
        if key in self.data["faq"]:
            entry = self.data["faq"][key]
            entry["count"] += 1
            if was_helpful:
                entry["score"] += 1
                entry["best_answer"] = answer  # update with latest good answer
            else:
                entry["score"] -= 1
        else:
            self.data["faq"][key] = {
                "question": question,
                "best_answer": answer if was_helpful else "",
                "score": 1 if was_helpful else -1,
                "count": 1,
            }
        self.save()

    def find_faq_answer(self, question):
        """Check if we have a cached high-quality answer."""
        key = self._hash_question(question)
        entry = self.data["faq"].get(key)
        if entry and entry["score"] >= 2 and entry["best_answer"]:
            return entry["best_answer"]
        return None

    # ---- User Preferences -------------------------------------------------
    def update_user_preferences(self, user_id, preferences):
        """Store/update learned user preferences."""
        if user_id not in self.data["user_preferences"]:
            self.data["user_preferences"][user_id] = {}
        self.data["user_preferences"][user_id].update(preferences)
        self.save()

    def get_user_preferences(self, user_id):
        return self.data["user_preferences"].get(user_id, {})

    # ---- Feedback Tracking ------------------------------------------------
    def record_feedback(self, positive):
        if positive:
            self.data["metadata"]["total_positive_feedback"] += 1
        else:
            self.data["metadata"]["total_negative_feedback"] += 1
        self.save()

    def record_interaction(self):
        self.data["metadata"]["total_interactions"] += 1
        self.save()

    # ---- Stats ------------------------------------------------------------
    def get_stats(self):
        m = self.data["metadata"]
        total_fb = m["total_positive_feedback"] + m["total_negative_feedback"]
        accuracy = (
            round(m["total_positive_feedback"] / total_fb * 100, 1)
            if total_fb > 0 else 0
        )
        return {
            "total_interactions": m["total_interactions"],
            "total_corrections": m["total_corrections"],
            "total_facts_learned": len(self.data["learned_facts"]),
            "faq_entries": len(self.data["faq"]),
            "accuracy_rate": f"{accuracy}%",
            "positive_feedback": m["total_positive_feedback"],
            "negative_feedback": m["total_negative_feedback"],
        }

    # ---- Helpers ----------------------------------------------------------
    @staticmethod
    def _hash_question(question):
        """Normalize question for FAQ matching."""
        words = sorted(question.lower().strip("? ").split())
        return " ".join(words)
