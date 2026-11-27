"""
learner.py – Fact Extraction & Self-Learning Engine

Uses the Gemini LLM itself to extract facts, detect corrections,
and identify learning opportunities from conversations.
"""
import os
import json
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class Learner:
    """Uses the LLM to extract learnings from conversations."""

    def __init__(self):
        self.api_key = GEMINI_API_KEY
        self.model = GEMINI_MODEL

    def extract_facts(self, conversation_text):
        """
        Ask the LLM to extract key hospital-related facts from a conversation.
        Returns a list of fact strings.
        """
        prompt = (
            "You are a knowledge extraction engine. From the following "
            "hospital-related conversation, extract any concrete facts, "
            "medical information, hospital policies, or procedures mentioned. "
            "Return ONLY a JSON array of short fact strings. If no facts are "
            "found, return an empty array [].\n\n"
            f"Conversation:\n{conversation_text}\n\n"
            "Extracted facts (JSON array):"
        )
        response = self._call_gemini(prompt)
        return self._parse_json_array(response)

    def detect_correction(self, user_message, previous_answer):
        """
        Detect if the user is correcting the agent's previous answer.
        Returns: {"is_correction": bool, "correct_info": str} or None
        """
        prompt = (
            "Analyze if the user is correcting or disagreeing with the AI's "
            "previous answer. Return a JSON object with:\n"
            '- "is_correction": true/false\n'
            '- "correct_info": the correct information if it is a correction, '
            'else empty string\n\n'
            f"AI's previous answer: {previous_answer}\n"
            f"User's reply: {user_message}\n\n"
            "Response (JSON only):"
        )
        response = self._call_gemini(prompt)
        return self._parse_json_object(response)

    def extract_user_preferences(self, conversation_text):
        """
        Extract user preferences from a conversation.
        Returns: dict of preferences or empty dict
        """
        prompt = (
            "From this conversation, extract any user preferences about "
            "communication style, formatting, detail level, or specific "
            "hospital departments/topics of interest. "
            "Return ONLY a JSON object with preference keys and values. "
            "If none found, return {}.\n\n"
            f"Conversation:\n{conversation_text}\n\n"
            "Preferences (JSON object):"
        )
        response = self._call_gemini(prompt)
        return self._parse_json_object(response) or {}

    def generate_improved_answer(self, question, original_answer, corrections, facts):
        """
        Generate an improved answer using learned corrections and facts.
        """
        context_parts = []
        if corrections:
            context_parts.append(
                "IMPORTANT - Past corrections to remember:\n"
                + "\n".join(
                    f"- Q: {c['question']} → Correct: {c['correct_answer']}"
                    for c in corrections
                )
            )
        if facts:
            context_parts.append(
                "Learned facts to consider:\n"
                + "\n".join(f"- {f}" for f in facts)
            )

        context = "\n\n".join(context_parts)
        prompt = (
            "You are improving a hospital AI assistant's answer using "
            "learned corrections and facts. Provide an accurate, improved "
            "response.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            f"Original answer: {original_answer}\n\n"
            "Improved answer:"
        )
        return self._call_gemini(prompt)

    # ---- Internal ---------------------------------------------------------
    def _call_gemini(self, prompt):
        """Call Gemini API with a simple prompt."""
        url = (
            f"{GEMINI_BASE_URL}/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
        }
        try:
            resp = requests.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts).strip()
        except Exception as e:
            print(f"  [learner warning] {e}")
        return ""

    @staticmethod
    def _parse_json_array(text):
        """Safely parse a JSON array from LLM output."""
        try:
            # Find the array in the text
            start = text.find("[")
            end = text.rfind("]") + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
        except (json.JSONDecodeError, ValueError):
            pass
        return []

    @staticmethod
    def _parse_json_object(text):
        """Safely parse a JSON object from LLM output."""
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
        except (json.JSONDecodeError, ValueError):
            pass
        return {}
