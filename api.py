"""api.py – REST API for the Hospital Management AI Agent"""
from flask import Flask, request, jsonify
from agent import HospitalAgent

app = Flask(__name__)
agent = HospitalAgent()


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Missing 'question' field"}), 400
    answer = agent.ask(question)
    return jsonify({"question": question, "answer": answer})


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True) or {}
    agent.handle_feedback(
        is_positive=bool(data.get("positive", True)),
        correction_text=data.get("correction"),
    )
    return jsonify({"status": "ok"})


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify(agent.get_learning_stats())


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "qdrant_enabled": agent.use_vectors,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
