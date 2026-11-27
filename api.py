"""api.py – REST API for the Hospital Management AI Agent"""
from flask import Flask, request, jsonify, render_template
from agent import HospitalAgent

app = Flask(__name__)
agent = HospitalAgent()


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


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


@app.route("/qdrant", methods=["GET"])
def qdrant_points():
    if not agent.use_vectors or agent.vector_store is None:
        return jsonify({"qdrant_enabled": False, "points": []})
    return jsonify({
        "qdrant_enabled": True,
        "info": agent.vector_store.get_collection_info(),
        "points": agent.vector_store.list_points(limit=50),
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "qdrant_enabled": agent.use_vectors,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
