# Hospital Management AI Agent – Self-Learning

A Python-based AI agent for hospital management that **learns and improves from every interaction**. Powered by Google Gemini API, Mem0 cloud memory, and Qdrant vector search, containerized with Docker.

## Self-Learning Features

| Feature | How It Works |
|---------|-------------|
| **Feedback Learning** | Users rate responses (`y`/`n`). High-rated answers are cached for instant reuse. |
| **Correction Memory** | When corrected, the agent stores the mistake and avoids repeating it. |
| **Fact Extraction** | The LLM automatically extracts facts from conversations and stores them. |
| **Semantic Vector Search** | Qdrant + `all-MiniLM-L6-v2` embeddings retrieve relevant facts and corrections by meaning. |
| **FAQ Caching** | Frequently asked questions with positive feedback get cached for instant answers. |

## Project Structure

```
hospital_agent/
├── Dockerfile           # Container definition for the agent API
├── docker-compose.yml   # Orchestrates Qdrant + Hospital Agent
├── api.py               # Flask REST API (/ask, /feedback, /stats, /health)
├── agent.py             # Core self-learning agent (Qdrant + JSON fallback)
├── vector_store.py      # Qdrant vector store with sentence-transformers
├── knowledge_base.py    # Persistent JSON knowledge store (fallback)
├── learner.py           # LLM-powered fact extraction engine
├── memory.py            # Mem0 wrapper (optional)
├── cli.py               # Interactive CLI with feedback loop
├── requirements.txt     # Dependencies
├── .env                 # API keys & config (not committed)
└── .gitignore
```

## Quick Start (Docker + Qdrant)

1. Create a `.env` file with your API keys:
   ```dotenv
   GEMINI_API_KEY=your-gemini-api-key
   MEM0_API_KEY=your-mem0-api-key
   GEMINI_MODEL=gemini-3-flash-preview
   QDRANT_HOST=localhost
   QDRANT_PORT=6333
   ```

2. Start Qdrant and the Agent API:
   ```bash
   docker compose up -d --build
   ```

3. Verify services:
   ```bash
   curl http://localhost:6333/healthz
   curl http://localhost:8000/health
   ```

4. Test the API:
   ```bash
   curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is a typical hospital stay for knee replacement?"}'
   ```

5. Or run the interactive CLI inside Docker:
   ```bash
   docker compose run --rm agent python3 cli.py
   ```

## Local Setup (Without Docker)

```bash
pip install -r requirements.txt
python3 cli.py
```

### CLI Commands

| Command | Description |
|---------|-------------|
| `/stats` | View learning statistics (interactions, accuracy, facts learned, Qdrant points) |
| `/facts` | View all extracted facts |
| `/help` | Show available commands |
| `quit` | Exit the program |

## API Endpoints (`api.py`)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | `GET` | Health check and Qdrant status |
| `/ask` | `POST` | Ask a question (`{"question": "..."}`) |
| `/feedback` | `POST` | Submit feedback (`{"positive": true/false, "correction": "..."}`) |
| `/stats` | `GET` | View learning statistics |

## License

MIT
