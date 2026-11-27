# Hospital Management AI Agent – Self-Learning

A Python-based AI agent for hospital management that **learns and improves from every interaction**. Powered by Google Gemini API and Mem0 memory, with a local knowledge base that grows smarter over time.

## 🧠 Self-Learning Features

| Feature | How It Works |
|---------|-------------|
| **Feedback Learning** | Users rate responses. High-rated answers are cached for instant reuse. |
| **Correction Memory** | When corrected, the agent stores the mistake and never repeats it. |
| **Fact Extraction** | The LLM automatically extracts facts from conversations and stores them. |
| **FAQ Caching** | Frequently asked questions with positive feedback get cached for instant answers. |
| **User Preferences** | Learns individual user communication preferences over time. |

## Project Structure

```
hospital_agent/
├── agent.py             # Core self-learning agent
├── knowledge_base.py    # Persistent knowledge store (JSON-based)
├── learner.py           # LLM-powered fact extraction engine
├── memory.py            # Mem0 wrapper (optional)
├── cli.py               # Interactive CLI with feedback loop
├── requirements.txt     # Dependencies
├── .env                 # API keys (not committed)
└── knowledge_base.json  # Auto-generated learned knowledge (not committed)
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file with your API keys:
   ```dotenv
   GEMINI_API_KEY=your-gemini-api-key
   MEM0_API_KEY=your-mem0-api-key
   GEMINI_MODEL=gemini-3-flash-preview
   ```

3. Run the agent:
   ```bash
   python3 cli.py
   ```

## Usage

```
You: What is the typical stay for knee replacement?
Assistant: A typical hospital stay for knee replacement is 1-3 days...

Rate this response (y=helpful / n=not / c=correct me / Enter=skip): c
What is the correct answer? → In our hospital, the typical stay is 2-4 days.
  [learning] Correction stored – I won't repeat this mistake
```

### CLI Commands

| Command | Description |
|---------|-------------|
| `/stats` | View learning statistics (interactions, accuracy, facts learned) |
| `/facts` | View all extracted facts |
| `/help`  | Show available commands |
| `quit`   | Exit the program |

## How Self-Learning Works

```
User Question
      │
      ▼
┌─────────────┐    ┌──────────────┐
│ Check FAQ   │───▶│ Cached       │──▶ Instant Response
│ Cache       │ hit│ Answer       │
└─────┬───────┘    └──────────────┘
      │ miss
      ▼
┌─────────────┐
│ Retrieve    │ ← Corrections, Facts, Mem0 Context
│ Knowledge   │
└─────┬───────┘
      ▼
┌─────────────┐
│ Call Gemini │ ← Enriched prompt with learned knowledge
│ LLM        │
└─────┬───────┘
      ▼
┌─────────────┐
│ Response    │──▶ User sees answer
└─────┬───────┘
      ▼
┌─────────────┐    ┌──────────────┐
│ Collect     │───▶│ Store        │──▶ Knowledge grows
│ Feedback    │    │ Learnings    │
└─────────────┘    └──────────────┘
```

## License

MIT
