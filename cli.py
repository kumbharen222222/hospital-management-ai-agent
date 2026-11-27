"""
cli.py – Interactive REPL for the Self-Learning Hospital AI Agent

Features:
  - Ask hospital management questions
  - Rate responses (👍/👎) to help the agent learn
  - Provide corrections when the agent is wrong
  - View learning stats with /stats
  - View learned facts with /facts
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from agent import HospitalAgent

HELP_TEXT = """
Commands:
  /stats    – View learning statistics
  /facts    – View all learned facts
  /qdrant   – View Qdrant vector store info & stored points
  /help     – Show this help message
  quit      – Exit the program

After each response, you can:
  y         – Mark response as helpful (agent learns from positive feedback)
  n         – Mark response as unhelpful
  c         – Provide a correction (agent will remember and not repeat the mistake)
  [Enter]   – Skip feedback
"""


def print_banner():
    print()
    print("=" * 62)
    print("  🏥 Hospital Management AI Assistant")
    print("  Self-Learning Agent (Gemini + Mem0 + Knowledge Base)")
    print("=" * 62)
    print("  Type /help for commands. Type 'quit' to exit.")
    print()


def print_stats(agent):
    stats = agent.get_learning_stats()
    print("\n📊 Learning Statistics:")
    print(f"  Total interactions:    {stats['total_interactions']}")
    print(f"  Facts learned:         {stats['total_facts_learned']}")
    print(f"  Corrections stored:    {stats['total_corrections']}")
    print(f"  FAQ entries cached:    {stats['faq_entries']}")
    print(f"  Positive feedback:     {stats['positive_feedback']}")
    print(f"  Negative feedback:     {stats['negative_feedback']}")
    print(f"  Accuracy rate:         {stats['accuracy_rate']}")
    print()


def print_facts(agent):
    facts = agent.kb.data.get("learned_facts", [])
    if not facts:
        print("\n📚 No facts learned yet. Keep asking questions!\n")
        return
    print(f"\n📚 Learned Facts ({len(facts)} total):")
    for i, f in enumerate(facts, 1):
        reinforced = f.get("reinforced", 1)
        badge = " ⭐" if reinforced >= 3 else ""
        print(f"  {i}. {f['fact']}{badge}")
    print()


def main():
    print_banner()
    agent = HospitalAgent()
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye! 👋")
            break
        elif user_input.lower() == "/stats":
            print_stats(agent)
            continue
        elif user_input.lower() == "/facts":
            print_facts(agent)
            continue
        elif user_input.lower() == "/qdrant":
            if not agent.use_vectors or agent.vector_store is None:
                print("\n[qdrant] Not enabled (using JSON fallback).\n")
            else:
                info = agent.vector_store.get_collection_info()
                points = agent.vector_store.list_points(limit=20)
                print(f"\n🧠 Qdrant ({info['mode']}) — Collection: {info['collection']} ({info['total_points']} points)")
                for i, p in enumerate(points, 1):
                    print(f"  {i}. [{p['payload'].get('category', 'general')}] {p['payload'].get('text', '')}")
                print()
            continue
        elif user_input.lower() == "/help":
            print(HELP_TEXT)
            continue

        # Ask the agent
        try:
            answer = agent.ask(user_input)
            print(f"\nAssistant: {answer}\n")
        except Exception as e:
            print(f"\n[Error] {e}\n")
            continue

        # Collect feedback
        try:
            feedback = input("Rate this response (y=helpful / n=not / c=correct me / Enter=skip): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if feedback == "y":
            agent.handle_feedback(is_positive=True)
        elif feedback == "n":
            agent.handle_feedback(is_positive=False)
        elif feedback == "c":
            try:
                correction = input("What is the correct answer? → ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye! 👋")
                break
            if correction:
                agent.handle_feedback(is_positive=False, correction_text=correction)
        print()


if __name__ == "__main__":
    main()
