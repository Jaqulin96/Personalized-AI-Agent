"""Interactive command-line chat interface for the Personalized Resume AI Agent."""
import sys

from agent import PersonalizedResumeAgent


def main():
    agent = PersonalizedResumeAgent()
    st = agent.public_status()
    print("=" * 62)
    print("Personalized Resume AI Agent (CLI) — M Jaqulin Simran")
    print("DB Backend : %s (%d chunks)" % (st["database"]["backend_name"], st["database"]["chunk_count"]))
    print("LLM Engine : %s" % st["llm_provider"])
    print("Calendar   : %s" % st["calendar_label"])
    print("Type 'exit' or 'quit' to close.")
    print("=" * 62)

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        res = agent.ask(query)
        print("\nQ:", query)
        print("\nA:\n" + res["answer"])
        if res["citations"]:
            print("\nSources:")
            for c in res["citations"][:4]:
                print("  - [%.3f] %s · %s" % (c["score"], c["pages"], c["section"]))
        return

    while True:
        try:
            query = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        res = agent.ask(query)
        print("\nAgent (%s | %d ms) >\n%s" % (res["model"], res["latency_ms"], res["answer"]))
        if res["citations"]:
            print("\n  Retrieved context:")
            for c in res["citations"][:3]:
                print("    • [%.3f] %s · %s" % (c["score"], c["pages"], c["section"]))


if __name__ == "__main__":
    main()
