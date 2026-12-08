"""Interactive command-line chat. Commands: /reset (clear history), /quit."""

from rag.assistant import Assistant, Response

SUPPORT_MARK = {"full": "●", "partial": "◐", "none": "○"}


def print_response(r: Response) -> None:
    print(f"\n(search query: {r.search_query})\n")
    print(r.answer.answer)
    if not r.answer.sufficient_context:
        print("\n⚠ The knowledge base does not contain enough information to fully answer this.")
    print("\nRetrieved sources (● fully / ◐ partially / ○ does not support the answer):")
    urls = {h.chunk.doc_id: h.chunk.url for h in r.hits}
    for s in r.answer.sources:
        print(f"  {SUPPORT_MARK[s.support]} {s.doc_id}  {urls.get(s.doc_id, '')}")
    print()


def main() -> None:
    print("Loading index...")
    assistant = Assistant()
    print("Ask a LangChain question. Commands: /reset, /quit\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in {"/quit", "/exit"}:
            break
        if question == "/reset":
            assistant.reset()
            print("History cleared.\n")
            continue
        try:
            print_response(assistant.ask(question))
        except Exception as e:  # keep the session alive on API errors
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
