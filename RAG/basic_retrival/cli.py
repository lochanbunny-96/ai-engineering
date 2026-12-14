from retrieve import retrieve
from llm import stream_answer

MIN_SCORE = 0.25   # tune this using your Checkpoint 3 observation

def main():
    print("Ask about your docs (Ctrl+C to quit)")
    while True:
        q = input("\nYou: ")
        chunks = retrieve(q)

        if not chunks or chunks[0]["score"] < MIN_SCORE:
            print("Bot: I couldn't find that in the documents.")
            continue

        print("Bot: ", end="", flush=True)
        for token in stream_answer(q, chunks):
            print(token, end="", flush=True)

        print("\n\nSources:")
        for i, c in enumerate(chunks, 1):
            print(f"  [{i}] {c['source']} p.{c['page']} (score {c['score']})")

if __name__ == "__main__":
    main()