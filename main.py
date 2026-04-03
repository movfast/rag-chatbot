"""RAG Chatbot — CLI interface."""
import sys
from src.ingest import ingest
from src.query import query

def main():
    if len(sys.argv) < 2:
        print("Usage:\n  python main.py ingest\n  python main.py query \"question\"")
        sys.exit(1)
    if sys.argv[1] == "ingest":
        ingest()
    elif sys.argv[1] == "query" and len(sys.argv) >= 3:
        print(f"\nAnswer:\n{query(' '.join(sys.argv[2:]))}")
    else:
        print(f"Unknown command: {sys.argv[1]}")

if __name__ == "__main__":
    main()
