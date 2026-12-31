"""List stored papers and optionally run a semantic search over them."""
import argparse
import os

from survey_agent.config import Config
from survey_agent.database import PaperDB
from survey_agent.embeddings import Embedder


def main():
    config = Config()
    parser = argparse.ArgumentParser(description="Inspect the paper database.")
    parser.add_argument("--db", default=config.db_path)
    parser.add_argument("--query", help="free-form semantic search")
    parser.add_argument("-k", type=int, default=3, help="number of search results")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        parser.error(f"database not found: {args.db}")
    db = PaperDB(args.db)
    print(db.stats())
    for p in db.papers():
        print(f"[{p['id']}] {p['title'][:70]} | full text: {bool(p['has_full_text'])} "
              f"| {len(p['full_text'].split())} words")

    if args.query:
        vector = Embedder(config.embedding_model).encode([args.query])[0]
        for c in db.retrieve(vector, args.k, config.max_chunks_per_paper):
            print(f"\n[{c['paper_id']}] score={c['score']:.2f}  {c['text'][:200]}...")
    db.close()


if __name__ == "__main__":
    main()
