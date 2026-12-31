"""The five-step survey pipeline."""
from .config import Config
from .database import PaperDB
from .embeddings import Embedder
from .ingest import ingest_arxiv
from .llm import LLMClient
from .outline import design_outline
from .summarize import summarize_papers
from .writer import build_references, write_section


def run_survey(topic: str, config: Config = None, save_path: str = "survey.md",
               reuse_db: bool = False) -> str:
    """Generate a survey on `topic` and save it as Markdown.

    reuse_db=True keeps the papers and summaries already in the database,
    so `topic` should match the one the database was built for.
    """
    config = config or Config()
    llm = LLMClient(config)  # fail early if the API key is missing
    embedder = Embedder(config.embedding_model)
    db = PaperDB(config.db_path, reset=not reuse_db)
    try:
        if reuse_db and db.stats()["papers"]:
            print("[1/5] Reusing papers already in the database")
        else:
            print(f"[1/5] Searching arXiv for {topic!r} (max {config.max_papers})")
            ingest_arxiv(topic, db, embedder, config)
        stats = db.stats()
        if not stats["papers"]:
            raise RuntimeError("No papers found. Try a different query.")
        print(f"      {stats['papers']} papers / {stats['chunks']} chunks")

        print("[2/5] Summarizing papers")
        summarize_papers(db, llm)

        print("[3/5] Designing the outline")
        outline = design_outline(topic, db.papers(), llm)

        print("[4/5] Writing sections")
        sections = []
        for section in outline["sections"]:
            print(f"      - {section['heading']}")
            query = f"{topic} - {section['heading']}: {section['description']}"
            chunks = db.retrieve(embedder.encode([query])[0],
                                 config.chunks_per_section, config.max_chunks_per_paper)
            text = write_section(topic, section, chunks, llm)
            sections.append(f"## {section['heading']}\n\n{text}")
        body = "\n\n".join(sections)

        print("[5/5] Assembling references")
        survey = f"# {outline['title']}\n\n{body}\n\n{build_references(body, db.papers())}\n"
        with open(save_path, "w", encoding="utf-8") as handle:
            handle.write(survey)
        print(f"Done. Survey: {save_path} | Database: {config.db_path}")
        return survey
    finally:
        db.close()
