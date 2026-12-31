"""Summarise each stored paper."""
from .database import PaperDB
from .llm import LLMClient

SYSTEM = ("You summarize research papers accurately and concisely. "
          "Use only the text provided.")


def excerpt(text: str) -> str:
    """Keep the start (intro, method) and end (results, conclusion) of long papers."""
    return text if len(text) <= 9000 else text[:6000] + " [...] " + text[-3000:]


def summarize_papers(db: PaperDB, llm: LLMClient):
    for paper in db.papers():
        if paper["summary"]:
            continue
        user = (f"Title: {paper['title']}\n\n"
                f"Paper text (excerpts):\n{excerpt(paper['full_text'])}\n\n"
                "Write a ~120-word summary covering: the problem, the main "
                "approach/method, key findings, and limitations (if stated).")
        db.set_summary(paper["id"], llm.complete(SYSTEM, user, 0.2, 400))
        print(f"  summarized [{paper['id']}] {paper['title'][:70]}")
