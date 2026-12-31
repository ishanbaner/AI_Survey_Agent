"""Search arXiv, download full text and store it."""
import io
import re
import time

import arxiv
import requests
from pypdf import PdfReader

from .config import Config
from .database import PaperDB
from .embeddings import Embedder, chunk_text


def format_citation(authors, year, title, arxiv_id, url) -> str:
    names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    return f"{names} ({year}). {title}. arXiv:{arxiv_id}. {url}"


def strip_references(text: str) -> str:
    """Drop the bibliography if a 'References' marker appears late in the paper."""
    index = text.lower().rfind(" references ")
    return text[:index] if index > 0.6 * len(text) else text


def fetch_full_text(pdf_url: str):
    """Return the PDF's text, or None if it cannot be read or is too short."""
    try:
        response = requests.get(pdf_url, timeout=60,
                                headers={"User-Agent": "survey-agent/1.0"})
        response.raise_for_status()
        reader = PdfReader(io.BytesIO(response.content))
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        text = strip_references(re.sub(r"\s+", " ", text).strip())
        return text if len(text.split()) > 300 else None
    except Exception as error:
        print(f"    could not read PDF ({type(error).__name__}); using the abstract")
        return None


def ingest_arxiv(query: str, db: PaperDB, embedder: Embedder, config: Config):
    search = arxiv.Search(query=query, max_results=config.max_papers,
                          sort_by=arxiv.SortCriterion.Relevance)
    for result in arxiv.Client().results(search):
        authors = [author.name for author in result.authors]
        title = " ".join(result.title.split())
        abstract = " ".join(result.summary.split())
        arxiv_id = result.get_short_id()
        year = result.published.year
        print(f"  - {title[:90]}")

        full_text = fetch_full_text(result.pdf_url)
        time.sleep(3)  # be polite to arXiv

        paper = {
            "arxiv_id": arxiv_id, "title": title, "authors": authors,
            "year": year, "url": result.entry_id, "abstract": abstract,
            "citation": format_citation(authors, year, title, arxiv_id, result.entry_id),
            "full_text": full_text or abstract, "has_full_text": bool(full_text),
        }
        chunks = chunk_text(f"{title}. {paper['full_text']}",
                            config.chunk_words, config.chunk_overlap)
        db.add_paper(paper, chunks, embedder.encode(chunks))
