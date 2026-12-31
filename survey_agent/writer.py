"""Write sections from retrieved chunks and assemble the reference list."""
import re

from .llm import LLMClient

SYSTEM = ("You write sections of an academic survey paper. Use ONLY the provided excerpts "
          "as evidence. Cite sources inline as [n] using the given numbers. Never invent "
          "papers, results or numbers. If the excerpts don't support a claim, leave it out. "
          "Write in a formal, coherent academic style.")


def format_context(chunks: list) -> str:
    return "\n\n".join(f"[{c['paper_id']}] {c['title']} ({c['year']})\nExcerpt: {c['text']}"
                       for c in chunks)


def write_section(topic: str, section: dict, chunks: list, llm: LLMClient) -> str:
    user = (f"Survey topic: {topic}\n"
            f"Section to write: {section['heading']}\n"
            f"Section goal: {section['description']}\n\n"
            f"Excerpts retrieved from the paper database:\n{format_context(chunks)}\n\n"
            "Write this section in 2-4 paragraphs of prose (no heading, no bullet lists). "
            "Cite with [n].")
    return llm.complete(SYSTEM, user, 0.4)


def cited_ids(text: str) -> set:
    """Find citation numbers in both [1] and [1, 3] styles."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    return {int(n) for group in groups for n in group.split(",")}


def build_references(body: str, papers: list) -> str:
    cited = cited_ids(body)
    used = [p for p in papers if p["id"] in cited] or papers
    return "## References\n\n" + "\n\n".join(f"[{p['id']}] {p['citation']}" for p in used)
