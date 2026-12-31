"""Plan the survey structure from the paper summaries."""
import json
import re

from .llm import LLMClient

SYSTEM = ("You are an expert academic who plans survey papers. "
          "Reply with ONE valid JSON object and nothing else: no markdown, no commentary.")

PROMPT = """Topic: {topic}

Content-based summaries of the papers in our database:
{digest}

Design a preliminary structure for a survey paper, grouped by the themes, methods and findings these papers actually cover.
Rules:
- First section must be "Introduction", last section must be "Conclusion" (do NOT include References).
- Include 3-5 topic-specific sections in between.
- Use double quotes for all keys and strings.
- Return JSON in exactly this shape:
{{"title": "Survey title here", "sections": [{{"heading": "Introduction", "description": "one sentence on what this section covers"}}]}}"""

DEFAULT_SECTIONS = [
    ("Introduction", "Motivation, scope and contributions of this survey"),
    ("Background", "Core concepts and problem setting"),
    ("Methods and Approaches", "The main techniques proposed in the literature"),
    ("Applications and Findings", "Reported results and use cases"),
    ("Challenges and Open Problems", "Limitations and directions for future work"),
    ("Conclusion", "Summary of the survey"),
]


def extract_json(text: str) -> dict:
    """Pull a JSON object out of an LLM reply, repairing common formatting slips."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in reply")
    candidate = re.sub(r",\s*([}\]])", r"\1", text[start:end + 1])  # trailing commas
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = candidate.replace("\u201c", '"').replace("\u201d", '"')
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return json.loads(repaired.replace("{{", "{").replace("}}", "}"))


def is_valid_outline(outline) -> bool:
    return (isinstance(outline, dict)
            and isinstance(outline.get("title"), str)
            and isinstance(outline.get("sections"), list)
            and len(outline["sections"]) >= 3
            and all(isinstance(s, dict) and s.get("heading") and s.get("description")
                    for s in outline["sections"]))


def default_outline(topic: str) -> dict:
    return {"title": f"A Survey of {topic.title()}",
            "sections": [{"heading": h, "description": d} for h, d in DEFAULT_SECTIONS]}


def design_outline(topic: str, papers: list, llm: LLMClient) -> dict:
    digest = "\n\n".join(f"[{p['id']}] {p['title']} ({p['year']})\n{p['summary']}"
                         for p in papers)
    base_prompt = PROMPT.format(topic=topic, digest=digest)
    prompt = base_prompt
    for attempt in range(1, 4):
        raw = llm.complete(SYSTEM, prompt, 0.0 if attempt > 1 else 0.2, 800)
        try:
            outline = extract_json(raw)
            if not is_valid_outline(outline):
                raise ValueError("JSON parsed but has the wrong structure")
            return outline
        except ValueError as error:
            print(f"  ! outline attempt {attempt} failed ({error})")
            prompt = (base_prompt + "\n\nYour previous reply was not valid JSON in the "
                      "required shape. Return ONLY the JSON object.")
    print("  ! falling back to a default outline")
    return default_outline(topic)
