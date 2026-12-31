"""All tunable settings in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # LLM (any model id from https://openrouter.ai/models)
    model: str = "meta-llama/llama-3.3-70b-instruct"
    fallback_models: tuple = (
        "google/gemini-3.1-flash-lite",
        "deepseek/deepseek-chat",
        "mistralai/mistral-small-3.1-24b-instruct",
    )
    base_url: str = "https://openrouter.ai/api/v1"
    max_tokens: int = 1200          # per-request output cap for section writing
    max_continuations: int = 2      # retries to finish output cut off by the cap

    # Pipeline
    max_papers: int = 10
    db_path: str = "survey.db"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_words: int = 180
    chunk_overlap: int = 30
    chunks_per_section: int = 8
    max_chunks_per_paper: int = 2   # spreads retrieved evidence across papers
