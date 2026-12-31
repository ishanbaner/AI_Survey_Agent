"""arXiv survey-paper agent: full-text RAG over SQLite, LLM calls through OpenRouter."""
from .config import Config
from .pipeline import run_survey

__all__ = ["Config", "run_survey"]
