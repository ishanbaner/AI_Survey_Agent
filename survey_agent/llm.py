"""Model-agnostic LLM client with fallbacks and auto-continuation."""
import os

from openai import OpenAI

from .config import Config

CONTINUE_PROMPT = "Continue exactly where you stopped. Do not repeat anything."


class LLMClient:
    def __init__(self, config: Config, api_key: str = None):
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set the OPENROUTER_API_KEY environment variable.")
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=api_key)

    def _call(self, model, messages, temperature, max_tokens):
        response = self.client.chat.completions.create(
            model=model, messages=messages,
            temperature=temperature, max_tokens=max_tokens)
        choice = response.choices[0]
        return choice.message.content or "", choice.finish_reason

    def complete(self, system: str, user: str, temperature: float = 0.3,
                 max_tokens: int = None) -> str:
        """Try the primary model, then each fallback."""
        max_tokens = max_tokens or self.config.max_tokens
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_error = None
        for model in (self.config.model, *self.config.fallback_models):
            try:
                text, reason = self._call(model, messages, temperature, max_tokens)
                for _ in range(self.config.max_continuations):
                    if reason != "length":
                        break
                    follow_up = messages + [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": CONTINUE_PROMPT}]
                    more, reason = self._call(model, follow_up, temperature, max_tokens)
                    text += more
                if not text.strip():
                    raise ValueError("empty reply")
                return text.strip()
            except Exception as error:
                last_error = error
                print(f"  ! {model} failed ({type(error).__name__}: "
                      f"{str(error)[:120]}); trying next model")
        raise RuntimeError(f"All models failed. Last error: {last_error}")
