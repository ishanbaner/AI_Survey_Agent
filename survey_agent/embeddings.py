"""Local sentence embeddings."""
import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        # Imported here so that commands which never embed start quickly.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list) -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per text."""
        return np.asarray(self.model.encode(texts, normalize_embeddings=True),
                          dtype=np.float32)


def chunk_text(text: str, size: int, overlap: int) -> list:
    """Split text into overlapping word windows."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]
