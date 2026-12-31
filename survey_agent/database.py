"""SQLite storage for papers and their embedded chunks."""
import json
import os
import sqlite3

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id            INTEGER PRIMARY KEY,   -- used as the [n] citation number
    arxiv_id      TEXT UNIQUE,
    title         TEXT,
    authors       TEXT,                  -- JSON list
    year          INTEGER,
    url           TEXT,
    citation      TEXT,
    abstract      TEXT,
    full_text     TEXT,
    has_full_text INTEGER,               -- 0 if only the abstract was available
    summary       TEXT                   -- LLM summary
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id  INTEGER REFERENCES papers(id),
    chunk_idx INTEGER,
    text      TEXT,
    embedding BLOB                       -- float32 vector
);
"""


class PaperDB:
    def __init__(self, path: str, reset: bool = False):
        if reset and os.path.exists(path):
            os.remove(path)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._matrix, self._meta = None, None  # cached embedding index

    def close(self):
        self.conn.close()

    def add_paper(self, paper: dict, chunks: list, embeddings: np.ndarray) -> int:
        """Insert a paper and its chunks in one transaction."""
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO papers (arxiv_id,title,authors,year,url,citation,"
                "abstract,full_text,has_full_text) VALUES (?,?,?,?,?,?,?,?,?)",
                (paper["arxiv_id"], paper["title"], json.dumps(paper["authors"]),
                 paper["year"], paper["url"], paper["citation"], paper["abstract"],
                 paper["full_text"], int(paper["has_full_text"])))
            paper_id = cursor.lastrowid
            self.conn.executemany(
                "INSERT INTO chunks (paper_id,chunk_idx,text,embedding) VALUES (?,?,?,?)",
                [(paper_id, i, chunk, embeddings[i].astype(np.float32).tobytes())
                 for i, chunk in enumerate(chunks)])
        self._matrix = None
        return paper_id

    def set_summary(self, paper_id: int, summary: str):
        with self.conn:
            self.conn.execute("UPDATE papers SET summary=? WHERE id=?",
                              (summary, paper_id))

    def papers(self) -> list:
        return [dict(r) for r in self.conn.execute("SELECT * FROM papers ORDER BY id")]

    def stats(self) -> dict:
        count = lambda table: self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return {"papers": count("papers"), "chunks": count("chunks")}

    def _load_index(self):
        rows = self.conn.execute(
            "SELECT c.paper_id, c.text, c.embedding, p.title, p.year "
            "FROM chunks c JOIN papers p ON p.id = c.paper_id").fetchall()
        if not rows:
            raise RuntimeError("The database has no chunks to search.")
        self._matrix = np.vstack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        self._meta = [{"paper_id": r["paper_id"], "text": r["text"],
                       "title": r["title"], "year": r["year"]} for r in rows]

    def retrieve(self, query_vector: np.ndarray, k: int, max_per_paper: int) -> list:
        """Cosine-similarity search, limiting how many chunks one paper can supply."""
        if self._matrix is None:
            self._load_index()
        scores = self._matrix @ query_vector
        results, per_paper = [], {}
        for i in np.argsort(-scores):
            meta = self._meta[i]
            used = per_paper.get(meta["paper_id"], 0)
            if used >= max_per_paper:
                continue
            per_paper[meta["paper_id"]] = used + 1
            results.append({**meta, "score": float(scores[i])})
            if len(results) >= k:
                break
        return results
