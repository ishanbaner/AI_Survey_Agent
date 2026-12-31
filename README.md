# arXiv Survey-Paper Agent

An agent that drafts a survey paper from real arXiv papers, using full-text retrieval-augmented generation (RAG), SQLite and any LLM available through [OpenRouter](https://openrouter.ai).

## How it works

1. **Search** arXiv for a topic (up to 10 papers) and extract the full text of each PDF.
2. **Store** metadata, text, chunks and embeddings in SQLite.
3. **Summarize** each paper with the LLM.
4. **Outline** the survey from those summaries.
5. **Write** each section from the most relevant chunks, with `[n]` citations and a reference list.

```mermaid
flowchart LR
    A[Topic] --> B[arXiv search + PDF text]
    B --> C[(SQLite: papers and chunks)]
    C --> D[Paper summaries]
    D --> E[Outline]
    E --> F[Section writing]
    C -->|retrieval| F
    F --> G[survey.md]
```

## Quick start

You need Python 3.10 or newer and an [OpenRouter API key](https://openrouter.ai/keys).

```bash
git clone https://github.com/<your-username>/arxiv-survey-agent.git
cd arxiv-survey-agent

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export OPENROUTER_API_KEY="your-key"   # PowerShell: $env:OPENROUTER_API_KEY="your-key"

python main.py "retrieval-augmented generation for large language models"
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`), which then runs locally.

## Usage

| Option | Default | Description |
|---|---|---|
| `-o`, `--output` | `survey.md` | Output file |
| `--db` | `survey.db` | SQLite database path |
| `--model` | `meta-llama/llama-3.3-70b-instruct` | Primary OpenRouter model |
| `--max-papers` | `10` | Number of papers (1 to 10) |
| `--reuse-db` | off | Skip downloading and reuse stored papers and summaries |

> **Note:** without `--reuse-db`, the database at `--db` is deleted and rebuilt. With it, use the same topic the database was built for.

Inspect the database:

```bash
python inspect_db.py --query "limitations and open challenges"
```

Use it from Python:

```python
from survey_agent import Config, run_survey

survey = run_survey("graph neural networks", Config(max_papers=5))
```

## Project structure

```
├── main.py              # Command-line entry point
├── inspect_db.py        # Browse and search the database
├── requirements.txt
└── survey_agent/
    ├── config.py        # Settings
    ├── llm.py           # OpenRouter client, fallbacks, continuation
    ├── embeddings.py    # Chunking and local embeddings
    ├── database.py      # SQLite storage and vector search
    ├── ingest.py        # arXiv search and PDF extraction
    ├── summarize.py     # Per-paper summaries
    ├── outline.py       # Survey structure
    ├── writer.py        # Section writing and references
    └── pipeline.py      # Ties the steps together
```

## Configuration

Model fallbacks, chunk size, retrieval limits and token caps are in `survey_agent/config.py`. Model availability on OpenRouter changes over time, so update the ids if one is retired.

## Limitations

- The output is a **preliminary draft**. LLMs can misstate findings or cite the wrong source, so check every claim against the papers.
- A paper whose PDF can't be read (including scanned PDFs) falls back to its abstract.
- Coverage is limited to at most 10 arXiv results ranked by relevance.
- LLM calls may incur OpenRouter charges.
