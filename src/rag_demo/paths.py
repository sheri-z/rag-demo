"""Data locations, in one module with no heavy imports.

Pipeline steps import paths from here instead of from each other. Importing
rag_demo.parse just for a path would load Docling and torch, and torch's OpenMP
runtime crashes FAISS searches in the same process on macOS.

The data directory defaults to data/erc2. Set the environment variable RAG_DATA_DIR to
use another one, for example data/erc2_full for the 100-report knowledge base, so
a big build never touches the one the API and the evaluation use. Relative paths are
resolved from the project root. (This is an environment variable, not a .env setting,
because this module must not import anything heavy.)
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_override = os.environ.get("RAG_DATA_DIR")
DATA_DIR = (
    (PROJECT_ROOT / _override).resolve() if _override else PROJECT_ROOT / "data" / "erc2"
)  # an absolute override wins: PROJECT_ROOT / "/abs/path" == "/abs/path"

PDF_DIR = DATA_DIR / "pdf_reports"  # download
PARSED_DIR = DATA_DIR / "parsed"  # parse: full Docling JSON
PAGES_DIR = DATA_DIR / "pages"  # parse: raw per-page Markdown
CLEAN_DIR = DATA_DIR / "pages_clean"  # clean
METADATA_PATH = DATA_DIR / "metadata.json"  # tag
INDEX_DIR = DATA_DIR / "indexes"  # ingest
RUNS_DIR = DATA_DIR / "runs"  # evaluate
