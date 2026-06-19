from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_COLLECTION = "pdf_chunks"
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 50
DEFAULT_TOP_K = 5

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATE_MULTIPLIER = 4
ENABLE_RERANKER = True

PDF_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
