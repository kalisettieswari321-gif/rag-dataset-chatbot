"""Central configuration for the RAG College FAQ Chatbot."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "college_faq.csv"
DOCUMENTS_PATH = DATA_DIR / "documents.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
EMBEDDING_METADATA_PATH = DATA_DIR / "embedding_metadata.json"

INDEX_DIR = PROJECT_ROOT / "faiss_index"
INDEX_PATH = INDEX_DIR / "faq.index"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3
SIMILARITY_THRESHOLD = 0.30

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

FALLBACK_MESSAGE = "I could not find this information in the provided dataset."


def configure_ssl() -> None:
    """Configure HTTPS libraries to use the local certificate bundle."""

    bundle = PROJECT_ROOT / "venv" / "windows-ca-bundle.pem"

    if bundle.exists():
        for name in (
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
        ):
            os.environ[name] = str(bundle)

        print(f"SSL certificate bundle configured: {bundle}")
    else:
        print(
            f"Warning: Certificate bundle not found at {bundle}. "
            "Using the default SSL configuration."
        )
