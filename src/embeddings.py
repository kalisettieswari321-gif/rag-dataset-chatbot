"""Create and save normalized embeddings for the FAQ documents."""

import json
from pathlib import Path

import numpy as np

from src.config import (
    DOCUMENTS_PATH,
    EMBEDDING_METADATA_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    configure_ssl,
)

# The model download uses HTTPS, so the certificate bundle must be set first.
configure_ssl()

from sentence_transformers import SentenceTransformer

from src.preprocessing import load_documents

# The model is loaded once and reused by later calls.
_model: SentenceTransformer | None = None

EMBEDDING_DIMENSION = 384


def get_model() -> SentenceTransformer:
    """Load the configured embedding model, or return the cached copy.

    Returns:
        The sentence-transformer model named in the project config.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _require_texts(texts: list[str]) -> list[str]:
    """Check that every item is a usable piece of text."""
    if not isinstance(texts, list) or len(texts) == 0:
        raise ValueError("texts must be a non-empty list of strings.")

    cleaned: list[str] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str) or text.strip() == "":
            raise ValueError(f"Text at position {index} must be a non-empty string.")
        cleaned.append(text)
    return cleaned


def embed_texts(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Embed a list of texts with the cached model.

    Args:
        texts: Texts to embed, in the order they should appear in the matrix.
        show_progress: Show a progress bar while encoding.

    Returns:
        A float32 matrix of shape (number of texts, 384). Each row has length 1.
    """
    cleaned = _require_texts(texts)
    vectors = get_model().encode(
        cleaned,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix


def embed_query(query: str) -> np.ndarray:
    """Embed one user question.

    Args:
        query: The question typed by the user.

    Returns:
        A normalized float32 vector with shape (1, 384).
    """
    if not isinstance(query, str) or query.strip() == "":
        raise ValueError("query must be a non-empty string.")
    return embed_texts([query])


def _require_documents(documents: list[dict]) -> None:
    """Check that documents are a non-empty list with text in every row."""
    if not isinstance(documents, list) or len(documents) == 0:
        raise ValueError("documents must be a non-empty list.")

    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(f"Document {index} must be a dictionary.")
        text = document.get("text")
        if not isinstance(text, str) or text.strip() == "":
            raise ValueError(f"Document {index} must have a non-empty text field.")


def generate_embeddings(
    documents: list[dict],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Embed each document's text field, keeping the original order.

    Args:
        documents: FAQ documents loaded from documents.json.
        model_name: Must be the configured MiniLM model.

    Returns:
        A normalized float32 matrix with one row per document.
    """
    if model_name != EMBEDDING_MODEL_NAME:
        raise ValueError(
            f"model_name must be {EMBEDDING_MODEL_NAME}. Got {model_name}."
        )
    _require_documents(documents)
    texts = [document["text"] for document in documents]
    return embed_texts(texts)


def save_embeddings(embeddings: np.ndarray, path: Path = EMBEDDINGS_PATH) -> None:
    """Save the embedding matrix as a NumPy file.

    Args:
        embeddings: Matrix returned by generate_embeddings.
        path: Destination .npy path.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.ascontiguousarray(embeddings, dtype=np.float32))


def load_embeddings(path: Path = EMBEDDINGS_PATH) -> np.ndarray:
    """Load an embedding matrix saved by save_embeddings.

    Args:
        path: Path to the .npy file.

    Returns:
        The embedding matrix.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {input_path}")
    return np.load(input_path)


def save_metadata(documents: list[dict], path: Path = EMBEDDING_METADATA_PATH) -> None:
    """Save one metadata row for each embedding, in the same order.

    Args:
        documents: Documents that were embedded.
        path: Destination JSON path.
    """
    records = []
    for row_index, document in enumerate(documents):
        records.append(
            {
                "row_index": row_index,
                "doc_id": document["doc_id"],
                "source_id": document["source_id"],
                "category": document["category"],
                "question": document["question"],
            }
        )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(records, indent=2, ensure_ascii=False)
    output_path.write_text(json_text + "\n", encoding="utf-8")


def _print_result(name: str, passed: bool) -> None:
    """Print one PASS or FAIL line."""
    print(f"{name}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    documents = load_documents(DOCUMENTS_PATH)
    embeddings = generate_embeddings(documents)

    print(f"Model name: {EMBEDDING_MODEL_NAME}")
    print(f"Number of documents: {len(documents)}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"NumPy data type: {embeddings.dtype}")

    norms = np.linalg.norm(embeddings, axis=1)
    _print_result("Shape is (66, 384)", embeddings.shape == (66, EMBEDDING_DIMENSION))
    _print_result("dtype is float32", embeddings.dtype == np.float32)
    _print_result("All norms are about 1.0", bool(np.allclose(norms, 1.0, atol=1e-4)))

    save_embeddings(embeddings)
    save_metadata(documents)
    reloaded = load_embeddings()
    _print_result("Reloaded shape matches", reloaded.shape == embeddings.shape)
    _print_result("Reloaded values match", bool(np.allclose(reloaded, embeddings)))

    metadata = json.loads(EMBEDDING_METADATA_PATH.read_text(encoding="utf-8"))
    same_count = len(metadata) == len(documents)
    same_order = [item["doc_id"] for item in metadata] == [
        document["doc_id"] for document in documents
    ]
    _print_result("Metadata count matches document count", same_count)
    _print_result("Metadata doc_id order matches documents", same_order)

    dataset_question = "How long is a B.Tech at GIT?"
    related_question = "How long is an engineering degree?"
    unrelated_question = "What is the weather today?"
    dataset_vector = embed_query(dataset_question)[0]
    related_vector = embed_query(related_question)[0]
    unrelated_vector = embed_query(unrelated_question)[0]
    engineering_score = float(np.dot(dataset_vector, related_vector))
    weather_score = float(np.dot(dataset_vector, unrelated_vector))
    print(f"Engineering similarity: {engineering_score:.4f}")
    print(f"Weather similarity: {weather_score:.4f}")
    _print_result(
        "Engineering similarity is higher than weather similarity",
        engineering_score > weather_score,
    )
