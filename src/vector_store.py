"""Build and search a FAISS index of normalized FAQ embeddings."""

from pathlib import Path

import faiss
import numpy as np

from src.config import DOCUMENTS_PATH, INDEX_PATH
from src.embeddings import embed_texts, load_embeddings
from src.preprocessing import load_documents


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build an inner-product index for normalized embedding rows.

    Inner product on normalized vectors is cosine similarity.

    Args:
        embeddings: Float matrix with one document vector per row.

    Returns:
        A FAISS index that contains every row.
    """
    matrix = np.ascontiguousarray(embeddings, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D matrix.")

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def save_index(index: faiss.Index, path: Path = INDEX_PATH) -> None:
    """Save a FAISS index to disk.

    Args:
        index: Index returned by build_index.
        path: Destination file. The parent folder is created when needed.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))


def load_index(path: Path = INDEX_PATH) -> faiss.Index:
    """Load a FAISS index saved by save_index.

    Args:
        path: Path to the index file.

    Returns:
        The loaded FAISS index.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"FAISS index file not found: {input_path}")
    return faiss.read_index(str(input_path))


def search_index(
    index: faiss.Index,
    query_vector: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Search one query vector and return scores and row ids.

    Args:
        index: FAISS index built from the document embeddings.
        query_vector: One normalized vector, shaped (1, dimension) or (dimension,).
        top_k: How many neighbours to request.

    Returns:
        Scores and matching row ids. Invalid ids of -1 are removed.
    """
    if top_k <= 0 or index.ntotal == 0:
        return (
            np.array([], dtype="float32"),
            np.array([], dtype="int64"),
        )

    query = np.ascontiguousarray(query_vector, dtype="float32")
    if query.ndim == 1:
        query = query.reshape(1, -1)
    if query.shape[0] != 1:
        raise ValueError("query_vector must contain exactly one query.")

    # Do not ask for more neighbours than the index holds.
    k = min(int(top_k), int(index.ntotal))
    scores, ids = index.search(query, k)
    scores = np.asarray(scores[0], dtype="float32")
    ids = np.asarray(ids[0], dtype="int64")
    keep = ids != -1
    return scores[keep], ids[keep]


def _print_result(name: str, passed: bool) -> None:
    """Print one PASS or FAIL line."""
    print(f"{name}: {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    documents = load_documents(DOCUMENTS_PATH)
    embeddings = load_embeddings()
    if len(documents) != embeddings.shape[0]:
        raise ValueError(
            "Document count "
            f"({len(documents)}) does not match embedding rows ({embeddings.shape[0]}). "
            "Rerun the embeddings module before building the index."
        )

    index = build_index(embeddings)
    save_index(index)
    loaded_index = load_index()

    _print_result("index.ntotal == 66", int(index.ntotal) == 66)
    _print_result("index.d == 384", int(index.d) == 384)

    sample_query = embeddings[0:1]
    original_scores, original_ids = search_index(index, sample_query, 3)
    loaded_scores, loaded_ids = search_index(loaded_index, sample_query, 3)
    same_search = np.allclose(original_scores, loaded_scores) and np.array_equal(
        original_ids, loaded_ids
    )
    _print_result("Save/load search results match", bool(same_search))

    # Ask the index for each document by embedding that document's own question.
    question_vectors = embed_texts([document["question"] for document in documents])
    hits = 0
    misses: list[str] = []
    for row_index, question_vector in enumerate(question_vectors):
        _, found_ids = search_index(index, question_vector, 1)
        if len(found_ids) == 1 and int(found_ids[0]) == row_index:
            hits += 1
            continue
        found = int(found_ids[0]) if len(found_ids) else None
        misses.append(
            f"row {row_index} doc_id={documents[row_index]['doc_id']} "
            f"top1={found}"
        )

    accuracy = hits / len(documents)
    print(f"Self-retrieval accuracy: {hits}/{len(documents)} ({accuracy:.1%})")
    if misses:
        print("Self-retrieval misses:")
        for miss in misses:
            print(f"  {miss}")
    else:
        print("Self-retrieval misses: none")
    _print_result("Self-retrieval top-1 is perfect", hits == len(documents))
