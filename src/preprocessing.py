"""Prepare FAQ records as text documents and split only very long text."""

import json
import re
from pathlib import Path

import pandas as pd

# A document must carry these fields from the cleaned FAQ table.
REQUIRED_COLUMNS = ["id", "category", "question", "answer"]

# Sentence ends are periods, question marks, or exclamation marks.
# The next sentence should start with a capital letter, which avoids cuts
# such as "Rs. 95".
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z]|\s*$)")


def _check_chunk_settings(max_chars: int, overlap: int) -> None:
    """Reject chunk settings that cannot produce forward progress."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a whole number that is zero or greater.")
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars.")


def format_document_text(category: str, question: str, answer: str) -> str:
    """Build the exact text block stored in a document."""
    return f"Category: {category}\nQuestion: {question}\nAnswer: {answer}"


def _prefix_and_answer(text: str) -> tuple[str, str]:
    """Separate the Category and Question lines from the answer body.

    The returned prefix already includes "Answer: " so each chunk can keep
    the same opening lines.
    """
    marker = "\nAnswer:"
    marker_at = text.find(marker)
    if marker_at == -1 or not text.startswith("Category:"):
        raise ValueError(
            "Text must start with Category and Question lines, followed by an Answer line."
        )

    rest = text[marker_at + len(marker) :]
    if rest.startswith(" "):
        prefix = text[: marker_at + len(marker) + 1]
        answer = rest[1:]
    else:
        prefix = text[: marker_at + len(marker)]
        answer = rest
    return prefix, answer


def _last_sentence_boundary(window: str) -> int | None:
    """Return the cut position after the last full sentence in window."""
    matches = list(_SENTENCE_END.finditer(window))
    if not matches:
        return None
    boundary = matches[-1].end()
    if boundary <= 0:
        return None
    return boundary


def _split_answer_body(answer: str, budget: int, overlap: int) -> list[str]:
    """Split an answer into pieces that fit inside budget characters."""
    if answer.strip() == "":
        return []
    if len(answer) <= budget:
        return [answer]

    pieces: list[str] = []
    start = 0
    length = len(answer)

    while start < length:
        hard_end = min(start + budget, length)
        end = hard_end

        # Prefer to end on a sentence when that still leaves room to move forward.
        if hard_end < length:
            boundary = _last_sentence_boundary(answer[start:hard_end])
            if boundary is not None and boundary > overlap:
                end = start + boundary

        piece = answer[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= length:
            break

        # Step back by the overlap, but always move at least one character.
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return pieces


def split_long_text(text: str, max_chars: int = 1000, overlap: int = 100) -> list[str]:
    """Split long document text into chunks.

    Short text is returned unchanged. Long text is cut on sentence boundaries
    when possible. Every chunk keeps the Category and Question lines.

    Args:
        text: Full document text, including category, question, and answer.
        max_chars: Maximum characters allowed in one chunk.
        overlap: Characters repeated at the start of the next answer chunk.

    Returns:
        One or more text chunks. Empty input returns an empty list.

    Raises:
        ValueError: If max_chars or overlap is not usable, or if the header
            does not fit inside max_chars.
    """
    _check_chunk_settings(max_chars, overlap)
    if not isinstance(text, str):
        raise ValueError("text must be a string.")
    if text.strip() == "":
        return []
    if len(text) <= max_chars:
        return [text]

    prefix, answer = _prefix_and_answer(text)
    budget = max_chars - len(prefix)
    if budget <= overlap:
        raise ValueError(
            "max_chars is too small to keep the category and question lines "
            "and still leave room for answer text and overlap."
        )

    pieces = _split_answer_body(answer, budget, overlap)
    return [prefix + piece for piece in pieces if piece.strip()]


def build_documents(
    df: pd.DataFrame,
    max_chars: int = 1000,
    overlap: int = 100,
) -> list[dict]:
    """Turn each cleaned FAQ row into one or more documents.

    A short row stays as one document with chunk_index 0. A row is split only
    when its full text is longer than max_chars. Split chunks keep the original
    id, category, question, and answer.

    Args:
        df: Cleaned FAQ table with id, category, question, and answer.
        max_chars: Maximum characters allowed in one document text.
        overlap: Characters repeated between consecutive answer chunks.

    Returns:
        Documents in the same order as the table.

    Raises:
        ValueError: If a required column is missing or chunk settings are invalid.
    """
    _check_chunk_settings(max_chars, overlap)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        raise ValueError(
            "Cannot build documents because these columns are missing: "
            f"{missing_list}."
        )

    documents: list[dict] = []
    for _, row in df.iterrows():
        source_id = int(row["id"])
        category = "" if pd.isna(row["category"]) else str(row["category"])
        question = "" if pd.isna(row["question"]) else str(row["question"])
        answer = "" if pd.isna(row["answer"]) else str(row["answer"])
        full_text = format_document_text(category, question, answer)
        chunks = split_long_text(full_text, max_chars=max_chars, overlap=overlap)
        was_split = len(chunks) > 1

        for chunk_index, chunk_text in enumerate(chunks):
            if was_split:
                doc_id = f"doc_{source_id}_chunk_{chunk_index + 1}"
            else:
                doc_id = f"doc_{source_id}"
            documents.append(
                {
                    "doc_id": doc_id,
                    "source_id": source_id,
                    "category": category,
                    "question": question,
                    "answer": answer,
                    "text": chunk_text,
                    "chunk_index": chunk_index,
                }
            )

    return documents


def save_documents(documents: list[dict], output_path: str | Path) -> None:
    """Save documents as a readable UTF-8 JSON file.

    Args:
        documents: Document dictionaries to store.
        output_path: Destination JSON path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(documents, indent=2, ensure_ascii=False)
    path.write_text(json_text + "\n", encoding="utf-8")


def load_documents(input_path: str | Path) -> list[dict]:
    """Load documents from a JSON file.

    Args:
        input_path: Path to the JSON file created by save_documents.

    Returns:
        The list of document dictionaries.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid UTF-8 JSON or is not a list.
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Could not read the document file as UTF-8: {path}") from error

    try:
        documents = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Could not parse JSON in {path}: {error}") from error

    if not isinstance(documents, list):
        raise ValueError("The document file must contain a JSON list of documents.")
    return documents


def _print_result(name: str, passed: bool) -> None:
    """Print a single PASS or FAIL line."""
    status = "PASS" if passed else "FAIL"
    print(f"{name}: {status}")


def _run_integrity_tests(
    cleaned_df: pd.DataFrame,
    documents: list[dict],
    loaded_documents: list[dict],
    max_chars: int,
) -> None:
    """Check that the saved documents still match the cleaned FAQ rows."""
    print()
    print("Integrity tests")

    original_docs = [doc for doc in documents if doc["chunk_index"] == 0]
    count_matches = len(original_docs) == len(cleaned_df)
    _print_result(
        "1. Original documents match cleaned FAQ count",
        count_matches,
    )

    source_ids = {int(source_id) for source_id in cleaned_df["id"].tolist()}
    document_source_ids = {int(doc["source_id"]) for doc in documents}
    ids_present = source_ids <= document_source_ids
    _print_result("2. Every original source_id appears", ids_present)

    required_fields = ["category", "question", "answer", "text"]
    fields_present = all(
        all(field in doc and str(doc[field]).strip() != "" for field in required_fields)
        for doc in documents
    )
    _print_result("3. Every document has category, question, answer, and text", fields_present)

    round_trip = loaded_documents == documents
    _print_result("4. JSON save/load round trip preserves all data", round_trip)

    no_empty = all(str(doc["text"]).strip() != "" for doc in documents) and len(documents) > 0
    _print_result("5. No empty documents or chunks", no_empty)

    short_records_unsplit = True
    docs_by_source: dict[int, list[dict]] = {}
    for doc in documents:
        docs_by_source.setdefault(int(doc["source_id"]), []).append(doc)

    for _, row in cleaned_df.iterrows():
        source_id = int(row["id"])
        full_text = format_document_text(
            str(row["category"]),
            str(row["question"]),
            str(row["answer"]),
        )
        related = docs_by_source.get(source_id, [])
        if len(full_text) <= max_chars:
            if len(related) != 1 or related[0]["doc_id"] != f"doc_{source_id}":
                short_records_unsplit = False
                break
            if related[0]["chunk_index"] != 0 or related[0]["text"] != full_text:
                short_records_unsplit = False
                break
    _print_result("6. Short FAQ records remain unsplit", short_records_unsplit)


def _run_long_text_test() -> None:
    """Split one made-up long FAQ and print PASS or FAIL for each check.

    The made-up row is kept in memory only. It is not written to documents.json.
    """
    print()
    print("Long-text splitting test")

    category = "Library"
    question = "Can you describe the archive in detail?"
    sentence = (
        "The archive stores course files, notices, and project reports for "
        "Greenfield Institute of Technology. "
    )
    target_length = 2500
    prefix_length = len(format_document_text(category, question, ""))
    answer_parts: list[str] = []
    while prefix_length + sum(len(part) for part in answer_parts) < target_length:
        answer_parts.append(sentence)
    answer = "".join(answer_parts).strip()

    fake_row = pd.DataFrame(
        [
            {
                "id": 999,
                "category": category,
                "question": question,
                "answer": answer,
            }
        ]
    )
    full_text = format_document_text(category, question, answer)
    chunks = build_documents(fake_row, max_chars=1000, overlap=100)

    print(f"Fake text length: {len(full_text)}")
    print(f"Chunks generated: {len(chunks)}")

    multiple_chunks = len(chunks) > 1
    _print_result("Multiple chunks are generated", multiple_chunks)

    context_kept = all(
        chunk["text"].startswith(f"Category: {category}\nQuestion: {question}\nAnswer:")
        for chunk in chunks
    )
    _print_result("Every chunk keeps the category and question", context_kept)

    same_source = all(chunk["source_id"] == 999 for chunk in chunks)
    _print_result("Every chunk keeps the same source_id", same_source)

    indexes = [chunk["chunk_index"] for chunk in chunks]
    sequential_indexes = indexes == list(range(len(chunks)))
    _print_result("Chunk indexes are sequential", sequential_indexes)

    expected_ids = [f"doc_999_chunk_{index + 1}" for index in range(len(chunks))]
    sequential_ids = [chunk["doc_id"] for chunk in chunks] == expected_ids
    _print_result("Chunk ids increase in order", sequential_ids)

    no_empty_chunks = all(chunk["text"].strip() != "" for chunk in chunks)
    _print_result("No empty chunks are generated", no_empty_chunks)

    within_limit = all(len(chunk["text"]) <= 1000 for chunk in chunks)
    _print_result("Every chunk stays within max_chars", within_limit)

    original_answer_kept = all(chunk["answer"] == answer for chunk in chunks)
    _print_result("Original answer is kept on every chunk", original_answer_kept)

    overlap_kept = True
    if len(chunks) > 1:
        for previous, following in zip(chunks, chunks[1:]):
            previous_answer = previous["text"].split("\nAnswer: ", 1)[1]
            following_answer = following["text"].split("\nAnswer: ", 1)[1]
            shared = previous_answer[-100:]
            if shared.strip() not in following_answer:
                overlap_kept = False
                break
    _print_result("Consecutive chunks share the answer overlap", overlap_kept)


if __name__ == "__main__":
    # Import here so this file's functions can also be used on their own.
    from src.data_loader import clean_dataset, load_dataset

    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "college_faq.csv"
    output_path = project_root / "data" / "documents.json"
    max_chars = 1000

    cleaned_df = clean_dataset(load_dataset(csv_path))
    documents = build_documents(cleaned_df, max_chars=max_chars, overlap=100)
    save_documents(documents, output_path)
    loaded_documents = load_documents(output_path)

    text_lengths = [len(document["text"]) for document in documents]
    average_length = sum(text_lengths) / len(text_lengths) if text_lengths else 0
    source_counts: dict[int, int] = {}
    for document in documents:
        source_id = int(document["source_id"])
        source_counts[source_id] = source_counts.get(source_id, 0) + 1
    split_count = sum(1 for count in source_counts.values() if count > 1)

    print(f"Cleaned FAQ records: {len(cleaned_df)}")
    print(f"Total documents: {len(documents)}")
    print(f"Average text length: {average_length:.1f}")
    print(f"Minimum text length: {min(text_lengths) if text_lengths else 0}")
    print(f"Maximum text length: {max(text_lengths) if text_lengths else 0}")
    print(f"FAQ records that required splitting: {split_count}")
    print()
    print("Sample document 1:")
    print(json.dumps(documents[0], indent=2, ensure_ascii=False))
    print()
    print("Sample document 2:")
    print(json.dumps(documents[1], indent=2, ensure_ascii=False))

    _run_integrity_tests(cleaned_df, documents, loaded_documents, max_chars)
    _run_long_text_test()

    # The fake row uses source id 999 and must not be stored in the JSON file.
    saved_again = load_documents(output_path)
    fake_was_saved = any(int(document["source_id"]) == 999 for document in saved_again)
    print()
    _print_result("Fake long record was not saved", not fake_was_saved)
