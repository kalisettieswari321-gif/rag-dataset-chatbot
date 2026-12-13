"""Retrieve the closest FAQ documents for a user question."""

from src.config import DOCUMENTS_PATH, SIMILARITY_THRESHOLD, TOP_K
from src.embeddings import embed_query, load_embeddings
from src.preprocessing import load_documents
from src.vector_store import build_index, load_index, search_index


class Retriever:
    """Search the saved FAISS index and return ranked FAQ documents."""

    def __init__(self) -> None:
        """Load the documents and the FAISS index, then check their sizes."""
        self.documents = load_documents(DOCUMENTS_PATH)
        try:
            self.index = load_index()
        except FileNotFoundError:
            embeddings = load_embeddings()
            if embeddings.shape[0] != len(self.documents):
                raise ValueError(
                    "Document count "
                    f"({len(self.documents)}) does not match embedding rows "
                    f"({embeddings.shape[0]}). Rerun the embeddings module."
                )
            self.index = build_index(embeddings)
        if int(self.index.ntotal) != len(self.documents):
            raise ValueError(
                "The FAISS index has "
                f"{int(self.index.ntotal)} vectors but documents.json has "
                f"{len(self.documents)} records. "
                "Rerun the embeddings module and then the vector_store module."
            )

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Return the closest documents for one question, best match first.

        Args:
            query: The user's question.
            top_k: How many matches to return.

        Returns:
            Ranked items with rank, score, and the original document.
        """
        if not isinstance(query, str) or query.strip() == "":
            raise ValueError("query must be a non-empty string.")

        scores, ids = search_index(self.index, embed_query(query), top_k)
        results: list[dict] = []
        for rank, (score, row_id) in enumerate(zip(scores, ids), start=1):
            results.append(
                {
                    "rank": rank,
                    "score": float(score),
                    "document": self.documents[int(row_id)],
                }
            )
        return results

    @staticmethod
    def filter_relevant(
        results: list[dict],
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        """Keep matches whose score is at least the threshold.

        Args:
            results: Items returned by retrieve.
            threshold: Minimum cosine similarity to keep.

        Returns:
            The matches that are strong enough to use.
        """
        return [item for item in results if float(item["score"]) >= threshold]


def _print_query(retriever: Retriever, query: str) -> None:
    """Print the top matches and whether each one passes the threshold."""
    print()
    print(f"Query: {query}")
    results = retriever.retrieve(query, top_k=TOP_K)
    if not results:
        print("  No matches.")
        return
    for item in results:
        document = item["document"]
        label = "KEEP" if item["score"] >= SIMILARITY_THRESHOLD else "drop"
        print(
            f"  {item['rank']}. score={item['score']:.4f} "
            f"source_id={document['source_id']} "
            f"category={document['category']} "
            f"question={document['question']} "
            f"{label}"
        )


if __name__ == "__main__":
    retriever = Retriever()
    queries = [
        "What courses are offered?",
        "Which academic programs can students study?",
        "Does the institution help students find jobs?",
        "How do I get admitted to the college?",
        "What is the hostel fee?",
        "Can international students apply for admission?",
        "How much is the bus fee?",
        "What is the examination fee?",
        "What is the weather today?",
        "Who won the cricket match yesterday?",
    ]
    print(f"Threshold: {SIMILARITY_THRESHOLD}")
    for query in queries:
        _print_query(retriever, query)
