"""Answer a college FAQ question from retrieved records."""

from src.config import FALLBACK_MESSAGE, SIMILARITY_THRESHOLD, TOP_K
from src.llm import LLMError, generate_answer
from src.retriever import Retriever


class RAGChatbot:
    """Retrieve FAQ records and answer only when a record is similar enough."""

    def __init__(self) -> None:
        """Prepare the retriever. The language model is called only when needed."""
        self.retriever = Retriever()

    def ask(
        self,
        question: str,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> dict:
        """Answer one question, or return the fallback when nothing is close enough.

        Args:
            question: The user's question.
            top_k: How many records to retrieve before filtering.
            threshold: Minimum similarity score for a record to be used.

        Returns:
            A dictionary with answer, sources, fallback, top_score, and error.
        """
        if not isinstance(question, str) or question.strip() == "":
            return {
                "answer": "Please type a question.",
                "sources": [],
                "fallback": False,
                "top_score": 0.0,
                "error": None,
            }

        results = self.retriever.retrieve(question, top_k=top_k)
        sources = []
        for item in results:
            document = item["document"]
            score = float(item["score"])
            sources.append(
                {
                    "source_id": document["source_id"],
                    "category": document["category"],
                    "question": document["question"],
                    "answer": document["answer"],
                    "score": score,
                    "used": score >= threshold,
                }
            )
        top_score = sources[0]["score"] if sources else 0.0

        # Weak matches must not be sent to the language model.
        relevant = Retriever.filter_relevant(results, threshold)
        if not relevant:
            return {
                "answer": FALLBACK_MESSAGE,
                "sources": sources,
                "fallback": True,
                "top_score": top_score,
                "error": None,
            }

        try:
            answer = generate_answer(
                question,
                [item["document"] for item in relevant],
            )
        except LLMError as error:
            return {
                "answer": f"Sorry, I could not generate an answer. {error}",
                "sources": sources,
                "fallback": False,
                "top_score": top_score,
                "error": str(error),
            }

        return {
            "answer": answer,
            "sources": sources,
            "fallback": answer == FALLBACK_MESSAGE,
            "top_score": top_score,
            "error": None,
        }


if __name__ == "__main__":
    chatbot = RAGChatbot()
    sample_questions = [
        "What courses are offered?",
        "What is the hostel fee?",
        "What is the weather today?",
    ]
    for sample in sample_questions:
        result = chatbot.ask(sample)
        print()
        print(f"Question: {sample}")
        print(f"Answer: {result['answer']}")
        print(f"Top score: {result['top_score']:.4f}")
        print(f"Fallback: {result['fallback']}")
