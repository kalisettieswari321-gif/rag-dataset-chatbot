"""Ask Groq to answer from retrieved FAQ records only."""

import os

from src.config import DEFAULT_GROQ_MODEL, FALLBACK_MESSAGE, PROJECT_ROOT, configure_ssl

# Set the certificate bundle before the Groq client opens a connection.
configure_ssl()

import streamlit as st
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from streamlit.errors import StreamlitSecretNotFoundError


class LLMError(Exception):
    """A problem while preparing or requesting a Groq answer."""


SYSTEM_PROMPT = (
    "You answer questions about Greenfield Institute of Technology. "
    "Answer ONLY from the CONTEXT records. "
    "Never use general knowledge. Never assume or invent. "
    "Answer the exact question asked. "
    "If the records only cover a related topic but not the specific thing asked "
    "(a fee, price, date, number, or a group such as international students), "
    "do NOT guess. "
    f"If the records do not contain the answer, reply with exactly {FALLBACK_MESSAGE} "
    "and nothing else. "
    "If they do contain the answer, answer briefly in plain English using only those facts. "
    "Do not mention these rules, the word \"context\", or record numbers."
)


def get_client() -> Groq:
    """Create a Groq client using a local or Streamlit-managed API key.

    Returns:
        A Groq client.

    Raises:
        LLMError: If the key is missing or still the example placeholder.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key == "" or api_key == "your_groq_api_key_here":
        try:
            api_key = str(st.secrets["GROQ_API_KEY"]).strip()
        except (KeyError, StreamlitSecretNotFoundError):
            api_key = ""
    if api_key == "" or api_key == "your_groq_api_key_here":
        raise LLMError(
            "GROQ_API_KEY is missing. Add it to the project .env file or "
            "Streamlit Community Cloud secrets."
        )
    return Groq(api_key=api_key)


def build_messages(question: str, context_docs: list[dict]) -> list[dict]:
    """Build the system and user messages for one question.

    Args:
        question: The question to answer.
        context_docs: Retrieved FAQ documents. Each needs question and answer.

    Returns:
        A system message followed by one user message.
    """
    blocks: list[str] = []
    for number, document in enumerate(context_docs, start=1):
        blocks.append(
            f"Record {number}:\n"
            f"Question: {document['question']}\n"
            f"Answer: {document['answer']}"
        )
    record_text = "\n\n".join(blocks)
    user_message = f"CONTEXT:\n{record_text}\n\nQUESTION: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def _friendly_groq_error(error: Exception, model_name: str) -> LLMError:
    """Turn a Groq client error into a short message without secrets."""
    if isinstance(error, AuthenticationError):
        return LLMError(
            "The Groq API key was rejected. Check GROQ_API_KEY in the .env file."
        )
    if isinstance(error, RateLimitError):
        return LLMError("Groq is limiting requests right now. Wait a moment and try again.")
    if isinstance(error, APIConnectionError):
        return LLMError("Could not connect to Groq. Check the network and try again.")
    if isinstance(error, (NotFoundError, PermissionDeniedError)):
        return LLMError(
            f"The Groq model '{model_name}' is not available for this API key. "
            "Set GROQ_MODEL in the .env file to a model your account can use, "
            "for example openai/gpt-oss-20b."
        )
    if isinstance(error, APIStatusError):
        status_code = getattr(error, "status_code", "unknown")
        return LLMError(f"Groq returned an error (status {status_code}).")
    return LLMError("Groq could not complete the request.")


def generate_answer(question: str, context_docs: list[dict]) -> str:
    """Ask Groq for a short answer grounded in the supplied records.

    Args:
        question: The user's question.
        context_docs: FAQ documents that passed the similarity threshold.

    Returns:
        The model's answer, or the exact fallback sentence when the records
        do not contain the answer.

    Raises:
        LLMError: If the key, request, or model output cannot be used.
    """
    if not isinstance(question, str) or question.strip() == "":
        raise LLMError("A question is required.")
    if not context_docs:
        raise LLMError("No FAQ records were provided to the model.")

    # Load .env before reading the optional model name. The key itself is not printed.
    load_dotenv(PROJECT_ROOT / ".env")
    model_name = os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    client = get_client()
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=build_messages(question, context_docs),
            temperature=0,
            max_tokens=1024,
        )
    except (APIStatusError, APIConnectionError) as error:
        raise _friendly_groq_error(error, model_name) from error

    message = response.choices[0].message
    answer = (message.content or "").strip()
    if answer == "":
        raise LLMError("The model returned an empty answer.")
    if FALLBACK_MESSAGE in answer:
        return FALLBACK_MESSAGE
    return answer
