"""Streamlit chat page for the Greenfield Institute FAQ chatbot."""

import streamlit as st

from src.chatbot import RAGChatbot
from src.config import SIMILARITY_THRESHOLD, TOP_K

SAMPLE_QUESTIONS = [
    "What courses are offered?",
    "How do I get admitted to the college?",
    "Does the college provide hostel facilities?",
    "What is the hostel fee?",
    "What is the weather today?",
]


st.set_page_config(page_title="GIT College FAQ Chatbot", page_icon="🎓")
st.title("GIT College FAQ Chatbot")
st.write(
    "Answers come only from the Greenfield Institute of Technology FAQ dataset. "
    "All college details are fictional and are shown here for demonstration."
)


@st.cache_resource
def load_chatbot() -> RAGChatbot:
    """Load the chatbot once and reuse it while the app stays open."""
    return RAGChatbot()


try:
    with st.spinner("Loading the chatbot..."):
        chatbot = load_chatbot()
except Exception as error:
    st.error(
        f"{error}\n\n"
        "Run the build steps in the README, then start the app again."
    )
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources: list[dict], show_scores: bool) -> None:
    """Show the records retrieved for one answer."""
    with st.expander("Retrieved source records"):
        if not sources:
            st.write("No records were retrieved.")
            return
        for source in sources:
            if source["used"]:
                usage = "used"
            else:
                usage = "ignored (below threshold)"
            heading = f"Source {source['source_id']} | {source['category']} | {usage}"
            if show_scores:
                heading += f" | score {source['score']:.4f}"
            st.markdown(f"**{heading}**")
            st.markdown(f"Question: {source['question']}")
            st.markdown(f"Answer: {source['answer']}")


with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k records", min_value=1, max_value=5, value=TOP_K)
    threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(SIMILARITY_THRESHOLD),
        step=0.05,
    )
    show_source_records = st.checkbox("Show source records", value=True)
    show_similarity_scores = st.checkbox("Show similarity scores", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.header("Sample questions")
    for sample in SAMPLE_QUESTIONS:
        st.write(f"- {sample}")


def show_assistant_message(message: dict) -> None:
    """Replay one saved assistant reply, including its sources."""
    st.markdown(message["content"])
    if message.get("error"):
        st.error(message["error"])
    if show_source_records:
        show_sources(message.get("sources", []), show_similarity_scores)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_assistant_message(message)
        else:
            st.markdown(message["content"])


question = st.chat_input("Ask a question about the college")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset..."):
            result = chatbot.ask(question, top_k=top_k, threshold=threshold)
        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "error": result["error"],
        }
        show_assistant_message(assistant_message)
    st.session_state.messages.append(assistant_message)
