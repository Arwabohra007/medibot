"""
medibot.py — Streamlit web UI for MediBot.

Run with:
    streamlit run medibot.py

Build the vector store first:
    python create_memory_for_llm.py
"""

import os
import textwrap

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    DB_FAISS_PATH,
    DISCLAIMER,
    EMBEDDING_MODEL_NAME,
    GROQ_MODEL_NAME,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    PAGE_ICON,
    PAGE_TITLE,
    RETRIEVAL_K,
)

load_dotenv()


# ---------------------------------------------------------------------------
# Cached resources — loaded once per session
# ---------------------------------------------------------------------------

@st.cache_resource
def get_vectorstore() -> FAISS | None:
    """Load and cache the FAISS vector store."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    try:
        db = FAISS.load_local(
            DB_FAISS_PATH,
            embedding_model,
            allow_dangerous_deserialization=True,
        )
        return db
    except Exception as exc:
        st.error(
            f"Could not load vector store from '{DB_FAISS_PATH}'. "
            f"Run `python create_memory_for_llm.py` first.\n\nDetails: {exc}"
        )
        return None


@st.cache_resource
def get_llm() -> ChatGroq | None:
    """Initialise and cache the Groq LLM."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY not found. Add it to your .env file and restart.")
        return None
    return ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(context: str, question: str) -> str:
    return textwrap.dedent(f"""
        You are a helpful medical assistant.

        Instructions:
        - Use the provided context as your primary source.
        - If the answer is not clearly available, give the best possible
          response based on the context.
        - You may summarise or infer from the context, but do NOT introduce
          completely unrelated information.
        - Keep the answer clear, relevant, and concise.
        - Avoid unsafe or misleading medical advice.

        Context:
        {context}

        Question:
        {question}

        Answer:
    """).strip()


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON)
    st.title(f"{PAGE_ICON} Ask MediBot")

    # Initialise resources
    vectorstore = get_vectorstore()
    llm = get_llm()

    if vectorstore is None or llm is None:
        st.stop()

    # Initialise chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render existing messages
    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    # Handle new input
    user_query = st.chat_input("Ask your medical question…")
    if not user_query:
        st.caption(DISCLAIMER)
        return

    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Retrieve context
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    docs = retriever.invoke(user_query)

    if not docs:
        st.warning("No relevant medical data found for your query.")
        st.caption(DISCLAIMER)
        return

    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = build_prompt(context, user_query)

    # Generate and display response
    try:
        with st.spinner("Thinking…"):
            response = llm.invoke(prompt)
            result = response.content
    except Exception as exc:
        st.error(f"LLM error: {exc}")
        st.caption(DISCLAIMER)
        return

    st.chat_message("assistant").markdown(result)
    st.session_state.messages.append({"role": "assistant", "content": result})

    # Source expander
    with st.expander("📄 Source chunks used", expanded=False):
        for i, doc in enumerate(docs, 1):
            st.markdown(f"**Source {i}** — `{doc.metadata}`")
            st.caption(doc.page_content[:300] + "…")

    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
