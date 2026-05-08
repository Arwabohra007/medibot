"""
connect_memory_with_llm.py

CLI interface for MediBot. Run with:

    python connect_memory_with_llm.py

Requires the FAISS vector store to already exist.
Build it first with:

    python create_memory_for_llm.py

"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    DB_FAISS_PATH,
    EMBEDDING_MODEL_NAME,
    GROQ_MODEL_NAME,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    RETRIEVAL_K,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def build_rag_chain():
    """Initialise and return a LangChain RAG chain."""
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        log.error("GROQ_API_KEY not found. Set it in your .env file and try again.")
        sys.exit(1)

    if not Path(DB_FAISS_PATH).exists():
        log.error(
            "FAISS store not found at '%s'. Run create_memory_for_llm.py first.",
            DB_FAISS_PATH,
        )
        sys.exit(1)

    log.info("Loading embedding model…")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    log.info("Loading FAISS vector store…")
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True,
    )

    log.info("Initialising LLM: %s", GROQ_MODEL_NAME)
    llm = ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        api_key=groq_api_key,
    )

    retrieval_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_prompt)
    rag_chain = create_retrieval_chain(
        db.as_retriever(search_kwargs={"k": RETRIEVAL_K}),
        combine_docs_chain,
    )
    return rag_chain


def run_cli() -> None:
    """Interactive CLI loop for MediBot."""
    rag_chain = build_rag_chain()
    print("\n🩺  MediBot CLI — type 'quit' to exit\n")

    while True:
        try:
            user_query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_query:
            continue
        if user_query.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        response = rag_chain.invoke({"input": user_query})
        print(f"\nMediBot: {response['answer']}\n")

        print("Sources:")
        for doc in response["context"]:
            snippet = doc.page_content[:200].replace("\n", " ")
            print(f"  • {doc.metadata} → {snippet}…")
        print()


if __name__ == "__main__":
    run_cli()
