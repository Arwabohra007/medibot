"""
create_memory_for_llm.py

Builds the FAISS vector database from PDF files in the data/ directory.
Run once before starting the chatbot:

    python create_memory_for_llm.py

"""

import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_PATH,
    DB_FAISS_PATH,
    EMBEDDING_MODEL_NAME,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_pdf_files(data: str) -> list:
    """Load all PDF files from *data* directory and return a list of Documents."""
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    log.info("Loaded %d pages from PDFs in '%s'.", len(documents), data)
    return documents


def create_chunks(documents: list) -> list:
    """Split documents into overlapping text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    log.info("Created %d text chunks.", len(chunks))
    return chunks


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a cached HuggingFace embedding model."""
    log.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_vectorstore(chunks: list, embedding_model: HuggingFaceEmbeddings) -> FAISS:
    """Embed *chunks* and return a FAISS vector store."""
    log.info("Building FAISS index for %d chunks…", len(chunks))
    db = FAISS.from_documents(
        tqdm(chunks, desc="Embedding chunks", unit="chunk"),
        embedding_model,
    )
    return db


def main() -> None:
    data_dir = Path(DATA_PATH)
    if not data_dir.exists() or not any(data_dir.glob("*.pdf")):
        log.error(
            "No PDF files found in '%s'. Add medical PDFs and try again.", DATA_PATH
        )
        return

    documents = load_pdf_files(DATA_PATH)
    if not documents:
        log.error("No documents loaded. Exiting.")
        return

    chunks = create_chunks(documents)
    embedding_model = get_embedding_model()
    db = build_vectorstore(chunks, embedding_model)

    Path(DB_FAISS_PATH).parent.mkdir(parents=True, exist_ok=True)
    db.save_local(DB_FAISS_PATH)
    log.info("Vector store saved to '%s'. ✓", DB_FAISS_PATH)


if __name__ == "__main__":
    main()
