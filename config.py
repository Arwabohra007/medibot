"""
config.py — central configuration for MediBot.
All model names, paths, and tunable parameters live here.
"""

# Paths
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"

# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# LLM
GROQ_MODEL_NAME = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.5
LLM_MAX_TOKENS = 512

# Retrieval
RETRIEVAL_K = 3

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# UI
PAGE_TITLE = "MediBot"
PAGE_ICON = "🩺"
DISCLAIMER = (
    "⚠️ For educational purposes only. "
    "Not a substitute for professional medical advice."
)
