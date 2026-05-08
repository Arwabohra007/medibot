<div align="center">

# 🩺 MediBot
### Context-Aware Medical Q&A using RAG

</div>

---

## Overview

MediBot is a **Retrieval-Augmented Generation (RAG)** chatbot that answers medical questions using a trusted PDF knowledge base — not LLM memory alone — to reduce hallucination in sensitive domains.

---

## Project Structure

```
medibot/
├── config.py                  # All constants and settings (single source of truth)
├── create_memory_for_llm.py   # Step 1 — build FAISS vector store from PDFs
├── connect_memory_with_llm.py # Step 2 — CLI chatbot
├── medibot.py                 # Step 3 — Streamlit web UI
├── data/                      # Put your medical PDFs here
├── vectorstore/               # Auto-generated FAISS index (gitignored)
├── requirements.txt
├── sample.env
├── Makefile
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# or
make setup
```

### 2. Set up your API key

```bash
cp sample.env .env
# Edit .env and add your GROQ_API_KEY
```

Get a free key at https://console.groq.com

### 3. Add medical PDFs

Place your PDF files in the `data/` directory.

### 4. Build the vector store

```bash
python create_memory_for_llm.py
# or
make build-db
```

### 5. Run MediBot

**Web UI (recommended):**
```bash
streamlit run medibot.py
# or
make run
```
Open http://localhost:8501

**CLI:**
```bash
python connect_memory_with_llm.py
# or
make cli
```

---

## Configuration

All tunable parameters live in `config.py`:

| Setting | Default | Description |
|---|---|---|
| `GROQ_MODEL_NAME` | `llama-3.1-8b-instant` | LLM model |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Embedding model |
| `RETRIEVAL_K` | `3` | Chunks retrieved per query |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `LLM_TEMPERATURE` | `0.5` | Response creativity |

---

## Tech Stack

- **LangChain** — RAG pipeline
- **FAISS** — vector similarity search
- **Groq + Llama 3.1** — LLM inference
- **HuggingFace Sentence Transformers** — embeddings
- **Streamlit** — web UI
- **Python 3.11+**

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FAISS store not found` | Run `make build-db` first |
| `GROQ_API_KEY not found` | Check your `.env` file |
| Low-quality answers | Increase `RETRIEVAL_K` in `config.py` |
| Slow first load | Embedding model downloads on first run |

---

## Future Improvements

- [ ] User-uploaded PDFs via the UI
- [ ] Streaming responses
- [ ] Multi-model support (OpenAI, Anthropic)
- [ ] Chat history persistence
- [ ] Unit tests for the RAG pipeline

---

> ⚠️ **Disclaimer:** For educational purposes only. Not a substitute for professional medical advice.
