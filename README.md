# PDF RAG Assistant

A conversational question-answering application that lets you chat with your PDF documents using Retrieval-Augmented Generation (RAG). Built with LangChain, Google Gemini, and Qdrant.

---

## How It Works

1. **Ingest** — PDF files placed in the `data/` directory are loaded, split into overlapping chunks, and tagged with document-level metadata (source file, page number, chunk index).
2. **Embed** — Each chunk is encoded into a vector using Google's `gemini-embedding-2-preview` model.
3. **Index** — Vectors are stored in an in-memory Qdrant vector store for fast semantic similarity search.
4. **Retrieve & Answer** — When you ask a question, the top-4 most relevant chunks are retrieved and passed as context to `gemini-2.5-flash`, which generates a grounded answer.
5. **Memory** — Conversation history is maintained across turns, enabling multi-turn follow-up questions.

---

## Architecture

```
data/
└── your_document.pdf
        │
        ▼
   ingest.py          ← PDF loading, chunking, metadata tagging
        │
        ▼
  retriever.py        ← Gemini embeddings + Qdrant vector store
        │
        ▼
    chain.py          ← LCEL chain: retriever → prompt → LLM → output parser
        │
        ▼
    main.py           ← CLI entry point with conversational REPL loop
```

---

## Project Structure

```
pdf_rag_assistant/
├── data/                  # Place your PDF files here
├── src/
│   ├── __init__.py
│   ├── ingest.py          # PDF discovery, loading, chunking, metadata
│   ├── retriever.py       # Embeddings and Qdrant vector store
│   ├── llm.py             # Gemini chat model initialisation
│   ├── chain.py           # LangChain LCEL conversational RAG chain
│   └── main.py            # CLI entry point
├── .env                   # API keys (not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Framework | LangChain (LCEL) |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | Google Gemini Embedding 2 Preview |
| Vector Store | Qdrant (in-memory) |
| PDF Loader | PyPDF via LangChain Community |
| Text Splitting | RecursiveCharacterTextSplitter |
| Environment | python-dotenv |

---

## Setup

### Prerequisites

- Python 3.11+
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

```bash
# Clone the repository
git clone https://github.com/janahvijanardhan/pdf_rag_agent.git
cd pdf_rag_agent

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

### Running

1. Place one or more PDF files in the `data/` directory.
2. Run the assistant:

```bash
python -m src.main
```

3. Ask questions about your documents:

```
=== PDF RAG Assistant ===

Ingesting PDFs from data/ ...
Ingested 13 chunks from the data directory.

Ready. Type your question or 'quit' to exit.

--------------------------------------------------

You: What is this document about?
Assistant: This document is about Blender keyboard shortcuts...

You: What are the first three shortcuts listed?
Assistant: The first three shortcuts are...
```

Type `quit` or `exit` to end the session.

---

## Key Design Decisions

**Qdrant over Chroma** — Qdrant provides a stable, production-grade vector store with a clean Python client. It runs in-memory for simplicity during development and can be pointed at a Qdrant server for production with a one-line change.

**LCEL over ConversationalRetrievalChain** — LangChain's modern Expression Language (LCEL) pipeline is more transparent, composable, and maintainable than the legacy chain classes. Each step (retrieval, prompt, LLM, parsing) is explicit and easy to extend.

**Deterministic chunk IDs** — Each chunk is assigned a stable ID derived from the file path, name, and last modified time. This makes the ingestion pipeline idempotent and ready for incremental updates.

**Low temperature (0.3)** — Keeps the LLM grounded in the retrieved context and reduces hallucination, which is important for document Q&A.

---

## Limitations & Future Improvements

- In-memory Qdrant does not persist across runs — documents are re-embedded on every startup. A persistent Qdrant client or server would fix this.
- Currently supports PDF files only. Support for `.docx`, `.txt`, and web pages could be added via additional LangChain loaders.
- No frontend — the interface is a CLI REPL. A Streamlit or FastAPI layer could be added on top of the existing pipeline with minimal changes.