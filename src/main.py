"""
PDF RAG Assistant — Command Line Interface

Run this module to start an interactive question-answering session
over the PDF documents placed in the data/ directory.

Usage:
    python -m src.main

Environment:
    GEMINI_API_KEY must be set before running.
"""
from dotenv import load_dotenv

from src.ingest import ingest_all_pdfs
from src.llm import load_api_key, build_llm
from src.retriever import build_embeddings, build_vector_store, build_retriever
from src.chain import build_memory, build_rag_chain, query_chain, extract_source_pages


def run() -> None:
    """
    Execute the full RAG pipeline and start an interactive Q&A session.

    This function orchestrates the complete pipeline in sequence:
      1. Load environment variables from .env.
      2. Ingest and chunk all PDFs from the data directory.
      3. Build the embedding model and vector store.
      4. Assemble the retriever, LLM, memory, and RAG chain.
      5. Enter a REPL loop accepting user questions until 'quit'.

    Returns:
        None
    """
    load_dotenv()

    print("=== PDF RAG Assistant ===\n")

    # 1. Ingest
    print("Ingesting PDFs from data/ ...")
    chunks = ingest_all_pdfs()

    if not chunks:
        print("No PDFs found in data/. Add PDF files and try again.")
        return

    print(f"Ingested {len(chunks)} chunks from the data directory.\n")

    # 2. Build retrieval stack
    api_key = load_api_key()
    embeddings = build_embeddings(api_key)
    vector_store = build_vector_store(chunks, embeddings, persist=True)
    retriever = build_retriever(vector_store, k=4)

    # 3. Build chain
    llm = build_llm(api_key)
    memory = build_memory()
    chain = build_rag_chain(llm, retriever, memory)

    print("Ready. Type your question or 'quit' to exit.\n")
    print("-" * 50)

    # 4. REPL
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not question:
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        result = query_chain(chain, question, memory)
        answer = result.get("answer", "No answer returned.")
        pages = extract_source_pages(result)

        print(f"\nAssistant: {answer}")

        if pages:
            print(f"Sources: pages {pages}")


if __name__ == "__main__":
    run()