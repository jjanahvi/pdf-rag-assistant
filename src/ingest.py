import hashlib
import os.path

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def compute_doc_id(file_path: str) -> str:
    """
    Compute a deterministic identifier for a document.

    The identifier is derived from stable file attributes
    (file name, resolved path, and last modified time) and
    hashed to produce a fixed-length, collision-resistant ID.

    Args:
        file_path: Path to the source document file.

    Returns:
        A hexadecimal string uniquely identifying the document.
    """
    path = Path(file_path)
    identity = f"{path.name}|{path.resolve()}|{os.path.getmtime(path)}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def discover_pdfs() -> List[Path]:
    """
    Discover all PDF files in the data directory.

    This function is responsible only for file discovery,
    not loading or processing document contents.

    Returns:
        A list of Paths to PDF files found in the data directory.
    """
    return sorted(list(DATA_DIR.glob("*.pdf")))


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a single PDF file and return its pages as Document objects.

    Each page of the PDF is loaded as a separate Document
    with loader-provided metadata such as page number.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of Document objects, one per page.
    """

    loader = PyPDFLoader(str(file_path))
    return loader.load()


def attach_doc_level_metadata(documents: List[Document], file_path: str, doc_id: str) -> None:
    """
    Attach document-level metadata to loaded Documents.

    This function mutates each Document in place by adding
    stable identity and source metadata while preserving
    existing loader-provided metadata (e.g., page numbers).

    Args:
        documents: Documents loaded from a single source file.
        file_path: Path to the source document file.
        doc_id: Deterministic identifier for the document.

    Returns:
        None
    """
    path = Path(file_path)
    last_modified = os.path.getmtime(path)

    for document in documents:
        document.metadata["doc_id"] = doc_id
        document.metadata["source"] = path.name
        document.metadata["file_path"] = str(path.resolve())
        document.metadata["last_modified_time"] = last_modified


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split Documents into smaller overlapping text chunks.

    Chunking improves retrieval quality by limiting context size
    while preserving semantic continuity through overlap.

    Args:
        documents: List of Documents to be split.

    Returns:
        A list of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def add_chunk_id(chunks: List[Document]) -> None:
    """
    Assign a chunk_id to each chunk, resetting per document.

    The chunk_id represents the position of a chunk within
    its parent document (identified by doc_id) and is stored
    in the chunk metadata.

    Args:
        chunks: List of chunked Document objects.

    Returns:
        None
    """
    doc_id_counters: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]

        if doc_id not in doc_id_counters:
            doc_id_counters[doc_id] = 0

        chunk.metadata["chunk_index"] = doc_id_counters[doc_id]
        chunk.metadata["chunk_id"] = f"{doc_id}_{doc_id_counters[doc_id]}"
        doc_id_counters[doc_id] += 1


def ingest_all_pdfs() -> List[Document]:
    """
    Ingest all PDF files from the data directory into chunked Documents.

    This function orchestrates the full ingestion pipeline:
    discovering PDF files, computing document identifiers,
    loading pages, attaching document-level metadata, splitting
    pages into chunks, and assigning chunk identifiers.

    Returns:
        A list of chunked Document objects ready for indexing.
    """
    all_chunks = []

    for pdf_path in discover_pdfs():
        doc_id = compute_doc_id(str(pdf_path))
        pages = load_pdf(str(pdf_path))

        if not pages:
            # TBD: log
            continue

        attach_doc_level_metadata(pages, str(pdf_path), doc_id)

        chunks = split_documents(pages)
        add_chunk_id(chunks)

        all_chunks.extend(chunks)

    return all_chunks


if __name__ == "__main__":
    chunks = ingest_all_pdfs()
    print(f"Ingested {len(chunks)} chunks.")
