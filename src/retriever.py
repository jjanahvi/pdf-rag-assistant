from typing import List

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


COLLECTION_NAME = "pdf_rag"
EMBEDDING_DIM = 3072  # gemini-embedding-2-preview default output dimension


def build_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """
    Instantiate the embedding model used for vector indexing and query encoding.

    Both document chunks and user queries must be embedded with the
    same model to ensure meaningful similarity comparisons.

    Args:
        api_key: Google Gemini API key.

    Returns:
        A GoogleGenerativeAIEmbeddings instance.
    """
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        google_api_key=api_key,
        task_type="retrieval_document",
    )


def build_vector_store(
    chunks: List[Document],
    embeddings: GoogleGenerativeAIEmbeddings,
    persist: bool = True,
) -> QdrantVectorStore:
    """
    Build a Qdrant vector store from a list of document chunks.

    Creates an in-memory Qdrant client, initialises a collection with
    cosine similarity, and indexes all chunks in a single call.

    The persist parameter is accepted for API compatibility but Qdrant
    in-memory mode does not write to disk; for persistence a Qdrant
    server or local-storage client would be used instead.

    Args:
        chunks: Chunked Document objects produced by the ingestion pipeline.
        embeddings: Embedding model to encode the chunks.
        persist: Accepted for interface compatibility (not used in-memory).

    Returns:
        A populated QdrantVectorStore instance.
    """
    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    vector_store.add_documents(chunks)

    return vector_store


def build_retriever(
    vector_store: QdrantVectorStore,
    k: int = 4,
) -> VectorStoreRetriever:
    """
    Wrap a Qdrant vector store as a LangChain retriever.

    The retriever performs semantic similarity search and returns
    the top-k most relevant chunks for a given query. k=4 is a
    reasonable default that balances context richness against
    token budget constraints.

    Args:
        vector_store: A populated QdrantVectorStore instance.
        k: Number of chunks to retrieve per query.

    Returns:
        A VectorStoreRetriever configured for similarity search.
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )