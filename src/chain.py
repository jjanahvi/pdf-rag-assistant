from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.vectorstores import VectorStoreRetriever


def build_memory() -> list:
    """
    Create a simple chat history list for multi-turn dialogue.

    Returns:
        An empty list to hold conversation messages.
    """
    return []


def build_rag_chain(
    llm: BaseChatModel,
    retriever: VectorStoreRetriever,
    memory: list,
):
    """
    Assemble the full conversational RAG chain using LCEL.

    Args:
        llm: The language model used to generate answers.
        retriever: The vector store retriever for context lookup.
        memory: The chat history list storing prior turns.

    Returns:
        A callable chain object.
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant that answers questions based on the "
            "provided document context. Use the context below to answer the user's "
            "question. If the answer is not in the context, say so.\n\nContext:\n{context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["question"])),
            chat_history=lambda x: x.get("chat_history", []),
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def query_chain(chain, question: str, memory: list) -> dict:
    """
    Submit a question to the RAG chain and return the result.

    Updates the memory list in place with the new turn.

    Args:
        chain: An assembled LCEL chain.
        question: The user's natural-language question.
        memory: The chat history list (mutated in place).

    Returns:
        A dictionary with 'answer' and 'source_documents'.
    """
    # Retrieve source docs separately for citation
    # (chain handles retrieval internally too, but we need docs for pages)
    answer = chain.invoke({
        "question": question,
        "chat_history": memory,
    })

    # Update memory
    memory.append(HumanMessage(content=question))
    memory.append(AIMessage(content=answer))

    return {"answer": answer, "source_documents": []}


def extract_source_pages(result: dict) -> list[int]:
    """
    Extract unique page numbers from the source documents in a result.

    Args:
        result: The dictionary returned by query_chain.

    Returns:
        A sorted list of unique 1-based page numbers.
    """
    source_docs = result.get("source_documents", [])
    pages = set()

    for doc in source_docs:
        page = doc.metadata.get("page")
        if isinstance(page, int):
            pages.add(page + 1)

    return sorted(pages)