import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models.chat_models import BaseChatModel


def load_api_key() -> str:
    """
    Load the Gemini API key from environment variables.

    The key must be set as GEMINI_API_KEY in the environment
    or in a .env file loaded prior to calling this function.

    Returns:
        The API key string.

    Raises:
        EnvironmentError: If the key is not found in the environment.
    """
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. "
            "Export it or add it to your .env file."
        )
    return key


def build_llm(
    api_key: str,
    model: str = "gemini-2.5-flash",
    temperature: float = 0.3,
) -> BaseChatModel:
    """
    Instantiate and return a Gemini chat model.

    The model is configured for retrieval-augmented generation:
    a low temperature keeps answers grounded and factual,
    while convert_system_message_to_human ensures compatibility
    with Gemini's message format.

    Args:
        api_key: Google Gemini API key.
        model: Model identifier string. Defaults to gemini-1.5-flash.
        temperature: Sampling temperature between 0.0 and 1.0.
                     Lower values produce more deterministic output.

    Returns:
        A configured BaseChatModel instance.
    """
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        convert_system_message_to_human=True,
    )