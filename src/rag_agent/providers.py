"""LLM and embedding factories. The provider is picked in .env."""
from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import settings


class FastEmbedEmbeddings(Embeddings):
    """Small LangChain wrapper around fastembed (local ONNX models, no API key)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    p = settings.llm_provider.lower()
    kw = {} if settings.llm_temperature is None else {"temperature": settings.llm_temperature}
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=settings.llm_model, **kw)
    if p == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, **kw)
    if p == "azure":
        from langchain_openai import AzureChatOpenAI

        # reads AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and OPENAI_API_VERSION from the environment
        return AzureChatOpenAI(azure_deployment=settings.llm_model, **kw)
    if p == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.llm_model, **kw)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    p = settings.embedding_provider.lower()
    if p == "fastembed":
        # runs on CPU; the model (~200 MB) is downloaded on first use
        return FastEmbedEmbeddings(settings.embedding_model)
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)
    if p == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(azure_deployment=settings.embedding_model)
    if p == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=settings.embedding_model)
    if p == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.embedding_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
