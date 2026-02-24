"""Load, chunk, and embed fraud policy documents for RAG retrieval."""

from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def load_documents(docs_dir: str | Path) -> List:
    loader = DirectoryLoader(str(docs_dir), glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    log.info(f"Loaded {len(docs)} policy documents from {docs_dir}")
    return docs


def chunk_documents(docs: List, chunk_size: int = 500, chunk_overlap: int = 50) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    log.info(f"Split into {len(chunks)} chunks")
    return chunks


def build_vector_store(
    chunks: List,
    collection_name: str = "fraud_policies",
    embedding_model: str = "all-MiniLM-L6-v2",
    persist_dir: Optional[str] = None,
) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )
    log.info(f"Vector store built – {len(chunks)} chunks indexed")
    return vectordb


def get_vector_store(
    collection_name: str = "fraud_policies",
    embedding_model: str = "all-MiniLM-L6-v2",
    persist_dir: Optional[str] = None,
) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
