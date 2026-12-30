from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag_pipeline.dataloader import Loadfiles
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any,Tuple
from sklearn.metrics.pairwise import cosine_similarity


model = SentenceTransformer("all-MiniLM-L6-v2")

def split_documents(documents):
    """
    Split documents into smaller chunks using RecursiveCharacterTextSplitter.

    Args:
        documents (list): A list of documents to be split.

    Returns:
        list: A list of split documents.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    split_docs = text_splitter.split_documents(documents)
    
    return split_docs


def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Args:
        texts (List[str]): List of texts to generate embeddings for.
    
    Returns:
        np.ndarray: Array of embeddings."""
    if not model:
        raise ValueError("Model is not loaded. Call _load_model() first.")
    try:
        embeddings = model.encode(texts, convert_to_numpy=True,show_progress_bar=True )
        print(f"Generated embeddings for {len(texts)} texts. Embedding shape: {embeddings.shape}")
        return embeddings
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        raise


if __name__ == "__main__":
    split_docs = split_documents(docs)
    embeddings = get_embeddings([doc.page_content for doc in split_docs])
    print(f"Generated embeddings for {len(embeddings)} chunks.")
