import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any,Tuple
from sklearn.metrics.pairwise import cosine_similarity
import os

def get_collection(
    Persist_directory: str = r"C:\chromadb_data\RagTestCollection",
    Collection_name: str = "RagTestCollection"
):
    """Initialize or load and return the ChromaDB collection."""
    os.makedirs(Persist_directory, exist_ok=True)
    client = chromadb.PersistentClient(path=Persist_directory)
    collection = client.get_or_create_collection(
        name=Collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def add_documents(documents: List[Any], embeddings: np.ndarray, Persist_directory: str = "C:\\chromadb_data\\RagTestCollection", Collection_name: str = "RagTestCollection"):
    """
    Add documents and their embeddings to the ChromaDB collection.

    Args:
        collection: The ChromaDB collection to add documents to.
        documents (List[Any]): List of documents with metadata.
        embeddings (np.ndarray): Array of embeddings corresponding to the documents.
    """
    try:
        try:
                os.makedirs(Persist_directory, exist_ok=True)
                client = chromadb.PersistentClient(path=Persist_directory)
                if Collection_name not in [col.name for col in client.list_collections()]:
                    collection = client.create_collection(name=Collection_name,metadata={"hnsw:space": "cosine"})
                    print(f"Collection '{Collection_name}' created.")
                else:
                    collection = client.get_collection(name=Collection_name)
                    print(f"Collection '{Collection_name}' loaded.")
        except Exception as e:
                print(f"Error initializing ChromaDB: {e}")
                raise

        ids = [str(uuid.uuid4()) for _ in range(len(documents))]
        metadatas = [
            {
                "Filename": str(doc.metadata["Filename"]),
                "Filepath": str(doc.metadata["Filepath"]),
                "Filetype": str(doc.metadata["Filetype"])
            } for doc in documents
        ]
        content = [str(doc.page_content) for doc in documents]
        collection.add(ids=ids, embeddings=embeddings.tolist(), metadatas=metadatas, documents=content)
        print(f"Added {len(documents)} documents to collection '{collection.name}'.")
    except Exception as e:
        print(f"Error adding documents to ChromaDB: {e}")
        raise

if __name__ == "__main__":
    # Example usage
    collection_name = "RagTestCollection"
    persist_directory = "C:\\chromadb_data\\RagTestCollection"
    add_documents(documents=[], embeddings=np.array([]), Persist_directory=persist_directory, Collection_name=collection_name)  # Replace with actual documents and embeddings