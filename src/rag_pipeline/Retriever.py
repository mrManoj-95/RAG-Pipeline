from . import embedding, vectorDB
from typing import List, Dict, Any,Tuple
import chromadb


def retrieve(query: str, top_k: int = 5, threshold: float = 0.0,Persist_directory: str = r"C:\chromadb_data\RagTestCollection",
    Collection_name: str = "RagTestCollection") -> List[Dict[str, Any]]:
        """
        Retrieve the top_k most similar documents to the query.

        Args:
            query (str): The query string.
            top_k (int): The number of top documents to retrieve.
            threshold (float): The similarity threshold for retrieving documents.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries containing the retrieved documents and their metadata.
        """
        try:
            collection = vectorDB.get_collection(Persist_directory, Collection_name)
            query_embedding = embedding.get_embeddings([query])
            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k
            )

            retrieved_docs = []
            for i,(doc_id, doc_content,meta,distances) in enumerate(zip(results['ids'][0], results['documents'][0], results['metadatas'][0], results['distances'][0])):
                #print(f"Document {i+1}: ID={doc_id}, Cosine Score={distances}, Metadata={meta}")
                doc_info = {
                    "id": doc_id,
                    "document": doc_content,
                    "metadata": meta,
                    "Cosine_score": distances,
                    "score_normalized": 1-distances  # Assuming distances are in [0, 1] range
                }
                if doc_info["score_normalized"] >= threshold:
                    retrieved_docs.append(doc_info)                
            return retrieved_docs
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            raise

if __name__ == "__main__":
    # Initialize the embedding manager and vector store
    # Create an instance of the Retriever
    retriever = retrieve(
        query="What is the Attention mechanism?",
        top_k=5,
        threshold=0.5
    )
    
    # Print retrieved documents
    for doc in retriever:
        print(f"ID: {doc['id']}, Score: {doc['score_normalized']}, Metadata: {doc['metadata']}")
