from pathlib import Path
import os
from dotenv import load_dotenv
from src.rag_pipeline import dataloader, embedding, vectorDB, Rag

def main():
    # 1. Load environment variables from config.env in the project root
    env_path = Path(__file__).resolve().parent / "config.env"
    load_dotenv(dotenv_path=env_path)

    # 2. Load documents from the Data directory
    docs = dataloader.Loadfiles(pathtolookforfiles='./Data/')

    # 3. Split documents into chunks and generate embeddings
    split_docs = embedding.split_documents(docs)
    embeddings = embedding.get_embeddings([doc.page_content for doc in split_docs])

    # 4. Store embeddings and documents in ChromaDB
    collection_name = "RagTestCollection"
    persist_directory = r"C:\chromadb_data\RagTestCollection"
    vectorDB.add_documents(
        documents=split_docs,
        embeddings=embeddings,
        Persist_directory=persist_directory,
        Collection_name=collection_name,
    )

    print(f"Loaded {len(docs)} documents.")
    print(f"Split into {len(split_docs)} chunks.")
    print(f"Stored embeddings in '{collection_name}' at '{persist_directory}'.\n")

    # 5. Query the RAG pipeline
    query = "What is the Attention mechanism?"
    response = Rag.rag(
        query=query,
        Retriever=Rag.Retriever,
        top_k=5,
        threshold=0.5,
    )
    print("Answer:\n", response)


if __name__ == "__main__":
    main()