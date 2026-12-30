from langchain_google_genai import ChatGoogleGenerativeAI
import os
from pprint import pprint
from pathlib import Path
from dotenv import load_dotenv
from . import Retriever

env_path = Path(__file__).resolve().parent.parent.parent / ".env"
print("Looking for .env at:", env_path)
print("File exists:", env_path.exists())

loaded = load_dotenv(dotenv_path=env_path, override=True, verbose=True)
api_key = os.getenv("GOOGLE_API_KEY")
print("Loaded:", loaded)
print("Key found:", bool(api_key))

def rag(query,Retriever,top_k=3,threshold=0.0):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, max_output_tokens=1024, api_key=api_key)
    retrieved_docs = Retriever.retrieve(query, top_k=top_k, threshold=threshold)
    if not retrieved_docs:
        print("No documents found above the threshold.")
        return None

    context = "\n\n".join([f"Document {i+1}:\n{doc['document']}" for i, doc in enumerate(retrieved_docs)])
    prompt = f"Answer the following question based on the provided context:\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    response = llm.invoke([prompt.format(query=query, context=context)])
    return response.content

if __name__ == "__main__":
    response = rag(query = "Explain the transformer architecture like I am 5 year old",
                   Retriever = Retriever,top_k=3,threshold=0.0)
    print(response)