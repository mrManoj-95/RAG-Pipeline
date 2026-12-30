from langchain_community.document_loaders import DirectoryLoader, TextLoader, CSVLoader,PyMuPDFLoader
from pathlib import Path

def Loadfiles(pathtolookforfiles:str ='./Data/'):
    """
    Load text, CSV, and PDF files from specified directories.

    Returns:
        list: A list of loaded documents.
    """
    data_path = Path(pathtolookforfiles).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"The specified data directory '{data_path}' does not exist.")
    
    loadermapping = {
        '.txt': (TextLoader,{}),
        '.csv': (CSVLoader,{}),
        '.pdf': (PyMuPDFLoader,{})
    }


    all_docs = []
    for ext, (loader_cls, loader_kwargs) in loadermapping.items():
        loader = DirectoryLoader(data_path, glob=f"**/*{ext}", loader_cls=loader_cls, **loader_kwargs)
        docs = loader.load()
        for doc in docs:
            doc.metadata["Filename"] = Path(doc.metadata["source"]).name
            doc.metadata["Filepath"] = Path(doc.metadata["source"]).parent
            doc.metadata["Filetype"] = Path(doc.metadata["source"]).suffix
        all_docs.extend(docs)
        print(f"Found {len(docs)} {ext} files from '{data_path}'.")

    return all_docs

if __name__ == "__main__":
    pathtolookforfiles ='./Data/'
    docs = Loadfiles(pathtolookforfiles=pathtolookforfiles)
    print(f"Total documents loaded: {len(docs)}")