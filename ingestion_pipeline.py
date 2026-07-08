import os
from typing import List, Any
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    TextLoader,
    PyMuPDFLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

# NEW: Import HuggingFace Embeddings instead of OpenAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


# ===========================
# STAGE 1: DOCUMENT LOADING
# ===========================

def load_documents(directory_path: str) -> List[Document]:
    """
    Scans a directory and loads all .txt and .pdf files into memory.
    """
    documents = []
    
    if not os.path.exists(directory_path):
        print(f"--> ERROR: Directory '{directory_path}' not found!")
        return documents

    files = os.listdir(directory_path)
    print(f"--> Found {len(files)} file(s) in '{directory_path}'. Starting extraction...")

    for file_name in files:
        file_path = os.path.join(directory_path, file_name)

        if file_name.endswith(".txt"):
            print(f"    - Extracting TXT : {file_name}")
            try:
                loader = TextLoader(file_path, encoding="utf-8")
                loaded_docs = loader.load()
            except UnicodeDecodeError:
                print(f"      (UTF-8 failed, retrying with latin-1)")
                loader = TextLoader(file_path, encoding="latin-1")
                loaded_docs = loader.load()
                
            documents.extend(loaded_docs)
            print(f"      Extracted {len(loaded_docs)} document object(s).")

        elif file_name.endswith(".pdf"):
            print(f"    - Extracting PDF : {file_name}")
            loader = PyMuPDFLoader(file_path)
            loaded_docs = loader.load()
            documents.extend(loaded_docs)
            print(f"      Extracted {len(loaded_docs)} page(s).")

    return documents


# ===========================
# STAGE 2: DOCUMENT CHUNKING
# ===========================

def split_documents(documents: List[Document], chunk_size: int = 800, chunk_overlap: int = 0) -> List[Document]:
    """
    Splits large documents into smaller chunks for the embedding model.
    """
    print(f"--> Initializing text splitter (Size: {chunk_size}, Overlap: {chunk_overlap})...")
    
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )

    chunks = splitter.split_documents(documents)
    print(f"--> Successfully split {len(documents)} raw documents into {len(chunks)} smaller chunks.")
    
    return chunks


# ===========================
# STAGE 3: CREATE EMBEDDINGS
# ===========================

def get_embeddings_model() -> HuggingFaceEmbeddings:
    """
    Initializes the local HuggingFace embedding model.
    The first time you run this, it will download the model (~90MB).
    """
    print("--> Loading local HuggingFace model 'all-MiniLM-L6-v2'...")
    # NEW: Initialize the free local model
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ===========================
# STAGE 4: CREATE VECTOR DATABASE
# ===========================

def create_vector_store(chunks: List[Document], embeddings: Any) -> Chroma:
    """
    Converts chunks to vectors using the local model and saves to Chroma.
    """
    print(f"--> Converting {len(chunks)} chunks into math vectors and saving to disk...")
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db",
        collection_metadata={"hnsw:space": "cosine"} 
    )

    print("--> Vector database successfully generated and saved!")
    return vector_store


# ===========================
# MAIN PIPELINE EXECUTION
# ===========================

def main():
    print("\n============================================")
    print("      RAG INGESTION PIPELINE STARTING       ")
    print("============================================\n")

    DOC_DIR = "DOCS"

    # Stage 1: Load
    print("[STAGE 1] Loading Documents")
    documents = load_documents(DOC_DIR)
    if not documents:
        print("No documents found. Pipeline stopped.")
        return
    print("\n")

    # Stage 2: Split
    print("[STAGE 2] Splitting Documents")
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=50) 
    print("\n")

    # Stage 3: Embeddings
    print("[STAGE 3] Initializing Embeddings")
    embeddings = get_embeddings_model()
    print("\n")

    # Stage 4: Store
    print("[STAGE 4] Storing in ChromaDB")
    vector_store = create_vector_store(chunks, embeddings)
    print("\n")

    print("============================================")
    print("            INGESTION COMPLETED             ")
    print(f" Database Location: {os.path.abspath('chroma_db')}")
    print("============================================")


if __name__ == "__main__":
    main()