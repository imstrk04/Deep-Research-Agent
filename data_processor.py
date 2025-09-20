import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Define supported file types and their loaders
LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
}

def load_documents(data_path: str) -> list:
    """
    Loads all supported documents from the specified directory.
    """
    loader = DirectoryLoader(
        data_path,
        glob="**/*",
        loader_cls=lambda path: LOADER_MAPPING.get(os.path.splitext(path)[1])(path),
        show_progress=True,
        use_multithreading=True
    )
    print("Loading documents...")
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    return documents

def chunk_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Splits the documents into smaller chunks for processing.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    print("Splitting documents into chunks...")
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def create_and_save_embeddings(chunks: list, embedding_model_name: str, index_path: str):
    """
    Generates embeddings locally and saves them to a FAISS index.
    """
    print(f"Generating embeddings using '{embedding_model_name}'...")
    # Uses a local sentence-transformer model
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    # Create the FAISS vector store from the chunks
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save the vector store locally
    print(f"Saving FAISS index to '{index_path}'...")
    vector_store.save_local(index_path)
    print("Embeddings created and saved successfully.")