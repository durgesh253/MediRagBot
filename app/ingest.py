# ingestion pipeline
#  load PDFs → chunk → embed → save to FAISS vector store
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from app.config import *

def ingest_documnet():
    # Load documents from the directory
    loader = PyPDFDirectoryLoader(DATA_DIR)
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # Create embeddings
    embeddings = OpenAIEmbeddings(
        model_name=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY
    )
    print("Created embeddings")
    
    # Create vector store
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )
    print("Created vector store")

    # Save vector store
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("Vector store saved")