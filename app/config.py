from dotenv import load_dotenv
import os

load_dotenv()

# Model settings
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

# Chunking settings
CHUNK_SIZE = 800    # characters per chunk
CHUNK_OVERLAP = 100 # overlap between chunks

# Retrieval settings
TOP_K = 4          # how many chunks to retrieve

# Paths
DATA_DIR = "data/"
FAISS_INDEX_PATH = "faiss_index/"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")