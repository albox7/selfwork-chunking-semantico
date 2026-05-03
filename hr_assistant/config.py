# config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # chromadb
    DOCUMENTS_DIR = "resumes"
    COLLECTION_NAME = "CVs"
    PERSISTENT_DIR = "data/chromadb"

    # Embeddings
    EMBEDDING_PROVIDER = "openai"
    MODEL_NAME = "text-embedding-3-small"
    MODEL_PATH = "modelli/mio_modello"
    OPENAI_EMBEDDINGS_KEY = os.getenv("OPENAI_API_KEY")

    # Completamento (OpenAI)
    LLM_MODEL = "gpt-4o"
    LLM_MODEL_LOW = "gpt-4o-mini"
    AI_API_URL = "https://api.openai.com/v1/"
    AI_API_KEY = os.getenv("OPENAI_API_KEY")