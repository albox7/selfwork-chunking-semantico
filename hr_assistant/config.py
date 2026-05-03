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
    # Provider: "openai", "local", "ollama"
    EMBEDDING_PROVIDER = "local"

    # Nome del modello (cambia in base al provider)
    MODEL_NAME = "all-mpnet-base-v2"

    # Percorso locale per i modelli (solo se EMBEDDING_PROVIDER="local")
    MODEL_PATH = "modelli/mio_modello"

    # Configurazione OpenAI (solo se EMBEDDING_PROVIDER="openai")
    OPENAI_EMBEDDINGS_KEY = os.getenv("OPENAI_API_KEY")

    # Completamento (Ollama)
    LLM_MODEL = "llama3.2"
    LLM_MODEL_LOW = "llama3.2"
    AI_API_URL = "http://localhost:11434/v1"
    AI_API_KEY = "ollama"