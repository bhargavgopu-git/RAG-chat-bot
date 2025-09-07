"""
Configuration settings for the RAG Chatbot
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
    
    # Model Configuration
    DEFAULT_LLM_MODEL = "gpt-3.5-turbo"
    FALLBACK_LLM_MODEL = "gpt-3.5-turbo-instruct"
    EMBEDDING_MODEL = "text-embedding-ada-002"
    
    # Text Processing
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", 1000))
    TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))
    
    # FAISS Configuration
    VECTOR_STORE_PATH = "vector_store"
    
    # Streamlit Configuration
    PAGE_TITLE = "AI-Powered RAG Chatbot"
    PAGE_ICON = "🤖"
    
    # File Upload Configuration
    ALLOWED_EXTENSIONS = ["pdf", "txt", "docx"]
    MAX_FILE_SIZE_MB = 10


