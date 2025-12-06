import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    # API Keys
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "us-west1-gcp-free")

    # PubMed Configuration
    PUBMED_EMAIL = os.getenv("PUBMED_EMAIL", "your-email@example.com")
    PUBMED_API_KEY = os.getenv("PUBMED_API_KEY", "")  # Optional

    # Pinecone Configuration
    PINECONE_INDEX_NAME = "medical-knowledge-base"
    VECTOR_DIMENSION = 768

    # Model Configuration - UPDATED MODEL NAMES
    GEMINI_MODEL = "gemini-1.5-flash"  # Updated to current model
    EMBEDDING_MODEL = "models/text-embedding-004"  # Full model name

    # App Configuration
    MAX_RESULTS = 10
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    @classmethod
    def validate_config(cls):
        """Validate that required configuration is present"""
        required_keys = [
            ("GEMINI_API_KEY", cls.GEMINI_API_KEY),
            ("PINECONE_API_KEY", cls.PINECONE_API_KEY),
        ]

        missing_keys = [key for key, value in required_keys if not value]

        if missing_keys:
            raise ValueError(f"Missing required environment variables: {missing_keys}")

        return True