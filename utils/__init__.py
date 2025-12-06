# Healthcare Assistant Utils Package
"""
Utility modules for the Healthcare Assistant application.

This package contains:
- pubmed_client: PubMed API integration
- vector_store: Pinecone vector database management
- gemini_client: Google Gemini AI API client
- rag_pipeline: Retrieval-Augmented Generation pipeline
"""

__version__ = "1.0.0"
__author__ = "Healthcare Assistant Team"

# Import main classes for easier access
from .pubmed_client import PubMedClient
from .vector_store import MedicalVectorStore
from .gemini_client import GeminiClient
from .rag_pipeline import MedicalRAGPipeline

__all__ = [
    'PubMedClient',
    'MedicalVectorStore',
    'GeminiClient',
    'MedicalRAGPipeline'
]