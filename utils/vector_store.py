import pinecone
from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict, Optional, Tuple
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import hashlib
import json


class MedicalVectorStore:
    def __init__(self, api_key: str, environment: str, index_name: str, dimension: int = 768):
        self.api_key = api_key
        self.environment = environment
        self.index_name = index_name
        self.dimension = dimension

        # Initialize Pinecone
        self.pc = Pinecone(api_key=api_key)

        # Create or connect to index
        self._ensure_index_exists()
        self.index = self.pc.Index(index_name)

        # Text splitter for chunking documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _ensure_index_exists(self):
        """Create index if it doesn't exist"""
        try:
            existing_indexes = [index.name for index in self.pc.list_indexes()]

            if self.index_name not in existing_indexes:
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                print(f"Created new index: {self.index_name}")
            else:
                print(f"Using existing index: {self.index_name}")

        except Exception as e:
            print(f"Error managing index: {e}")

    def _generate_doc_id(self, text: str, metadata: Dict) -> str:
        """Generate unique ID for document"""
        content = f"{text}_{json.dumps(metadata, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()

    def add_documents(self, documents: List[Dict], embeddings: List[List[float]]):
        """Add documents with embeddings to vector store"""
        vectors_to_upsert = []

        for doc, embedding in zip(documents, embeddings):
            # Split document into chunks
            chunks = self.text_splitter.split_text(doc['content'])

            for i, chunk in enumerate(chunks):
                doc_id = f"{self._generate_doc_id(chunk, doc['metadata'])}_{i}"

                # Prepare metadata
                metadata = {
                    **doc['metadata'],
                    'chunk_id': i,
                    'content': chunk,
                    'total_chunks': len(chunks)
                }

                vectors_to_upsert.append({
                    'id': doc_id,
                    'values': embedding,  # You might want to re-embed chunks individually
                    'metadata': metadata
                })

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            try:
                self.index.upsert(vectors=batch)
                print(f"Upserted batch {i // batch_size + 1}")
            except Exception as e:
                print(f"Error upserting batch: {e}")

    def similarity_search(self, query_embedding: List[float],
                          top_k: int = 5,
                          filter_dict: Optional[Dict] = None) -> List[Dict]:
        """Search for similar documents"""
        try:
            response = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                filter=filter_dict,
                include_metadata=True,
                include_values=False
            )

            results = []
            for match in response['matches']:
                results.append({
                    'id': match['id'],
                    'score': match['score'],
                    'content': match['metadata'].get('content', ''),
                    'metadata': match['metadata']
                })

            return results

        except Exception as e:
            print(f"Error during similarity search: {e}")
            return []

    def add_pubmed_articles(self, articles: List[Dict], embeddings: List[List[float]]):
        """Add PubMed articles to vector store"""
        documents = []

        for article in articles:
            content = f"Title: {article.get('title', '')}\n\n"
            content += f"Abstract: {article.get('abstract', '')}\n\n"
            content += f"Journal: {article.get('journal', '')}\n"
            content += f"Authors: {article.get('authors', '')}"

            doc = {
                'content': content,
                'metadata': {
                    'source': 'pubmed',
                    'pmid': article.get('pmid', ''),
                    'title': article.get('title', ''),
                    'journal': article.get('journal', ''),
                    'pub_date': article.get('pub_date', ''),
                    'doi': article.get('doi', ''),
                    'url': article.get('url', '')
                }
            }
            documents.append(doc)

        self.add_documents(documents, embeddings)

    def search_medical_content(self, query_embedding: List[float],
                               content_type: Optional[str] = None,
                               top_k: int = 5) -> List[Dict]:
        """Search medical content with optional filtering"""
        filter_dict = {}
        if content_type:
            filter_dict['source'] = content_type

        return self.similarity_search(query_embedding, top_k, filter_dict)

    def get_index_stats(self) -> Dict:
        """Get statistics about the index"""
        try:
            stats = self.index.describe_index_stats()
            return {
                'total_vectors': stats.get('total_vector_count', 0),
                'dimension': stats.get('dimension', 0),
                'index_fullness': stats.get('index_fullness', 0)
            }
        except Exception as e:
            print(f"Error getting index stats: {e}")
            return {}

    def delete_all(self):
        """Delete all vectors from index (use with caution)"""
        try:
            self.index.delete(delete_all=True)
            print("Deleted all vectors from index")
        except Exception as e:
            print(f"Error deleting vectors: {e}")