from typing import List, Dict, Optional, Tuple
from utils.pubmed_client import PubMedClient
from utils.vector_store import MedicalVectorStore
from utils.gemini_client import GeminiClient
import streamlit as st


class MedicalRAGPipeline:
    def __init__(self, config):
        self.config = config

        # Initialize components
        self.pubmed_client = PubMedClient(
            email=config.PUBMED_EMAIL,
            api_key=config.PUBMED_API_KEY
        )

        self.vector_store = MedicalVectorStore(
            api_key=config.PINECONE_API_KEY,
            environment=config.PINECONE_ENVIRONMENT,
            index_name=config.PINECONE_INDEX_NAME,
            dimension=config.VECTOR_DIMENSION
        )

        self.gemini_client = GeminiClient(
            api_key=config.GEMINI_API_KEY,
            model_name=config.GEMINI_MODEL
        )

    def process_query(self, query: str, query_type: str = "general") -> Dict:
        """Main pipeline for processing medical queries"""

        # Step 1: Generate query embedding
        query_embedding = self.gemini_client.generate_query_embedding(query)

        # Step 2: Search existing knowledge base
        existing_docs = self.vector_store.search_medical_content(
            query_embedding=query_embedding,
            top_k=3
        )

        # Step 3: Search PubMed for additional context
        new_articles = []
        if query_type == "drug_interaction":
            # Extract drug name from query (simple approach)
            drug_name = self._extract_drug_name(query)
            new_articles = self.pubmed_client.get_drug_interactions(drug_name)
        elif query_type == "disease_info":
            # Extract condition from query
            condition = self._extract_condition(query)
            new_articles = self.pubmed_client.get_disease_info(condition)
        else:
            # General search
            new_articles = self.pubmed_client.search_and_fetch(query, max_results=5)

        # Step 4: Add new articles to vector store if found
        if new_articles:
            article_texts = []
            for article in new_articles:
                text = f"{article.get('title', '')} {article.get('abstract', '')}"
                article_texts.append(text)

            if article_texts:
                embeddings = self.gemini_client.generate_embeddings(article_texts)
                self.vector_store.add_pubmed_articles(new_articles, embeddings)

        # Step 5: Combine all relevant documents
        all_docs = existing_docs + [
            {
                'content': f"Title: {art.get('title', '')}\nAbstract: {art.get('abstract', '')}",
                'metadata': art
            } for art in new_articles[:3]  # Limit new articles
        ]

        # Step 6: Generate response
        if query_type == "drug_interaction":
            drug_name = self._extract_drug_name(query)
            response = self.gemini_client.analyze_drug_interactions(drug_name, all_docs)
        elif query_type == "disease_info":
            condition = self._extract_condition(query)
            response = self.gemini_client.explain_medical_condition(condition, all_docs)
        else:
            # General medical query
            prompt = self.gemini_client.create_medical_prompt(query, all_docs)
            response = self.gemini_client.generate_response(prompt)

        return {
            'response': response,
            'sources': all_docs,
            'pubmed_articles': new_articles
        }

    def _extract_drug_name(self, query: str) -> str:
        """Simple drug name extraction (can be improved with NER)"""
        # This is a simple approach - in production, use proper NER
        common_words = ['drug', 'medication', 'interaction', 'with', 'and', 'side', 'effects']
        words = query.lower().split()

        # Find potential drug names (words not in common words)
        drug_candidates = [word for word in words if word not in common_words and len(word) > 3]

        return drug_candidates[0] if drug_candidates else query

    def _extract_condition(self, query: str) -> str:
        """Simple condition extraction"""
        # Remove common question words
        stop_words = ['what', 'is', 'how', 'why', 'when', 'where', 'tell', 'me', 'about']
        words = query.lower().split()

        filtered_words = [word for word in words if word not in stop_words]

        return ' '.join(filtered_words) if filtered_words else query

    def search_existing_knowledge(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search only existing knowledge base"""
        query_embedding = self.gemini_client.generate_query_embedding(query)
        return self.vector_store.search_medical_content(query_embedding, top_k=top_k)

    def add_patient_record(self, record_data: Dict) -> bool:
        """Add patient record to knowledge base (with proper privacy considerations)"""
        try:
            # In a real application, ensure proper anonymization and consent
            content = f"""
            Patient ID: {record_data.get('id', 'Anonymous')}
            Age: {record_data.get('age', 'N/A')}
            Gender: {record_data.get('gender', 'N/A')}
            Chief Complaint: {record_data.get('chief_complaint', '')}
            History: {record_data.get('history', '')}
            Diagnosis: {record_data.get('diagnosis', '')}
            Treatment: {record_data.get('treatment', '')}
            """

            embedding = self.gemini_client.generate_embeddings([content])[0]

            document = {
                'content': content,
                'metadata': {
                    'source': 'patient_record',
                    'patient_id': record_data.get('id', ''),
                    'date_added': record_data.get('date', ''),
                    'type': 'clinical_record'
                }
            }

            self.vector_store.add_documents([document], [embedding])
            return True

        except Exception as e:
            print(f"Error adding patient record: {e}")
            return False

    def get_vector_store_stats(self) -> Dict:
        """Get statistics about the knowledge base"""
        return self.vector_store.get_index_stats()

    def clear_knowledge_base(self):
        """Clear all data from vector store (admin function)"""
        self.vector_store.delete_all()