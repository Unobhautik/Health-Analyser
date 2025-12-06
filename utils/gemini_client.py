import google.generativeai as genai
from typing import List, Dict, Optional
import time


class GeminiClient:
    def __init__(self, api_key: str, model_name: str = "gemini-1.5-flash"):
        self.api_key = api_key
        self.model_name = model_name

        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

        # For embeddings - use the full model name
        self.embedding_model = "models/text-embedding-004"

    def generate_response(self, prompt: str, max_tokens: int = 1000) -> str:
        """Generate response using Gemini"""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.3,
                )
            )

            # Check if response was blocked
            if response.candidates and response.candidates[0].finish_reason.name == "SAFETY":
                return "I apologize, but I cannot provide information on this topic due to safety guidelines. Please consult with a healthcare professional."

            return response.text
        except Exception as e:
            print(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while processing your request. Please try rephrasing your question."

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts"""
        embeddings = []

        for text in texts:
            try:
                # Clean text to avoid issues
                clean_text = text.strip()
                if not clean_text:
                    clean_text = "Empty content"

                result = genai.embed_content(
                    model=self.embedding_model,
                    content=clean_text,
                    task_type="RETRIEVAL_DOCUMENT"
                )
                embeddings.append(result['embedding'])
                time.sleep(0.1)  # Rate limiting
            except Exception as e:
                print(f"Error generating embedding for text: {e}")
                # Return zero vector as fallback - updated dimension
                embeddings.append([0.0] * 768)

        return embeddings

    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for a query"""
        try:
            clean_query = query.strip()
            if not clean_query:
                clean_query = "empty query"

            result = genai.embed_content(
                model=self.embedding_model,
                content=clean_query,
                task_type="RETRIEVAL_QUERY"
            )
            return result['embedding']
        except Exception as e:
            print(f"Error generating query embedding: {e}")
            return [0.0] * 768

    def create_medical_prompt(self, query: str, context_documents: List[Dict]) -> str:
        """Create a comprehensive prompt for medical queries"""

        # Build context from retrieved documents
        context = ""
        for i, doc in enumerate(context_documents, 1):
            context += f"\n--- Source {i} ---\n"
            content = doc.get('content', '')
            # Limit content length to avoid token limits
            if len(content) > 1000:
                content = content[:1000] + "..."
            context += f"Content: {content}\n"

            metadata = doc.get('metadata', {})
            if metadata.get('source') == 'pubmed':
                context += f"Title: {metadata.get('title', 'N/A')}\n"
                context += f"Journal: {metadata.get('journal', 'N/A')}\n"
                context += f"PMID: {metadata.get('pmid', 'N/A')}\n"

        prompt = f"""You are a knowledgeable medical assistant. Answer the following medical query based on the provided research context. 

IMPORTANT GUIDELINES:
- Provide accurate, evidence-based information
- Clearly cite sources when referencing specific studies
- Include appropriate medical disclaimers
- If information is insufficient, state limitations clearly
- Use clear, professional language
- Always recommend consulting healthcare professionals for medical decisions

QUERY: {query}

RESEARCH CONTEXT:
{context}

Please provide a comprehensive answer that addresses the query while following medical best practices and ethical guidelines. Include relevant citations and disclaimers as appropriate.

RESPONSE:"""

        return prompt

    def analyze_drug_interactions(self, drug_name: str, context_docs: List[Dict]) -> str:
        """Generate drug interaction analysis"""
        context = ""
        for i, doc in enumerate(context_docs[:3], 1):  # Limit to 3 docs
            content = doc.get('content', '')
            if len(content) > 500:
                content = content[:500] + "..."
            context += f"\nSource {i}: {content}\n"

        prompt = f"""As a medical assistant, analyze potential drug interactions and safety information for {drug_name} based on the provided research context.

Focus on:
1. Common drug interactions
2. Contraindications
3. Side effects and adverse reactions
4. Special populations (pregnancy, elderly, etc.)
5. Dosage considerations

Context from medical literature:
{context}

Please provide a structured analysis with appropriate medical disclaimers. Always recommend consulting with healthcare professionals.

IMPORTANT: This information is for educational purposes only and should not replace professional medical advice."""

        return self.generate_response(prompt)

    def explain_medical_condition(self, condition: str, context_docs: List[Dict]) -> str:
        """Generate explanation of medical condition"""
        context = ""
        for i, doc in enumerate(context_docs[:3], 1):  # Limit to 3 docs
            content = doc.get('content', '')
            if len(content) > 500:
                content = content[:500] + "..."
            context += f"\nSource {i}: {content}\n"

        prompt = f"""Provide a comprehensive explanation of {condition} based on current medical research.

Include:
1. Definition and overview
2. Causes and risk factors
3. Symptoms and signs
4. Diagnostic approaches
5. Treatment options
6. Prognosis and management

Research context:
{context}

Provide clear, patient-friendly explanations while maintaining medical accuracy. Include appropriate disclaimers about consulting healthcare professionals.

IMPORTANT: This information is for educational purposes only and should not replace professional medical advice."""

        return self.generate_response(prompt)

    def list_available_models(self):
        """List available Gemini models for debugging"""
        try:
            for model in genai.list_models():
                if 'generateContent' in model.supported_generation_methods:
                    print(f"Available model: {model.name}")
        except Exception as e:
            print(f"Error listing models: {e}")