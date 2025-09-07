"""
RAG Chatbot - Main application combining document retrieval with LLM responses
"""
from typing import List, Tuple
import streamlit as st
from utils.document_processor import DocumentProcessor
from utils.vector_store import VectorStoreManager
from utils.llm_manager import LLMManager
from config import Config

class RAGChatbot:
    def __init__(self):
        self.config = Config()
        self.document_processor = DocumentProcessor(
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP
        )
        self.vector_store_manager = VectorStoreManager()
        self.llm_manager = LLMManager()
        
        # Load existing vector store if available
        self.vector_store_manager.load_vector_store()
    
    def process_documents(self, uploaded_files) -> bool:
        """Process uploaded documents and add to vector store"""
        if not uploaded_files:
            return False
        
        all_documents = []
        
        for uploaded_file in uploaded_files:
            # Process each file
            documents = self.document_processor.process_uploaded_file(uploaded_file)
            if documents:
                # Split documents into chunks
                chunks = self.document_processor.split_documents(documents)
                all_documents.extend(chunks)
        
        if all_documents:
            # Add to vector store
            success = self.vector_store_manager.add_documents(all_documents)
            if success:
                # Save the updated vector store
                self.vector_store_manager.save_vector_store()
            return success
        
        return False
    
    def get_relevant_context(self, query: str, k: int = 4) -> Tuple[str, List[dict]]:
        """Retrieve relevant context for the query"""
        # Search for relevant documents
        docs_with_scores = self.vector_store_manager.similarity_search_with_score(query, k=k)
        
        if not docs_with_scores:
            return "", []
        
        # Prepare context and metadata
        context_parts = []
        metadata_list = []
        
        for doc, score in docs_with_scores:
            context_parts.append(doc.page_content)
            metadata_list.append({
                "source": doc.metadata.get("filename", "Unknown"),
                "similarity_score": float(score),
                "content_preview": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            })
        
        context = "\n\n".join(context_parts)
        return context, metadata_list
    
    def generate_response(self, user_query: str, use_rag: bool = True) -> dict:
        """Generate response using RAG or direct LLM"""
        if use_rag:
            # Get relevant context
            context, source_metadata = self.get_relevant_context(user_query)
            
            if context:
                # Generate response with context
                response = self.llm_manager.generate_response(
                    prompt=user_query,
                    context=context,
                    use_context=True
                )
                
                return {
                    "response": response,
                    "sources": source_metadata,
                    "has_context": True
                }
            else:
                # No relevant context found
                response = self.llm_manager.generate_response(
                    prompt=user_query + "\n\nNote: No relevant documents were found in the knowledge base.",
                    use_context=False
                )
                
                return {
                    "response": response,
                    "sources": [],
                    "has_context": False
                }
        else:
            # Direct LLM response without RAG
            response = self.llm_manager.generate_response(
                prompt=user_query,
                use_context=False
            )
            
            return {
                "response": response,
                "sources": [],
                "has_context": False
            }
    
    def get_system_status(self) -> dict:
        """Get status of all system components"""
        vector_stats = self.vector_store_manager.get_stats()
        available_models = self.llm_manager.get_available_models()
        model_status = self.llm_manager.test_connection()
        
        return {
            "vector_store": vector_stats,
            "available_models": available_models,
            "model_connections": model_status
        }
    
    def clear_vector_store(self) -> bool:
        """Clear the vector store"""
        try:
            self.vector_store_manager.vector_store = None
            return True
        except Exception as e:
            st.error(f"Error clearing vector store: {str(e)}")
            return False


