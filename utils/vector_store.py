"""
Vector store management using FAISS for document embeddings
"""
import os
import pickle
from typing import List, Optional, Tuple
import streamlit as st
import faiss
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from config import Config

class VectorStoreManager:
    def __init__(self, use_openai: bool = True):
        self.use_openai = use_openai
        self.vector_store = None
        self.config = Config()
        
        if use_openai and self.config.OPENAI_API_KEY:
            self.embeddings = OpenAIEmbeddings(
                openai_api_key=self.config.OPENAI_API_KEY,
                model=self.config.EMBEDDING_MODEL
            )
        else:
            # Fallback to sentence transformers
            self.embeddings = SentenceTransformerEmbeddings()
    
    def create_vector_store(self, documents: List[Document]) -> bool:
        """Create a new vector store from documents"""
        if not documents:
            st.warning("No documents provided to create vector store")
            return False
        
        try:
            # Create FAISS vector store
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            st.success(f"Vector store created with {len(documents)} document chunks")
            return True
            
        except Exception as e:
            st.error(f"Error creating vector store: {str(e)}")
            return False
    
    def add_documents(self, documents: List[Document]) -> bool:
        """Add new documents to existing vector store"""
        if not documents:
            return False
        
        try:
            if self.vector_store is None:
                return self.create_vector_store(documents)
            
            # Add documents to existing vector store
            self.vector_store.add_documents(documents)
            st.success(f"Added {len(documents)} new document chunks to vector store")
            return True
            
        except Exception as e:
            st.error(f"Error adding documents to vector store: {str(e)}")
            return False
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.vector_store is None:
            st.warning("No vector store available. Please upload documents first.")
            return []
        
        try:
            docs = self.vector_store.similarity_search(query, k=k)
            return docs
        except Exception as e:
            st.error(f"Error during similarity search: {str(e)}")
            return []
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """Search for similar documents with similarity scores"""
        if self.vector_store is None:
            return []
        
        try:
            docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
            return docs_with_scores
        except Exception as e:
            st.error(f"Error during similarity search with scores: {str(e)}")
            return []
    
    def save_vector_store(self, path: str = None) -> bool:
        """Save vector store to disk"""
        if self.vector_store is None:
            st.warning("No vector store to save")
            return False
        
        if path is None:
            path = self.config.VECTOR_STORE_PATH
        
        try:
            os.makedirs(path, exist_ok=True)
            self.vector_store.save_local(path)
            st.success(f"Vector store saved to {path}")
            return True
        except Exception as e:
            st.error(f"Error saving vector store: {str(e)}")
            return False
    
    def load_vector_store(self, path: str = None) -> bool:
        """Load vector store from disk"""
        if path is None:
            path = self.config.VECTOR_STORE_PATH
        
        if not os.path.exists(path):
            st.info("No existing vector store found")
            return False
        
        try:
            self.vector_store = FAISS.load_local(
                path, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            st.success(f"Vector store loaded from {path}")
            return True
        except Exception as e:
            st.error(f"Error loading vector store: {str(e)}")
            return False
    
    def get_stats(self) -> dict:
        """Get vector store statistics"""
        if self.vector_store is None:
            return {"status": "No vector store loaded", "document_count": 0}
        
        try:
            index_count = self.vector_store.index.ntotal
            return {
                "status": "Active",
                "document_count": index_count,
                "embedding_model": self.config.EMBEDDING_MODEL if self.use_openai else "sentence-transformers"
            }
        except Exception as e:
            return {"status": f"Error: {str(e)}", "document_count": 0}


class SentenceTransformerEmbeddings:
    """Fallback embedding class using sentence transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = self.model.encode(texts)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        embedding = self.model.encode([text])
        return embedding[0].tolist()
