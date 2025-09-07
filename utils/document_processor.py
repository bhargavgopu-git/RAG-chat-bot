"""
Document processing utilities for the RAG chatbot
"""
import os
import tempfile
from typing import List, Union
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import docx

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def load_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load and parse documents based on file type"""
        try:
            if file_type == "pdf":
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            elif file_type == "txt":
                loader = TextLoader(file_path, encoding='utf-8')
                documents = loader.load()
            elif file_type == "docx":
                documents = self._load_docx(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            return documents
        except Exception as e:
            st.error(f"Error loading document: {str(e)}")
            return []
    
    def _load_docx(self, file_path: str) -> List[Document]:
        """Load DOCX files"""
        try:
            doc = docx.Document(file_path)
            content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return [Document(page_content=content, metadata={"source": file_path})]
        except Exception as e:
            raise Exception(f"Error reading DOCX file: {str(e)}")
    
    def process_uploaded_file(self, uploaded_file) -> List[Document]:
        """Process uploaded file from Streamlit"""
        if uploaded_file is None:
            return []
        
        # Get file extension
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            # Load document
            documents = self.load_document(tmp_file_path, file_extension)
            
            # Add filename to metadata
            for doc in documents:
                doc.metadata["filename"] = uploaded_file.name
            
            return documents
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        if not documents:
            return []
        
        try:
            chunks = self.text_splitter.split_documents(documents)
            return chunks
        except Exception as e:
            st.error(f"Error splitting documents: {str(e)}")
            return []
    
    def process_text(self, text: str, metadata: dict = None) -> List[Document]:
        """Process raw text into document chunks"""
        if not text.strip():
            return []
        
        if metadata is None:
            metadata = {"source": "direct_input"}
        
        document = Document(page_content=text, metadata=metadata)
        return self.split_documents([document])
