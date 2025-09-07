"""
Streamlit Web Interface for AI-Powered RAG Chatbot using Groq API
"""
import streamlit as st
import os
from datetime import datetime
from typing import List, Optional, Tuple
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
import docx
import tempfile
from dotenv import load_dotenv
import requests
import json

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI-Powered RAG Chatbot (Groq)",
    page_icon="⚡",
    layout="wide"
)

class GroqEmbeddings:
    """Free embeddings using sentence transformers"""
    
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
    
    def __call__(self, text: str) -> List[float]:
        """Make the class callable for FAISS compatibility"""
        return self.embed_query(text)

class GroqLLM:
    """Groq API integration"""
    
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        self.api_key = api_key
        self.model = model
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def invoke(self, messages) -> str:
        """Generate response using Groq API"""
        try:
            # Handle different input formats
            if isinstance(messages, str):
                formatted_messages = [{"role": "user", "content": messages}]
            elif isinstance(messages, list):
                formatted_messages = []
                for msg in messages:
                    if hasattr(msg, 'content') and hasattr(msg, 'type'):
                        # LangChain message format
                        role = "system" if msg.type == "system" else "user"
                        formatted_messages.append({"role": role, "content": msg.content})
                    elif isinstance(msg, dict):
                        formatted_messages.append(msg)
                    else:
                        formatted_messages.append({"role": "user", "content": str(msg)})
            else:
                formatted_messages = [{"role": "user", "content": str(messages)}]
            
            payload = {
                "model": self.model,
                "messages": formatted_messages,
                "max_tokens": int(os.getenv("MAX_TOKENS", 1000)),
                "temperature": float(os.getenv("TEMPERATURE", 0.7)),
                "stream": False
            }
            
            response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                error_msg = response.json().get("error", {}).get("message", f"HTTP {response.status_code}")
                return f"⚠️ Groq API Error: {error_msg}"
                
        except Exception as e:
            return f"⚠️ Error: {str(e)}"

class GroqRAGChatbot:
    def __init__(self):
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.embeddings = None
        self.llm = None
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", 1000)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200)),
            length_function=len,
        )
        
        if self.groq_api_key:
            try:
                self.embeddings = GroqEmbeddings()
                self.llm = GroqLLM(self.groq_api_key)
                st.success("✅ Groq API connected successfully!")
            except Exception as e:
                st.error(f"Failed to initialize Groq: {str(e)}")
        else:
            st.error("⚠️ GROQ_API_KEY not found in environment variables!")
    
    def load_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load and parse documents based on file type"""
        try:
            if file_type == "pdf":
                loader = PyPDFLoader(file_path)
                documents = loader.load()
                st.info(f"PDF loaded: {len(documents)} pages")
                # Check if content was extracted
                total_content = sum(len(doc.page_content.strip()) for doc in documents)
                st.info(f"Total content length: {total_content} characters")
                
            elif file_type == "txt":
                loader = TextLoader(file_path, encoding='utf-8')
                documents = loader.load()
                st.info(f"TXT loaded: {len(documents)} documents")
                
            elif file_type == "docx":
                doc = docx.Document(file_path)
                content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                st.info(f"DOCX content length: {len(content)} characters")
                documents = [Document(page_content=content, metadata={"source": file_path})]
                
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            # Filter out empty documents
            non_empty_docs = [doc for doc in documents if doc.page_content.strip()]
            if len(non_empty_docs) != len(documents):
                st.warning(f"Filtered out {len(documents) - len(non_empty_docs)} empty pages/sections")
            
            return non_empty_docs
            
        except Exception as e:
            st.error(f"Error loading document: {str(e)}")
            import traceback
            st.error(f"Full error: {traceback.format_exc()}")
            return []
    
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
    
    def process_documents(self, uploaded_files) -> bool:
        """Process uploaded documents and create vector store"""
        if not uploaded_files:
            st.error("No files uploaded")
            return False
        
        if not self.embeddings:
            st.error("Embeddings not initialized")
            return False
        
        all_documents = []
        
        for uploaded_file in uploaded_files:
            st.info(f"Processing file: {uploaded_file.name}")
            documents = self.process_uploaded_file(uploaded_file)
            
            if documents:
                st.info(f"Loaded {len(documents)} documents from {uploaded_file.name}")
                chunks = self.text_splitter.split_documents(documents)
                st.info(f"Split into {len(chunks)} chunks")
                all_documents.extend(chunks)
            else:
                st.warning(f"No content extracted from {uploaded_file.name}")
        
        if all_documents:
            try:
                st.info(f"Creating vector store with {len(all_documents)} total chunks...")
                
                if self.vector_store is None:
                    self.vector_store = FAISS.from_documents(
                        documents=all_documents,
                        embedding=self.embeddings
                    )
                else:
                    self.vector_store.add_documents(all_documents)
                
                st.success(f"✅ Successfully processed {len(all_documents)} document chunks!")
                
                # Test the vector store
                test_query = "test"
                test_results = self.vector_store.similarity_search(test_query, k=1)
                st.info(f"Vector store test: Found {len(test_results)} results")
                
                return True
            except Exception as e:
                st.error(f"❌ Error creating vector store: {str(e)}")
                import traceback
                st.error(f"Full error: {traceback.format_exc()}")
                return False
        else:
            st.error("❌ No documents were successfully processed")
            return False
    
    def get_relevant_context(self, query: str, k: int = 4) -> Tuple[str, List[dict]]:
        """Retrieve relevant context for the query"""
        if self.vector_store is None:
            return "", []
        
        try:
            docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
            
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
        except Exception as e:
            st.error(f"Error during similarity search: {str(e)}")
            return "", []
    
    def generate_response(self, user_query: str, use_rag: bool = True) -> dict:
        """Generate response using RAG or direct LLM"""
        if not self.llm:
            return {
                "response": "Groq API is not configured. Please set GROQ_API_KEY in your environment.",
                "sources": [],
                "has_context": False
            }
        
        try:
            if use_rag:
                context, source_metadata = self.get_relevant_context(user_query)
                
                if context:
                    messages = [
                        {"role": "system", "content": "You are a helpful AI assistant that answers questions based on provided context. Be concise and accurate."},
                        {"role": "user", "content": f"""Context: {context}

Question: {user_query}

Answer based on the provided context. If the context doesn't contain relevant information, say so clearly."""}
                    ]
                    
                    response = self.llm.invoke(messages)
                    
                    return {
                        "response": response,
                        "sources": source_metadata,
                        "has_context": True
                    }
                else:
                    messages = [
                        {"role": "system", "content": "You are a helpful AI assistant."},
                        {"role": "user", "content": user_query + "\n\nNote: No relevant documents were found in the knowledge base."}
                    ]
                    
                    response = self.llm.invoke(messages)
                    
                    return {
                        "response": response,
                        "sources": [],
                        "has_context": False
                    }
            else:
                messages = [
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": user_query}
                ]
                
                response = self.llm.invoke(messages)
                
                return {
                    "response": response,
                    "sources": [],
                    "has_context": False
                }
        
        except Exception as e:
            return {
                "response": f"Error generating response: {str(e)}",
                "sources": [],
                "has_context": False
            }

# Initialize session state
if "chatbot" not in st.session_state:
    with st.spinner("Loading AI models..."):
        st.session_state.chatbot = GroqRAGChatbot()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_files_history" not in st.session_state:
    st.session_state.uploaded_files_history = []

def main():
    st.title("⚡ AI-Powered RAG Chatbot (Groq)")
    st.markdown("*Lightning-fast AI responses with document retrieval*")
    
    # Check API key
    if not st.session_state.chatbot.groq_api_key:
        st.error("⚠️ Groq API key not found!")
        st.info("Please create a `.env` file with: `GROQ_API_KEY=your_groq_api_key_here`")
        st.info("Get your API key from: https://console.groq.com/keys")
        return
    
    # Sidebar for configuration and file upload
    with st.sidebar:
        st.header("📁 Document Management")
        
        # API Status
        with st.expander("⚡ Groq API Status"):
            st.success("✅ Groq API Connected")
            
            # Model selection
            model_options = {
                "llama-3.1-8b-instant": "Llama 3.1 8B (Fast & Efficient)",
                "llama-3.1-70b-versatile": "Llama 3.1 70B (Most Capable)",
                "mixtral-8x7b-32768": "Mixtral 8x7B (Good Balance)",
                "gemma2-9b-it": "Gemma 2 9B (Google)"
            }
            
            selected_model = st.selectbox(
                "Select Model:",
                options=list(model_options.keys()),
                format_func=lambda x: model_options[x],
                index=0
            )
            
            # Update model if changed
            if st.session_state.chatbot.llm and st.session_state.chatbot.llm.model != selected_model:
                st.session_state.chatbot.llm.model = selected_model
                st.success(f"✅ Model updated to {model_options[selected_model]}")
            
            st.info(f"Current: {model_options.get(selected_model, selected_model)}")
            st.info("Speed: Ultra-fast inference")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX"
        )
        
        if uploaded_files:
            if st.button("📤 Process Documents"):
                with st.spinner("Processing documents..."):
                    success = st.session_state.chatbot.process_documents(uploaded_files)
                    if success:
                        # Add to history
                        for file in uploaded_files:
                            if file.name not in [f["name"] for f in st.session_state.uploaded_files_history]:
                                st.session_state.uploaded_files_history.append({
                                    "name": file.name,
                                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                })
        
        # Display uploaded files history
        if st.session_state.uploaded_files_history:
            st.subheader("📚 Uploaded Documents")
            for file_info in st.session_state.uploaded_files_history:
                st.text(f"📄 {file_info['name']}")
                st.caption(f"Uploaded: {file_info['timestamp']}")
        
        st.divider()
        
        # Chat settings
        st.header("💬 Chat Settings")
        use_rag = st.checkbox("Use RAG (Document Retrieval)", value=True)
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        if st.button("🔥 Clear Knowledge Base"):
            st.session_state.chatbot.vector_store = None
            st.session_state.uploaded_files_history = []
            st.success("Knowledge base cleared!")
    
    # Main chat interface
    st.header("💬 Chat Interface")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.write(message["content"])
            else:
                with st.chat_message("assistant"):
                    st.write(message["content"])
                    
                    # Show sources if available
                    if message.get("sources"):
                        with st.expander("📚 Sources"):
                            for j, source in enumerate(message["sources"]):
                                st.write(f"**Source {j+1}:** {source['source']}")
                                st.write(f"*Similarity: {source['similarity_score']:.3f}*")
                                st.write(f"Preview: {source['content_preview']}")
                                st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your documents..."):
        # Add user message to chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("⚡ Generating response..."):
                response_data = st.session_state.chatbot.generate_response(prompt, use_rag=use_rag)
                
                st.write(response_data["response"])
                
                # Add assistant message to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response_data["response"],
                    "sources": response_data.get("sources", [])
                })
                
                # Show sources if available
                if response_data.get("sources"):
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(response_data["sources"]):
                            st.write(f"**Source {i+1}:** {source['source']}")
                            st.write(f"*Similarity: {source['similarity_score']:.3f}*")
                            st.write(f"Preview: {source['content_preview']}")
                            st.divider()
                
                # Show context status
                if use_rag:
                    if response_data["has_context"]:
                        st.success("✅ Response generated using document context")
                    else:
                        st.warning("⚠️ No relevant documents found - using general knowledge")
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>⚡ AI-Powered RAG Chatbot | Powered by Groq's Lightning-Fast Inference</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
