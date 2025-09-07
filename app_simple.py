"""
Simplified Streamlit Web Interface for AI-Powered RAG Chatbot (OpenAI only)
"""
import streamlit as st
import os
from datetime import datetime
from typing import List, Optional, Tuple
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
import docx
import tempfile
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI-Powered RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

class SimpleRAGChatbot:
    def __init__(self):
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.embeddings = None
        self.llm = None
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        if self.openai_api_key:
            try:
                self.embeddings = OpenAIEmbeddings(openai_api_key=self.openai_api_key)
                self.llm = ChatOpenAI(
                    openai_api_key=self.openai_api_key,
                    model_name="gpt-3.5-turbo",
                    temperature=0.7
                )
            except Exception as e:
                st.error(f"Failed to initialize OpenAI: {str(e)}")
    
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
                doc = docx.Document(file_path)
                content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                documents = [Document(page_content=content, metadata={"source": file_path})]
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
            
            return documents
        except Exception as e:
            st.error(f"Error loading document: {str(e)}")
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
        if not uploaded_files or not self.embeddings:
            return False
        
        all_documents = []
        
        for uploaded_file in uploaded_files:
            documents = self.process_uploaded_file(uploaded_file)
            if documents:
                chunks = self.text_splitter.split_documents(documents)
                all_documents.extend(chunks)
        
        if all_documents:
            try:
                if self.vector_store is None:
                    self.vector_store = FAISS.from_documents(
                        documents=all_documents,
                        embedding=self.embeddings
                    )
                else:
                    self.vector_store.add_documents(all_documents)
                
                st.success(f"Successfully processed {len(all_documents)} document chunks!")
                return True
            except Exception as e:
                st.error(f"Error creating vector store: {str(e)}")
                return False
        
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
                "response": "OpenAI API is not configured. Please set OPENAI_API_KEY in your environment.",
                "sources": [],
                "has_context": False
            }
        
        try:
            if use_rag:
                context, source_metadata = self.get_relevant_context(user_query)
                
                if context:
                    prompt = f"""Context: {context}

Question: {user_query}

Answer based on the provided context. If the context doesn't contain relevant information, say so clearly."""
                    
                    messages = [
                        SystemMessage(content="You are a helpful AI assistant that answers questions based on provided context."),
                        HumanMessage(content=prompt)
                    ]
                    
                    response = self.llm.invoke(messages)
                    
                    return {
                        "response": response.content,
                        "sources": source_metadata,
                        "has_context": True
                    }
                else:
                    messages = [
                        SystemMessage(content="You are a helpful AI assistant."),
                        HumanMessage(content=user_query + "\n\nNote: No relevant documents were found in the knowledge base.")
                    ]
                    
                    response = self.llm.invoke(messages)
                    
                    return {
                        "response": response.content,
                        "sources": [],
                        "has_context": False
                    }
            else:
                messages = [
                    SystemMessage(content="You are a helpful AI assistant."),
                    HumanMessage(content=user_query)
                ]
                
                response = self.llm.invoke(messages)
                
                return {
                    "response": response.content,
                    "sources": [],
                    "has_context": False
                }
        
        except Exception as e:
            error_message = str(e)
            if "insufficient_quota" in error_message or "quota" in error_message.lower():
                return {
                    "response": "⚠️ OpenAI API quota exceeded. Please check your billing details at https://platform.openai.com/settings/organization/billing or add credits to your account.",
                    "sources": [],
                    "has_context": False
                }
            else:
                return {
                    "response": f"Error generating response: {error_message}",
                    "sources": [],
                    "has_context": False
                }

# Initialize session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = SimpleRAGChatbot()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_files_history" not in st.session_state:
    st.session_state.uploaded_files_history = []

def main():
    st.title("🤖 AI-Powered RAG Chatbot")
    st.markdown("*Intelligent chatbot with document retrieval capabilities*")
    
    # Check API key
    if not st.session_state.chatbot.openai_api_key:
        st.error("⚠️ OpenAI API key not found!")
        st.info("Please create a `.env` file with: `OPENAI_API_KEY=your_api_key_here`")
        st.info("Get your API key from: https://platform.openai.com/api-keys")
        return
    
    # Sidebar for configuration and file upload
    with st.sidebar:
        st.header("📁 Document Management")
        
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
            with st.spinner("Thinking..."):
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
        <p>AI-Powered RAG Chatbot | Built with Streamlit, LangChain & OpenAI</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()



