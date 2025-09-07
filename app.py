"""
Streamlit Web Interface for AI-Powered RAG Chatbot
"""
import streamlit as st
import os
from datetime import datetime
from rag_chatbot import RAGChatbot
from config import Config

# Page configuration
st.set_page_config(
    page_title=Config.PAGE_TITLE,
    page_icon=Config.PAGE_ICON,
    layout="wide"
)

# Initialize session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = RAGChatbot()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_files_history" not in st.session_state:
    st.session_state.uploaded_files_history = []

def main():
    st.title("🤖 AI-Powered RAG Chatbot")
    st.markdown("*Intelligent chatbot with document retrieval capabilities*")
    
    # Sidebar for configuration and file upload
    with st.sidebar:
        st.header("📁 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=Config.ALLOWED_EXTENSIONS,
            accept_multiple_files=True,
            help=f"Supported formats: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )
        
        if uploaded_files:
            if st.button("📤 Process Documents"):
                with st.spinner("Processing documents..."):
                    success = st.session_state.chatbot.process_documents(uploaded_files)
                    if success:
                        st.success(f"Successfully processed {len(uploaded_files)} document(s)!")
                        # Add to history
                        for file in uploaded_files:
                            if file.name not in [f["name"] for f in st.session_state.uploaded_files_history]:
                                st.session_state.uploaded_files_history.append({
                                    "name": file.name,
                                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                })
                    else:
                        st.error("Failed to process documents. Please try again.")
        
        # Display uploaded files history
        if st.session_state.uploaded_files_history:
            st.subheader("📚 Uploaded Documents")
            for file_info in st.session_state.uploaded_files_history:
                st.text(f"📄 {file_info['name']}")
                st.caption(f"Uploaded: {file_info['timestamp']}")
        
        st.divider()
        
        # System status
        st.header("⚙️ System Status")
        if st.button("🔄 Refresh Status"):
            status = st.session_state.chatbot.get_system_status()
            
            # Vector store status
            st.subheader("Vector Store")
            st.text(f"Status: {status['vector_store']['status']}")
            st.text(f"Documents: {status['vector_store']['document_count']}")
            
            # Model status
            st.subheader("LLM Models")
            for model, status_text in status['model_connections'].items():
                st.text(f"{model}: {status_text}")
        
        st.divider()
        
        # Chat settings
        st.header("💬 Chat Settings")
        use_rag = st.checkbox("Use RAG (Document Retrieval)", value=True)
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        if st.button("🔥 Clear Vector Store"):
            if st.session_state.chatbot.clear_vector_store():
                st.session_state.uploaded_files_history = []
                st.success("Vector store cleared!")
            else:
                st.error("Failed to clear vector store")
    
    # Main chat interface
    st.header("💬 Chat Interface")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for i, message in enumerate(st.session_state.chat_history):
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
        <p>AI-Powered RAG Chatbot | Built with Streamlit, LangChain, OpenAI & FAISS</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    # Check for API keys
    config = Config()
    if not config.OPENAI_API_KEY:
        st.error("⚠️ OpenAI API key not found! Please set OPENAI_API_KEY in your environment variables.")
        st.info("Create a .env file with: OPENAI_API_KEY=your_api_key_here")
    else:
        main()



