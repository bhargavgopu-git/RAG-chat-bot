# AI-Powered RAG Chatbot

An intelligent chatbot that combines large language models with document retrieval for accurate, context-aware responses.

## Features

- **Document Upload & Processing**: Support for PDF, TXT, and DOCX files
- **Vector Embeddings**: Efficient document search using FAISS vector store
- **Multiple LLM Providers**: OpenAI GPT models with Hugging Face fallback
- **Real-time Chat**: Interactive web interface built with Streamlit
- **RAG Pipeline**: Retrieval-Augmented Generation for context-aware responses
- **Persistent Storage**: Save and load vector stores for multiple sessions

## Technologies Used

- **Python**: Core programming language
- **LangChain**: LLM framework and document processing
- **OpenAI API**: Primary LLM provider
- **FAISS**: Vector similarity search and clustering
- **Streamlit**: Web interface framework
- **Transformers**: Hugging Face models for fallback
- **Vector Embeddings**: Document representation and similarity search

## Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd RAG-chatbot
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   Create a `.env` file in the project root:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   HUGGINGFACE_API_TOKEN=your_huggingface_token_here  # Optional
   ```

## Usage

1. **Start the application**:

   ```bash
   streamlit run app.py
   ```

2. **Upload Documents**:

   - Use the sidebar to upload PDF, TXT, or DOCX files
   - Click "Process Documents" to add them to the knowledge base

3. **Chat with AI**:
   - Ask questions about your uploaded documents
   - Toggle RAG mode to use document context or general knowledge
   - View source documents for each response

## Project Structure

```
├── app.py                 # Main Streamlit application
├── rag_chatbot.py        # Core RAG chatbot logic
├── config.py             # Configuration settings
├── requirements.txt      # Python dependencies
├── utils/
│   ├── __init__.py
│   ├── document_processor.py    # Document loading and chunking
│   ├── vector_store.py         # FAISS vector store management
│   └── llm_manager.py          # LLM providers and fallback logic
└── vector_store/         # Persistent vector store (created automatically)
```

## Configuration

The application can be configured through environment variables:

- `OPENAI_API_KEY`: Required for OpenAI models
- `HUGGINGFACE_API_TOKEN`: Optional for Hugging Face models
- `MAX_TOKENS`: Maximum tokens per response (default: 1000)
- `TEMPERATURE`: Response creativity (default: 0.7)
- `CHUNK_SIZE`: Document chunk size (default: 1000)
- `CHUNK_OVERLAP`: Chunk overlap (default: 200)

## How It Works

1. **Document Processing**: Uploaded documents are split into chunks and converted to vector embeddings
2. **Vector Storage**: Embeddings are stored in a FAISS index for fast similarity search
3. **Query Processing**: User queries are embedded and matched against stored documents
4. **Context Retrieval**: Most relevant document chunks are retrieved as context
5. **Response Generation**: LLM generates responses using the retrieved context
6. **Fallback Mechanism**: If OpenAI fails, the system falls back to Hugging Face models

## API Keys Setup

### OpenAI API Key

1. Visit [OpenAI API](https://platform.openai.com/api-keys)
2. Create an account and generate an API key
3. Add to your `.env` file: `OPENAI_API_KEY=sk-...`

### Hugging Face Token (Optional)

1. Visit [Hugging Face](https://huggingface.co/settings/tokens)
2. Create a token with read permissions
3. Add to your `.env` file: `HUGGINGFACE_API_TOKEN=hf_...`

## Troubleshooting

**No API Key Error**: Make sure your `.env` file contains valid API keys

**Document Processing Failed**: Check file format and size (max 10MB)

**Model Connection Failed**: Verify API keys and internet connection

**Memory Issues**: Reduce chunk size or use smaller documents

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.



