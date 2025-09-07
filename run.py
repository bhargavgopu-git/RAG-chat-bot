"""
Simple runner script for the RAG Chatbot
"""
import os
import sys
import subprocess

def check_requirements():
    """Check if all requirements are installed"""
    try:
        import streamlit
        import langchain
        import openai
        import faiss
        import transformers
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def check_env_file():
    """Check if .env file exists and has required variables"""
    if not os.path.exists('.env'):
        print("Warning: .env file not found")
        print("Please create a .env file with your OpenAI API key:")
        print("OPENAI_API_KEY=your_api_key_here")
        return False
    return True

def main():
    print("🤖 AI-Powered RAG Chatbot")
    print("=" * 40)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Check environment
    check_env_file()
    
    # Run Streamlit app
    try:
        print("Starting Streamlit application...")
        subprocess.run(["streamlit", "run", "app.py"], check=True)
    except subprocess.CalledProcessError:
        print("Error: Failed to start Streamlit application")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except FileNotFoundError:
        print("Error: Streamlit not found. Please install requirements:")
        print("pip install -r requirements.txt")
        sys.exit(1)

if __name__ == "__main__":
    main()



