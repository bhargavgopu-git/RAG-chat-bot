"""
LLM Manager with multiple providers and fallback mechanisms
"""
import streamlit as st
from typing import Optional, List
from langchain_openai import ChatOpenAI, OpenAI
from langchain_community.llms import HuggingFacePipeline
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
from config import Config

class LLMManager:
    def __init__(self):
        self.config = Config()
        self.primary_llm = None
        self.fallback_llm = None
        self.huggingface_llm = None
        self._initialize_llms()
    
    def _initialize_llms(self):
        """Initialize available LLM providers"""
        # Initialize OpenAI models
        if self.config.OPENAI_API_KEY:
            try:
                self.primary_llm = ChatOpenAI(
                    openai_api_key=self.config.OPENAI_API_KEY,
                    model_name=self.config.DEFAULT_LLM_MODEL,
                    temperature=self.config.TEMPERATURE,
                    max_tokens=self.config.MAX_TOKENS
                )
                
                self.fallback_llm = OpenAI(
                    openai_api_key=self.config.OPENAI_API_KEY,
                    model_name=self.config.FALLBACK_LLM_MODEL,
                    temperature=self.config.TEMPERATURE,
                    max_tokens=self.config.MAX_TOKENS
                )
            except Exception as e:
                st.warning(f"Failed to initialize OpenAI models: {str(e)}")
        
        # Initialize Hugging Face model as additional fallback
        self._initialize_huggingface_llm()
    
    def _initialize_huggingface_llm(self):
        """Initialize Hugging Face model for local inference"""
        try:
            # Use a smaller model for better performance
            model_name = "microsoft/DialoGPT-medium"
            
            # Check if CUDA is available
            device = 0 if torch.cuda.is_available() else -1
            
            # Create pipeline
            hf_pipeline = pipeline(
                "text-generation",
                model=model_name,
                device=device,
                max_length=512,
                do_sample=True,
                temperature=0.7,
                pad_token_id=50256
            )
            
            self.huggingface_llm = HuggingFacePipeline(pipeline=hf_pipeline)
            
        except Exception as e:
            st.warning(f"Failed to initialize Hugging Face model: {str(e)}")
            self.huggingface_llm = None
    
    def generate_response(self, prompt: str, context: str = "", use_context: bool = True) -> str:
        """Generate response using available LLM with fallback"""
        
        # Prepare the full prompt
        if use_context and context:
            full_prompt = f"""Context: {context}

Question: {prompt}

Answer based on the provided context. If the context doesn't contain relevant information, say so clearly."""
        else:
            full_prompt = prompt
        
        # Try primary LLM (OpenAI ChatGPT)
        if self.primary_llm:
            try:
                response = self._call_chat_model(full_prompt)
                if response:
                    return response
            except Exception as e:
                st.warning(f"Primary LLM failed: {str(e)}")
        
        # Try fallback LLM (OpenAI Davinci)
        if self.fallback_llm:
            try:
                response = self.fallback_llm.invoke(full_prompt)
                if response:
                    return response.strip()
            except Exception as e:
                st.warning(f"Fallback LLM failed: {str(e)}")
        
        # Try Hugging Face model
        if self.huggingface_llm:
            try:
                response = self.huggingface_llm.invoke(full_prompt)
                if response:
                    return response.strip()
            except Exception as e:
                st.warning(f"Hugging Face LLM failed: {str(e)}")
        
        # If all models fail, provide a basic response
        if use_context and context:
            return f"Based on the provided documents: {context[:500]}... I can see information related to your query, but I'm unable to generate a complete response due to API limitations."
        else:
            return "I apologize, but I'm currently unable to generate a response. Please check your API configuration or try again later."
    
    def _call_chat_model(self, prompt: str) -> Optional[str]:
        """Call ChatOpenAI model with proper message format"""
        try:
            messages = [
                SystemMessage(content="You are a helpful AI assistant that answers questions based on provided context."),
                HumanMessage(content=prompt)
            ]
            
            response = self.primary_llm.invoke(messages)
            return response.content
        except Exception as e:
            raise e
    
    def get_available_models(self) -> List[str]:
        """Get list of available models"""
        models = []
        
        if self.primary_llm:
            models.append(f"OpenAI {self.config.DEFAULT_LLM_MODEL}")
        
        if self.fallback_llm:
            models.append(f"OpenAI {self.config.FALLBACK_LLM_MODEL}")
        
        if self.huggingface_llm:
            models.append("Hugging Face DialoGPT")
        
        return models if models else ["No models available"]
    
    def test_connection(self) -> dict:
        """Test connection to available LLM providers"""
        results = {}
        
        # Test OpenAI
        if self.config.OPENAI_API_KEY:
            try:
                test_messages = [HumanMessage(content="Hello")]
                test_response = self.primary_llm.invoke(test_messages) if self.primary_llm else None
                results["OpenAI"] = "✅ Connected" if test_response else "❌ Failed"
            except Exception as e:
                results["OpenAI"] = f"❌ Error: {str(e)[:50]}..."
        else:
            results["OpenAI"] = "⚠️ No API key provided"
        
        # Test Hugging Face
        if self.huggingface_llm:
            try:
                test_response = self.huggingface_llm.invoke("Hello")
                results["Hugging Face"] = "✅ Connected" if test_response else "❌ Failed"
            except Exception as e:
                results["Hugging Face"] = f"❌ Error: {str(e)[:50]}..."
        else:
            results["Hugging Face"] = "❌ Not initialized"
        
        return results
