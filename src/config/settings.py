import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    
    llm_provider: str = Field(default="ollama", env="LLM_PROVIDER")
    
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5:3b", env="OLLAMA_MODEL")
    ollama_embedding_model: str = Field(default="nomic-embed-text", env="OLLAMA_EMBEDDING_MODEL")
    
    google_api_key: Optional[str] = Field(default=None, env="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-1.5-flash", env="GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="models/text-embedding-004", 
        env="GEMINI_EMBEDDING_MODEL"
    )
    
    chroma_persist_dir: str = Field(default="./chroma_db", env="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(default="multimodal_rag", env="CHROMA_COLLECTION_NAME")
    
    chunk_max_characters: int = Field(default=3000, env="CHUNK_MAX_CHARACTERS")
    chunk_new_after_n_chars: int = Field(default=2400, env="CHUNK_NEW_AFTER_N_CHARS")
    chunk_combine_under_n_chars: int = Field(default=500, env="CHUNK_COMBINE_UNDER_N_CHARS")
    
    retrieval_k: int = Field(default=3, env="RETRIEVAL_K")
    retrieval_search_type: str = Field(default="similarity", env="RETRIEVAL_SEARCH_TYPE")
    
    llm_temperature: float = Field(default=0.0, env="LLM_TEMPERATURE")
    
    max_generation_retries: int = Field(default=2, env="MAX_GENERATION_RETRIES")
    max_retrieval_retries: int = Field(default=1, env="MAX_RETRIEVAL_RETRIES")
    
    unstructured_strategy: str = Field(default="hi_res", env="UNSTRUCTURED_STRATEGY")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
