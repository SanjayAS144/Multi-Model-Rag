import time
from typing import Optional, Union
from src.config import settings


def get_llm(
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    max_retries: int = 3,
):
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        
        return ChatOllama(
            model=model or settings.ollama_model,
            temperature=temperature if temperature is not None else settings.llm_temperature,
            base_url=settings.ollama_base_url,
        )
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        return ChatGoogleGenerativeAI(
            model=model or settings.gemini_model,
            temperature=temperature if temperature is not None else settings.llm_temperature,
            google_api_key=settings.google_api_key,
            max_retries=max_retries,
            timeout=60,
        )


def call_llm_with_retry(llm, messages, max_retries: int = 3, base_delay: float = 2):
    if settings.llm_provider == "gemini":
        base_delay = 40
    
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            error_msg = str(e)
            
            should_retry = (
                "429" in error_msg or 
                "quota" in error_msg.lower() or
                "connection" in error_msg.lower() or
                "timeout" in error_msg.lower()
            )
            
            if should_retry and attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                
                if "429" in error_msg and "retry in" in error_msg.lower():
                    try:
                        import re
                        match = re.search(r'retry in ([\d.]+)s', error_msg)
                        if match:
                            delay = float(match.group(1)) + 1
                    except:
                        pass
                
                print(f"⏳ Error encountered. Waiting {delay:.0f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(delay)
                continue
            
            raise
