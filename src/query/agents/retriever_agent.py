from typing import Dict, Any
from src.query.state import RAGState
from src.ingestion.vector_store import VectorStoreManager


def retriever_agent(state: RAGState, vector_store: VectorStoreManager) -> Dict[str, Any]:
    print("🔍 Retriever Agent: Fetching relevant documents...")
    
    question = state["question"]
    retrieval_count = state.get("retrieval_count", 0)
    
    try:
        documents = vector_store.similarity_search(question)
        
        print(f"   Retrieved {len(documents)} documents")
        
        return {
            "documents": documents,
            "retrieval_count": retrieval_count + 1,
            "error": None
        }
    
    except Exception as e:
        print(f"   ❌ Error retrieving documents: {e}")
        return {
            "documents": [],
            "retrieval_count": retrieval_count + 1,
            "error": f"Retrieval error: {str(e)}"
        }
