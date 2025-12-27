import json
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config import settings
from src.utils.embeddings import get_embeddings


class VectorStoreManager:
    
    def __init__(
        self, 
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None
    ):
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name
        self.embeddings = get_embeddings()
        self._vectorstore: Optional[Chroma] = None
    
    def initialize(self) -> None:
        try:
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
                collection_metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Vector store loaded from {self.persist_directory}")
        except Exception as e:
            print(f"Initializing new vector store: {e}")
            self._vectorstore = None
    
    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            print("No documents to add")
            return
        
        print(f"🔮 Creating embeddings and storing {len(documents)} documents...")
        
        if self._vectorstore is None:
            self._vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name=self.collection_name,
                collection_metadata={"hnsw:space": "cosine"}
            )
        else:
            self._vectorstore.add_documents(documents)
        
        print(f"✅ Documents stored successfully")
    
    def clear(self) -> None:
        if self._vectorstore is not None:
            try:
                self._vectorstore.delete_collection()
                print("✅ Vector store cleared")
            except Exception as e:
                print(f"Error clearing vector store: {e}")
            finally:
                self._vectorstore = None
    
    def get_retriever(self, k: Optional[int] = None, search_type: Optional[str] = None):
        if self._vectorstore is None:
            self.initialize()
        
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized. Please add documents first.")
        
        k = k or settings.retrieval_k
        search_type = search_type or settings.retrieval_search_type
        
        return self._vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
    
    def similarity_search(self, query: str, k: Optional[int] = None) -> List[Document]:
        if self._vectorstore is None:
            self.initialize()
        
        if self._vectorstore is None:
            return []
        
        k = k or settings.retrieval_k
        return self._vectorstore.similarity_search(query, k=k)
    
    @property
    def is_initialized(self) -> bool:
        return self._vectorstore is not None
