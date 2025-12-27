from typing import Literal
from langgraph.graph import StateGraph, END

from src.query.state import RAGState
from src.query.agents.retriever_agent import retriever_agent
from src.query.agents.generator_agent import generator_agent
from src.query.agents.validator_agent import validator_agent
from src.query.agents.final_response_agent import final_response_agent
from src.ingestion.vector_store import VectorStoreManager


class RAGGraph:
    
    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(RAGState)
        
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("validate", self._validate_node)
        workflow.add_node("finalize", self._finalize_node)
        
        workflow.set_entry_point("retrieve")
        
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "validate")
        
        workflow.add_conditional_edges(
            "validate",
            self._route_after_validation,
            {
                "approve": "finalize",
                "regenerate": "generate",
                "retrieve": "retrieve",
            }
        )
        
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    def _retrieve_node(self, state: RAGState) -> RAGState:
        updates = retriever_agent(state, self.vector_store)
        return {**state, **updates}
    
    def _generate_node(self, state: RAGState) -> RAGState:
        updates = generator_agent(state)
        return {**state, **updates}
    
    def _validate_node(self, state: RAGState) -> RAGState:
        updates = validator_agent(state)
        return {**state, **updates}
    
    def _finalize_node(self, state: RAGState) -> RAGState:
        updates = final_response_agent(state)
        return {**state, **updates}
    
    def _route_after_validation(
        self, 
        state: RAGState
    ) -> Literal["approve", "regenerate", "retrieve"]:
        validation = state.get("validation")
        
        if validation is None:
            print("   ⚠️  No validation result, approving by default")
            return "approve"
        
        decision = validation.decision
        print(f"   🔀 Routing decision: {decision}")
        
        return decision
    
    def invoke(self, question: str, conversation_history: list = None) -> dict:
        print("\n" + "=" * 60)
        print(f"❓ Question: {question}")
        print("=" * 60)
        
        initial_state: RAGState = {
            "question": question,
            "documents": [],
            "answer": "",
            "validation": None,
            "messages": conversation_history or [],
            "generation_count": 0,
            "retrieval_count": 0,
            "final_response": "",
            "error": None
        }
        
        try:
            final_state = self.graph.invoke(initial_state)
            
            print("=" * 60)
            print("✅ Workflow completed successfully")
            print("=" * 60)
            
            return final_state
        
        except Exception as e:
            print(f"\n❌ Workflow error: {e}")
            print("=" * 60)
            
            return {
                **initial_state,
                "final_response": f"An error occurred: {str(e)}",
                "error": str(e)
            }
