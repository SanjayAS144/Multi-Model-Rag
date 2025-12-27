from typing import Dict, Any
from langchain_core.messages import HumanMessage, AIMessage
from src.query.state import RAGState


def final_response_agent(state: RAGState) -> Dict[str, Any]:
    print("✅ Final Response Agent: Preparing response...")
    
    answer = state.get("answer", "")
    question = state["question"]
    messages = state.get("messages", [])
    error = state.get("error")
    
    if error and not answer:
        final_answer = "I apologize, but I encountered an error while processing your question. Please try again."
    elif not answer:
        final_answer = "I don't have enough information to answer this question based on the available documents."
    else:
        final_answer = answer
    
    updated_messages = messages.copy()
    updated_messages.append(HumanMessage(content=question))
    updated_messages.append(AIMessage(content=final_answer))
    
    print(f"   📝 Response ready ({len(final_answer)} chars)")
    
    return {
        "final_response": final_answer,
        "messages": updated_messages
    }
