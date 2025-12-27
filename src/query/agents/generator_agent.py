import json
from typing import Dict, Any
from langchain_core.messages import HumanMessage
from src.query.state import RAGState
from src.utils.llm import get_llm


def generator_agent(state: RAGState) -> Dict[str, Any]:
    print("✨ Generator Agent: Creating answer...")
    
    question = state["question"]
    documents = state.get("documents", [])
    messages = state.get("messages", [])
    generation_count = state.get("generation_count", 0)
    validation = state.get("validation")
    
    if not documents:
        print("   ⚠️  No documents available for generation")
        return {
            "answer": "I don't have any relevant information to answer this question.",
            "generation_count": generation_count + 1,
            "error": "No documents retrieved"
        }
    
    try:
        llm = get_llm()
        
        prompt_text = _build_prompt(question, documents, messages, validation)
        
        message_content = [{"type": "text", "text": prompt_text}]
        
        for doc in documents:
            if "original_content" in doc.metadata:
                try:
                    original_data = json.loads(doc.metadata["original_content"])
                    images = original_data.get("images_base64", [])
                    
                    for image_base64 in images:
                        message_content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                        })
                except json.JSONDecodeError:
                    pass
        
        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        
        answer = response.content.strip()
        print(f"   ✅ Generated answer ({len(answer)} chars)")
        
        return {
            "answer": answer,
            "generation_count": generation_count + 1,
            "error": None
        }
    
    except Exception as e:
        print(f"   ❌ Error generating answer: {e}")
        return {
            "answer": "I encountered an error while generating the answer.",
            "generation_count": generation_count + 1,
            "error": f"Generation error: {str(e)}"
        }


def _build_prompt(question: str, documents: list, messages: list, validation) -> str:
    prompt = "You are a helpful AI assistant answering questions based on provided documents.\n\n"
    
    if messages:
        prompt += "CONVERSATION HISTORY:\n"
        for msg in messages[-4:]:
            role = "User" if hasattr(msg, 'type') and msg.type == "human" else "Assistant"
            prompt += f"{role}: {msg.content}\n"
        prompt += "\n"
    
    if validation and hasattr(validation, 'feedback'):
        prompt += f"FEEDBACK ON PREVIOUS ATTEMPT:\n{validation.feedback}\n\n"
        prompt += "Please improve your answer based on this feedback.\n\n"
    
    prompt += "CONTEXT FROM DOCUMENTS:\n\n"
    for i, doc in enumerate(documents, 1):
        prompt += f"--- Document {i} ---\n"
        prompt += f"{doc.page_content}\n"
        
        if "original_content" in doc.metadata:
            try:
                original_data = json.loads(doc.metadata["original_content"])
                
                raw_text = original_data.get("raw_text", "")
                if raw_text and raw_text != doc.page_content:
                    prompt += f"\nOriginal Text:\n{raw_text}\n"
                
                tables = original_data.get("tables_html", [])
                if tables:
                    prompt += "\nTables:\n"
                    for j, table in enumerate(tables, 1):
                        prompt += f"Table {j}:\n{table}\n\n"
            
            except json.JSONDecodeError:
                pass
        
        prompt += "\n"
    
    prompt += f"""
QUESTION: {question}

INSTRUCTIONS:
1. Answer the question comprehensively using the provided documents
2. Include specific details, numbers, and facts from the context
3. Reference tables and images when relevant
4. If the documents don't contain sufficient information, clearly state this
5. Be accurate and don't make up information not present in the context
6. Provide a clear, well-structured answer

ANSWER:"""
    
    return prompt
