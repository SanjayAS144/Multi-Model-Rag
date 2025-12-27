from typing import Dict, Any
from src.query.state import RAGState, ValidationResult
from src.utils.llm import get_llm


def validator_agent(state: RAGState) -> Dict[str, Any]:
    print("🔍 Validator Agent: Checking answer quality...")
    
    question = state["question"]
    answer = state.get("answer", "")
    documents = state.get("documents", [])
    generation_count = state.get("generation_count", 0)
    retrieval_count = state.get("retrieval_count", 0)
    
    from src.config import settings
    
    if not answer:
        print("   ⚠️  No answer to validate")
        return {
            "validation": ValidationResult(
                is_relevant=False,
                has_hallucination=False,
                is_complete=False,
                decision="regenerate",
                feedback="No answer was generated"
            )
        }
    
    try:
        llm = get_llm()
        
        prompt = _build_validation_prompt(question, answer, documents)
        
        structured_llm = llm.with_structured_output(ValidationResult)
        validation_result = structured_llm.invoke(prompt)
        
        print(f"   Relevance: {validation_result.is_relevant}")
        print(f"   Hallucination: {validation_result.has_hallucination}")
        print(f"   Complete: {validation_result.is_complete}")
        print(f"   Decision: {validation_result.decision}")
        
        if validation_result.decision == "regenerate":
            if generation_count >= settings.max_generation_retries:
                print(f"   ⚠️  Max generation retries ({settings.max_generation_retries}) reached")
                validation_result.decision = "approve"
                validation_result.feedback = "Accepting answer after maximum retry attempts"
        
        elif validation_result.decision == "retrieve":
            if retrieval_count >= settings.max_retrieval_retries:
                print(f"   ⚠️  Max retrieval retries ({settings.max_retrieval_retries}) reached")
                validation_result.decision = "approve"
                validation_result.feedback = "Accepting answer after maximum retrieval attempts"
        
        return {"validation": validation_result}
    
    except Exception as e:
        print(f"   ❌ Error during validation: {e}")
        return {
            "validation": ValidationResult(
                is_relevant=True,
                has_hallucination=False,
                is_complete=True,
                decision="approve",
                feedback=f"Validation error occurred: {str(e)}"
            )
        }


def _build_validation_prompt(question: str, answer: str, documents: list) -> str:
    context_parts = []
    for doc in documents:
        context_parts.append(doc.page_content)
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""You are a validator assessing the quality of an AI-generated answer.

QUESTION:
{question}

GENERATED ANSWER:
{answer}

AVAILABLE CONTEXT:
{context}

YOUR TASK:
Evaluate the answer on three criteria:

1. RELEVANCE: Does the answer address the question asked?
   - is_relevant: true if the answer addresses the question, false otherwise

2. HALLUCINATION: Does the answer contain information not supported by the context?
   - has_hallucination: true if the answer includes facts not in the context, false otherwise

3. COMPLETENESS: Is the answer complete and high quality?
   - is_complete: true if the answer is comprehensive and well-formed, false if it's vague or incomplete

4. DECISION: What should happen next?
   - "approve": Answer is good, proceed to user
   - "regenerate": Answer has issues (hallucination or poor quality), regenerate with same context
   - "retrieve": Answer is irrelevant or context insufficient, retrieve different documents

5. FEEDBACK: Specific feedback for improvement (required if decision is not "approve")

Be strict but fair in your evaluation. The answer must be grounded in the provided context.
"""
    
    return prompt
