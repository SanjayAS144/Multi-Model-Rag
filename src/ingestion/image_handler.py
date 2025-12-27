from typing import List, Any
from langchain_core.messages import HumanMessage
from src.ingestion.base import ContentHandler, ProcessedContent
from src.utils.llm import get_llm, call_llm_with_retry


class ImageHandler(ContentHandler):
    
    def __init__(self):
        self.llm = get_llm()
    
    def can_handle(self, element) -> bool:
        return type(element).__name__ == 'Image'
    
    def process(self, elements: List[Any]) -> ProcessedContent:
        text_parts = []
        images = []
        
        for element in elements:
            element_type = type(element).__name__
            if element_type == 'Image':
                if hasattr(element, 'metadata') and hasattr(element.metadata, 'image_base64'):
                    images.append(element.metadata.image_base64)
            else:
                if hasattr(element, 'text'):
                    text_parts.append(element.text)
        
        combined_text = "\n".join(text_parts)
        
        if images:
            try:
                enhanced_text = self._create_ai_summary(combined_text, images)
            except Exception as e:
                print(f"Warning: AI summarization failed: {e}")
                enhanced_text = combined_text + f"\n[Contains {len(images)} image(s)]"
        else:
            enhanced_text = combined_text
        
        return ProcessedContent(
            text=enhanced_text,
            content_type='image' if images else 'text',
            tables=[],
            images=images,
            metadata={
                'image_count': len(images),
                'original_text': combined_text
            }
        )
    
    def _create_ai_summary(self, text: str, images: List[str]) -> str:
        from src.config import settings
        
        if settings.llm_provider == "ollama":
            prompt_text = f"""You are creating a searchable description for document content retrieval.

TEXT CONTENT:
{text}

NOTE: This section contains {len(images)} image(s) that cannot be directly analyzed.

YOUR TASK:
Generate a comprehensive, searchable description based on the text that covers:
1. Key facts, numbers, and data points from the text
2. Main topics and concepts discussed
3. Context clues about what the images might show based on surrounding text
4. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""
            
            response = call_llm_with_retry(self.llm, prompt_text)
            result = response.content + f"\n\n[Note: This section includes {len(images)} image(s)]"
            return result
        else:
            prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:

TEXT CONTENT:
{text}

YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from the text
2. Main topics and concepts discussed
3. Visual content analysis (charts, diagrams, patterns, figures in the images)
4. Describe what the images show and how they relate to the text
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""
            
            message_content = [{"type": "text", "text": prompt_text}]
            
            for image_base64 in images:
                message_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                })
            
            message = HumanMessage(content=message_content)
            response = call_llm_with_retry(self.llm, [message])
            
            return response.content
