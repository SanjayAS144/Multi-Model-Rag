from typing import List, Any
from src.ingestion.base import ContentHandler, ProcessedContent


class TextHandler(ContentHandler):
    
    def can_handle(self, element) -> bool:
        element_type = type(element).__name__
        return element_type in ['Text', 'NarrativeText', 'Title', 'ListItem']
    
    def process(self, elements: List[Any]) -> ProcessedContent:
        text_parts = []
        for element in elements:
            if hasattr(element, 'text'):
                text_parts.append(element.text)
        
        combined_text = "\n".join(text_parts)
        
        return ProcessedContent(
            text=combined_text,
            content_type='text',
            tables=[],
            images=[],
            metadata={'element_count': len(elements)}
        )
