from typing import List, Any
from src.ingestion.base import ContentHandler, ProcessedContent
from src.utils.llm import get_llm, call_llm_with_retry


class TableHandler(ContentHandler):
    
    def __init__(self):
        self.llm = get_llm()
    
    def can_handle(self, element) -> bool:
        return type(element).__name__ == 'Table'
    
    def process(self, elements: List[Any]) -> ProcessedContent:
        text_parts = []
        tables = []
        
        for element in elements:
            element_type = type(element).__name__
            if element_type == 'Table':
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                tables.append(table_html)
            else:
                if hasattr(element, 'text'):
                    text_parts.append(element.text)
        
        combined_text = "\n".join(text_parts)
        
        if tables:
            try:
                enhanced_text = self._create_ai_summary(combined_text, tables)
            except Exception as e:
                print(f"Warning: AI summarization failed: {e}")
                enhanced_text = combined_text + f"\n[Contains {len(tables)} table(s)]"
        else:
            enhanced_text = combined_text
        
        return ProcessedContent(
            text=enhanced_text,
            content_type='table' if tables else 'text',
            tables=tables,
            images=[],
            metadata={
                'table_count': len(tables),
                'original_text': combined_text
            }
        )
    
    def _create_ai_summary(self, text: str, tables: List[str]) -> str:
        prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:

TEXT CONTENT:
{text}

TABLES:
"""
        
        for i, table in enumerate(tables):
            prompt_text += f"\nTable {i+1}:\n{table}\n"
        
        prompt_text += """

YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Data patterns and insights from the tables
4. Column names and what kind of information is stored
5. Questions this content could answer
6. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""
        
        response = call_llm_with_retry(self.llm, prompt_text)
        return response.content
