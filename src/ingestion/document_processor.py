import json
from typing import List, Optional
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document

from src.config import settings
from src.ingestion.base import ProcessedContent
from src.ingestion.text_handler import TextHandler
from src.ingestion.image_handler import ImageHandler
from src.ingestion.table_handler import TableHandler
from src.ingestion.vector_store import VectorStoreManager


class DocumentProcessor:
    
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self.vector_store = vector_store or VectorStoreManager()
        self.text_handler = TextHandler()
        self.image_handler = ImageHandler()
        self.table_handler = TableHandler()
    
    def process_document(self, file_path: str) -> None:
        print("🚀 Starting document ingestion pipeline")
        print("=" * 60)
        
        elements = self._partition_document(file_path)
        chunks = self._create_chunks(elements)
        processed_documents = self._process_chunks(chunks)
        self.vector_store.add_documents(processed_documents)
        
        print("=" * 60)
        print("🎉 Document ingestion completed successfully!")
    
    def _partition_document(self, file_path: str) -> List:
        print(f"📄 Partitioning document: {file_path}")
        
        elements = partition_pdf(
            filename=file_path,
            strategy=settings.unstructured_strategy,
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True
        )
        
        print(f"✅ Extracted {len(elements)} elements")
        
        element_types = {}
        for element in elements:
            elem_type = type(element).__name__
            element_types[elem_type] = element_types.get(elem_type, 0) + 1
        
        print(f"   Element breakdown: {element_types}")
        
        return elements
    
    def _create_chunks(self, elements: List) -> List:
        print("🔨 Creating smart chunks...")
        
        chunks = chunk_by_title(
            elements,
            max_characters=settings.chunk_max_characters,
            new_after_n_chars=settings.chunk_new_after_n_chars,
            combine_text_under_n_chars=settings.chunk_combine_under_n_chars
        )
        
        print(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def _process_chunks(self, chunks: List) -> List[Document]:
        print("🧠 Processing chunks with content handlers...")
        
        langchain_documents = []
        total_chunks = len(chunks)
        
        for i, chunk in enumerate(chunks):
            current_chunk = i + 1
            print(f"   Processing chunk {current_chunk}/{total_chunks}")
            
            processed_content = self._analyze_and_process_chunk(chunk)
            
            doc = Document(
                page_content=processed_content.text,
                metadata={
                    "chunk_id": current_chunk,
                    "content_type": processed_content.content_type,
                    "original_content": json.dumps({
                        "raw_text": processed_content.metadata.get('original_text', processed_content.text),
                        "tables_html": processed_content.tables,
                        "images_base64": processed_content.images
                    })
                }
            )
            
            langchain_documents.append(doc)
        
        print(f"✅ Processed {len(langchain_documents)} chunks")
        return langchain_documents
    
    def _analyze_and_process_chunk(self, chunk) -> ProcessedContent:
        orig_elements = []
        if hasattr(chunk, 'metadata') and hasattr(chunk.metadata, 'orig_elements'):
            orig_elements = chunk.metadata.orig_elements
        else:
            orig_elements = [chunk]
        
        has_images = any(type(el).__name__ == 'Image' for el in orig_elements)
        has_tables = any(type(el).__name__ == 'Table' for el in orig_elements)
        
        if has_images and has_tables:
            print(f"     → Mixed content (images + tables)")
            image_content = self.image_handler.process(orig_elements)
            table_content = self.table_handler.process(orig_elements)
            
            return ProcessedContent(
                text=f"{image_content.text}\n\n{table_content.text}",
                content_type='mixed',
                tables=table_content.tables,
                images=image_content.images,
                metadata={
                    'original_text': chunk.text,
                    'has_images': True,
                    'has_tables': True
                }
            )
        elif has_images:
            print(f"     → Image content detected")
            return self.image_handler.process(orig_elements)
        elif has_tables:
            print(f"     → Table content detected")
            return self.table_handler.process(orig_elements)
        else:
            print(f"     → Plain text content")
            return self.text_handler.process(orig_elements)
