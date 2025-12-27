from abc import ABC, abstractmethod
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class ProcessedContent:
    text: str
    content_type: str
    tables: List[str]
    images: List[str]
    metadata: Dict[str, Any]


class ContentHandler(ABC):
    
    @abstractmethod
    def can_handle(self, element) -> bool:
        pass
    
    @abstractmethod
    def process(self, elements: List[Any]) -> ProcessedContent:
        pass
