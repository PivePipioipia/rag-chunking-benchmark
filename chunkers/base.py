from abc import ABC, abstractmethod
from typing import List, Dict
import time

class BaseChunker(ABC):
    """Abstract base class cho tất cả chunking methods"""
    
    def __init__(self, **kwargs):
        self.params = kwargs
        self.method_name = self.__class__.__name__.replace('Chunker', '')
    
    @abstractmethod
    def chunk(self, text: str) -> List[str]:
        """
        Chia văn bản thành các chunks
        
        Args:
            text: Văn bản đầu vào
            
        Returns:
            List các chunks
        """
        pass
    
    def analyze(self, text: str) -> Dict:
        """
        Phân tích và trả về metrics cơ bản
        
        Args:
            text: Văn bản đầu vào
            
        Returns:
            Dictionary chứa metrics
        """
        start_time = time.time()
        chunks = self.chunk(text)
        processing_time = time.time() - start_time
        
        if not chunks:
            return {
                'method': self.method_name,
                'num_chunks': 0,
                'chunks': [],
                'processing_time': processing_time
            }
        
        chunk_lengths = [len(c) for c in chunks]
        
        return {
            'method': self.method_name,
            'num_chunks': len(chunks),
            'avg_length': sum(chunk_lengths) / len(chunk_lengths),
            'min_length': min(chunk_lengths),
            'max_length': max(chunk_lengths),
            'std_length': self._calculate_std(chunk_lengths),
            'processing_time': processing_time,
            'chunks': chunks,
            'params': self.params
        }
    
    def _calculate_std(self, values: List[float]) -> float:
        """Tính độ lệch chuẩn"""
        if len(values) <= 1:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def get_info(self) -> Dict:
        """Trả về thông tin về phương pháp"""
        return {
            'name': self.method_name,
            'params': self.params,
            'description': self.__doc__ or 'No description available'
        }