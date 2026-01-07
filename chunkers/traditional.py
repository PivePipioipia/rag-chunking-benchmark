import re
from typing import List
from chunkers.base import BaseChunker

try:
    from nltk.tokenize import sent_tokenize
    import nltk
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    except:
        pass
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: NLTK not available. Sentence tokenization will use simple splitting.")


class FixedLengthChunker(BaseChunker):
    """
    Chia văn bản theo độ dài cố định
    
    Ưu điểm: Đơn giản, nhanh, dễ dự đoán
    Nhược điểm: Có thể cắt giữa câu, mất ngữ cảnh
    """
    
    def __init__(self, chunk_size: int = 200, overlap: int = 0):
        super().__init__(chunk_size=chunk_size, overlap=overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk = text[start:end].strip()
            
            if chunk:
                chunks.append(chunk)
            
            if end >= text_length:
                break
                
            start = end - self.overlap
            
            # Tránh vòng lặp vô hạn
            if self.overlap >= self.chunk_size and start <= end - self.chunk_size:
                start = end
        
        return chunks


class SentenceChunker(BaseChunker):
    """
    Chia văn bản theo câu
    
    Ưu điểm: Giữ nguyên tính toàn vẹn câu
    Nhược điểm: Độ dài không đồng đều, có thể quá ngắn
    """
    
    def __init__(self, sentences_per_chunk: int = 3):
        super().__init__(sentences_per_chunk=sentences_per_chunk)
        self.sentences_per_chunk = sentences_per_chunk
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Tokenize sentences
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            # Fallback: simple splitting
            sentences = re.split(r'[.!?]+\s+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return [text]
        
        # Group sentences
        chunks = []
        for i in range(0, len(sentences), self.sentences_per_chunk):
            chunk = ' '.join(sentences[i:i + self.sentences_per_chunk])
            if chunk.strip():
                chunks.append(chunk.strip())
        
        return chunks


class ParagraphChunker(BaseChunker):
    """
    Chia văn bản theo đoạn văn
    
    Ưu điểm: Giữ nguyên ý nghĩa đoạn văn, phù hợp văn bản có cấu trúc
    Nhược điểm: Độ dài rất không đồng đều
    """
    
    def __init__(self, min_paragraph_length: int = 10):
        super().__init__(min_paragraph_length=min_paragraph_length)
        self.min_paragraph_length = min_paragraph_length
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Chia theo nhiều dấu xuống dòng
        paragraphs = re.split(r'\n\s*\n', text)
        
        # Lọc và làm sạch
        chunks = []
        for para in paragraphs:
            para = para.strip()
            if len(para) >= self.min_paragraph_length:
                chunks.append(para)
        
        # Nếu không có đoạn nào, trả về văn bản gốc
        if not chunks and text.strip():
            return [text.strip()]
        
        return chunks