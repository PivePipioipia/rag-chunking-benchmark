import re
import numpy as np
from typing import List, Tuple
from chunkers.base import BaseChunker

try:
    from nltk.tokenize import sent_tokenize
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except (ImportError, Exception) as e:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        LANGCHAIN_AVAILABLE = True
    except (ImportError, Exception):
        LANGCHAIN_AVAILABLE = False
        RecursiveCharacterTextSplitter = None

try:
    import spacy
    SPACY_AVAILABLE = True
except (ImportError, Exception):
    SPACY_AVAILABLE = False
    spacy = None

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except (ImportError, Exception):
    NETWORKX_AVAILABLE = False
    nx = None


class SlidingWindowChunker(BaseChunker):
    """
    Chia văn bản với cửa sổ trượt
    
    Ưu điểm: Duy trì ngữ cảnh liên tục, tốt cho văn bản phức tạp
    Nhược điểm: Trùng lặp nội dung, tăng chi phí lưu trữ
    """
    
    def __init__(self, window_size: int = 200, step_size: int = 150):
        super().__init__(window_size=window_size, step_size=step_size)
        self.window_size = window_size
        self.step_size = step_size
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + self.window_size, text_length)
            chunk = text[start:end].strip()
            
            if chunk:
                chunks.append(chunk)
            
            if end >= text_length:
                break
            
            start += self.step_size
            
            # Tránh vòng lặp vô hạn
            if start >= text_length:
                break
        
        return chunks


class SemanticChunker(BaseChunker):
    def __init__(self, model_name: str = 'sentence-transformers/ms-marco-MiniLM-L-6-v2', threshold: float = 0.5):
        super().__init__(model_name=model_name, threshold=threshold)
        self.threshold = threshold
        
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers required.")
        
        self.model = SentenceTransformer(model_name)
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Tokenize sentences
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            sentences = re.split(r'[.!?]+\s+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return [text]
        
        # Encode sentences
        embeddings = self.model.encode(sentences)
        
        # Calculate cosine similarities
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i+1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i+1]) + 1e-10
            )
            similarities.append(sim)
        
        # Group sentences
        chunks = []
        current_chunk = [sentences[0]]
        
        for i, sim in enumerate(similarities):
            if sim < self.threshold:
                # Start new chunk
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentences[i + 1]]
            else:
                # Continue current chunk
                current_chunk.append(sentences[i + 1])
        
        # Add last chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks


class RecursiveChunker(BaseChunker):
    """
    Chia văn bản đệ quy theo thứ tự phân cấp
    
    Ưu điểm: Giữ cấu trúc phân cấp, tự động điều chỉnh
    Nhược điểm: Phức tạp, cần văn bản có cấu trúc rõ ràng
    """
    
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 80):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        if not LANGCHAIN_AVAILABLE:
            raise ImportError("langchain required. Install: pip install langchain langchain-text-splitters")
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len
        )
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        return self.splitter.split_text(text)


class GraphBasedChunker(BaseChunker):
    """
    Chia văn bản dựa trên đồ thị tri thức
    
    Ưu điểm: Hiệu quả với dữ liệu có tính liên kết cao
    Nhược điểm: Rất phức tạp, tốn kém
    """
    
    def __init__(self, language: str = 'en'):
        super().__init__(language=language)
        self.language = language
        
        if not SPACY_AVAILABLE:
            raise ImportError("spacy required. Install: pip install spacy")
        
        if not NETWORKX_AVAILABLE:
            raise ImportError("networkx required. Install: pip install networkx")
        
        # Load spacy model
        try:
            if language == 'en':
                self.nlp = spacy.load('en_core_web_sm')
            else:
                raise ValueError(f"Language {language} not supported yet")
        except OSError:
            raise ImportError("Spacy model not found. Run: python -m spacy download en_core_web_sm")
    
    def extract_entities_relations(self, text: str) -> Tuple[List, List]:
        """Trích xuất thực thể và quan hệ"""
        doc = self.nlp(text)
        
        # Extract entities
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        
        # Extract relations
        relations = []
        for sent in doc.sents:
            for token in sent:
                if token.dep_ == "nsubj" and token.head.pos_ == "VERB":
                    subject = token.text
                    verb = token.head.text
                    obj = None
                    
                    for child in token.head.children:
                        if child.dep_ in ["dobj", "attr", "pobj"]:
                            obj = child.text
                            break
                    
                    if obj:
                        relations.append((subject, verb, obj))
        
        return entities, relations
    
    def chunk(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        # Tokenize sentences
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            sentences = re.split(r'[.!?]+\s+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return [text]
        
        # Group by entity overlap
        chunks = []
        current_chunk = []
        current_entities = set()
        
        for sent in sentences:
            doc = self.nlp(sent)
            sent_entities = {ent.text for ent in doc.ents}
            
            # Check if entities overlap
            if not current_entities or (sent_entities & current_entities):
                current_chunk.append(sent)
                current_entities.update(sent_entities)
            else:
                # Start new chunk
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [sent]
                current_entities = sent_entities
        
        # Add last chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks if chunks else [text]