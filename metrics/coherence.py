import numpy as np
from typing import List, Dict
import os 

try:
    from sentence_transformers import SentenceTransformer, models 
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

class CoherenceEvaluator:
    def __init__(self, model_name: str = 'BAAI/bge-m3'):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers required.")
        
        try:
            self.model = SentenceTransformer(model_name, trust_remote_code=True)
        except TypeError as e:
            if "word_embedding_dimension" in str(e):
                print(f"Đang cấu hình thủ công Pooling layer cho: {model_name} ---")
                word_embedding_model = models.Transformer(model_name)
                pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
                self.model = SentenceTransformer(modules=[word_embedding_model, pooling_model])
            else:
                raise e
    
    def calculate_intra_chunk_coherence(self, chunks: List[str]) -> List[float]:
        """Tính coherence bên trong mỗi chunk"""
        scores = []
        for chunk in chunks:
            sentences = self._split_sentences(chunk)
            if len(sentences) <= 1:
                scores.append(1.0)
                continue
            
            embeddings = self.model.encode(sentences, show_progress_bar=False)
            
            similarities = []
            for i in range(len(embeddings) - 1):
                sim = self._cosine_similarity(embeddings[i], embeddings[i+1])
                similarities.append(sim)
            
            coherence = np.mean(similarities) if similarities else 0.0
            scores.append(coherence)
        return scores
    
    def calculate_inter_chunk_coherence(self, chunks: List[str]) -> List[float]:
        """Tính coherence giữa các chunks (Inter-chunk separation)"""
        if len(chunks) <= 1:
            return [1.0]
        
        embeddings = self.model.encode(chunks, show_progress_bar=False)
        scores = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i+1])
            scores.append(float(1.0 - sim))
        return scores
    
    def calculate_overall_coherence(self, chunks: List[str]) -> Dict[str, float]:
        """Tính overall coherence metrics"""
        if not chunks:
            return {
                'intra_chunk_coherence': 0.0,
                'inter_chunk_coherence': 0.0,
                'overall_score': 0.0
            }
        
        intra_scores = self.calculate_intra_chunk_coherence(chunks)
        inter_scores = self.calculate_inter_chunk_coherence(chunks)
        
        intra_avg = np.mean(intra_scores)
        inter_avg = np.mean(inter_scores) if len(inter_scores) > 0 else 0.0
        
        # 70% mạch lạc bên trong, 30% phân tách giữa các đoạn
        overall = 0.7 * intra_avg + 0.3 * inter_avg
        
        return {
            'intra_chunk_coherence': float(intra_avg),
            'inter_chunk_coherence': float(inter_avg),
            'overall_score': float(overall),
            'intra_scores': intra_scores,
            'inter_scores': inter_scores
        }
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return float(dot_product / (norm1 * norm2)) if norm1 > 0 and norm2 > 0 else 0.0
    
    def _split_sentences(self, text: str) -> List[str]:
        import re
        sentences = re.split(r'[.!?\n]+', text) 
        return [s.strip() for s in sentences if s.strip()]

def evaluate_coherence(chunks: List[str], model_name: str = 'BAAI/bge-m3') -> Dict[str, float]:
    evaluator = CoherenceEvaluator(model_name)
    return evaluator.calculate_overall_coherence(chunks)