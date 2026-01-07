import re
from typing import List, Dict


class BoundaryEvaluator:
    """Đánh giá boundary quality của chunks"""
    
    def __init__(self):
        self.good_boundaries = [
            r'\.\s*$',  
            r'[.!?]\s*$', 
            r'\n\n$', 
            r'\n$',  
        ]
        
        self.bad_boundaries = [
            r',\s*$', 
            r'\s+\w+$', 
            r'-$', 
        ]
    
    def evaluate_chunk_boundaries(self, chunks: List[str]) -> Dict[str, float]:
        """
        Đánh giá ranh giới của tất cả chunks
        
        Args:
            chunks: List các chunks
            
        Returns:
            Dictionary chứa boundary quality metrics
        """
        if not chunks:
            return {
                'boundary_score': 0.0,
                'good_boundaries': 0,
                'bad_boundaries': 0,
                'incomplete_sentences': 0
            }
        
        good_count = 0
        bad_count = 0
        incomplete_count = 0
        
        for chunk in chunks:
            chunk = chunk.strip()
            
            is_good = any(re.search(pattern, chunk) for pattern in self.good_boundaries)
            
            is_bad = any(re.search(pattern, chunk) for pattern in self.bad_boundaries)
            
            is_incomplete = self._is_incomplete_sentence(chunk)
            
            if is_good:
                good_count += 1
            if is_bad:
                bad_count += 1
            if is_incomplete:
                incomplete_count += 1
        
        total = len(chunks)
        
      
        score = (good_count - bad_count) / total if total > 0 else 0.0
        score = max(0.0, min(1.0, score))  
        
        return {
            'boundary_score': float(score),
            'good_boundaries': good_count,
            'bad_boundaries': bad_count,
            'incomplete_sentences': incomplete_count,
            'good_boundary_ratio': good_count / total if total > 0 else 0.0,
            'bad_boundary_ratio': bad_count / total if total > 0 else 0.0
        }
    
    def evaluate_single_chunk(self, chunk: str) -> Dict[str, any]:
        """Đánh giá boundary của một chunk"""
        chunk = chunk.strip()
        
        is_good = any(re.search(pattern, chunk) for pattern in self.good_boundaries)
        is_bad = any(re.search(pattern, chunk) for pattern in self.bad_boundaries)
        is_incomplete = self._is_incomplete_sentence(chunk)
        
        return {
            'has_good_boundary': is_good,
            'has_bad_boundary': is_bad,
            'is_incomplete': is_incomplete,
            'starts_with_capital': chunk[0].isupper() if chunk else False,
            'ends_with_punctuation': bool(re.search(r'[.!?]\s*$', chunk))
        }
    
    def _is_incomplete_sentence(self, text: str) -> bool:
        """
        Kiểm tra xem chunk có phải câu không hoàn chỉnh không
        """
        text = text.strip()
        
        if not text:
            return True
        
        if not text[0].isupper():
            return True
        
        if not re.search(r'[.!?]\s*$', text):
            return True
        
        if len(text.split()) < 3:
            return True
        
        return False
    
    def analyze_boundary_patterns(self, chunks: List[str]) -> Dict:
        """
        Phân tích các pattern của boundaries
        
        Returns:
            Dictionary chứa phân tích chi tiết
        """
        if not chunks:
            return {}
        
        ending_patterns = {
            'period': 0,
            'question': 0,
            'exclamation': 0,
            'comma': 0,
            'newline': 0,
            'other': 0
        }
        
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            
            if chunk.endswith('.'):
                ending_patterns['period'] += 1
            elif chunk.endswith('?'):
                ending_patterns['question'] += 1
            elif chunk.endswith('!'):
                ending_patterns['exclamation'] += 1
            elif chunk.endswith(','):
                ending_patterns['comma'] += 1
            elif chunk.endswith('\n'):
                ending_patterns['newline'] += 1
            else:
                ending_patterns['other'] += 1
        
        return {
            'ending_patterns': ending_patterns,
            'total_chunks': len(chunks)
        }


def evaluate_boundaries(chunks: List[str]) -> Dict[str, float]:
    """
    Convenience function để đánh giá boundaries
    
    Args:
        chunks: List các chunks
        
    Returns:
        Dictionary chứa boundary metrics
    """
    evaluator = BoundaryEvaluator()
    return evaluator.evaluate_chunk_boundaries(chunks)


if __name__ == "__main__":
    # Demo
    sample_chunks = [
        "This is a complete sentence.",
        "This chunk ends properly!",
        "But this one ends with a comma,",
        "incomplete chunk without"
    ]
    
    evaluator = BoundaryEvaluator()
    results = evaluator.evaluate_chunk_boundaries(sample_chunks)
    
    print("Boundary Evaluation Results:")
    print(f"  Boundary score: {results['boundary_score']:.3f}")
    print(f"  Good boundaries: {results['good_boundaries']}")
    print(f"  Bad boundaries: {results['bad_boundaries']}")
    print(f"  Incomplete sentences: {results['incomplete_sentences']}")