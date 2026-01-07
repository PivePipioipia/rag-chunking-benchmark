import re
from typing import List, Dict
from collections import Counter


class InformationDensityEvaluator:
    """Đánh giá information density của chunks"""
    
    def __init__(self):
        # Stop words đơn giản
        self.stop_words_en = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this',
            'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
        }
        
        self.stop_words_vi = {
            'là', 'của', 'và', 'có', 'được', 'trong', 'các', 'một', 'để', 'cho',
            'với', 'đã', 'này', 'đó', 'những', 'được', 'từ', 'theo', 'về', 'khi'
        }
    
    def calculate_lexical_diversity(self, text: str) -> float:
        """
        Tính lexical diversity (Type-Token Ratio)
        Tỷ lệ từ unique / tổng số từ
        
        Higher = more diverse vocabulary = higher information density
        """
        words = self._tokenize(text)
        
        if not words:
            return 0.0
        
        unique_words = set(words)
        ttr = len(unique_words) / len(words)
        
        return ttr
    
    def calculate_content_word_ratio(self, text: str, language: str = 'en') -> float:
        """
        Tính tỷ lệ content words (không phải stop words)
        
        Higher ratio = more meaningful content
        """
        words = self._tokenize(text)
        
        if not words:
            return 0.0
        
        stop_words = self.stop_words_en if language == 'en' else self.stop_words_vi
        
        content_words = [w for w in words if w.lower() not in stop_words]
        ratio = len(content_words) / len(words)
        
        return ratio
    
    def calculate_entity_density(self, text: str) -> float:
        """
        Ước tính mật độ thực thể (entities)
        Đếm các từ viết hoa, số, v.v.
        """
        # Pattern cho entities
        # - Proper nouns (viết hoa)
        # - Numbers
        # - Technical terms (có gạch nối, chữ hoa)
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b|\b\d+\b|\b[A-Z]{2,}\b|\b\w+-\w+\b', text)
        
        words = self._tokenize(text)
        
        if not words:
            return 0.0
        
        density = len(entities) / len(words)
        
        return density
    
    def calculate_information_density(self, chunks: List[str], language: str = 'en') -> Dict:
        """
        Tính tổng hợp information density cho tất cả chunks
        
        Args:
            chunks: List các chunks
            language: 'en' hoặc 'vi'
            
        Returns:
            Dictionary chứa các metrics
        """
        if not chunks:
            return {
                'avg_lexical_diversity': 0.0,
                'avg_content_ratio': 0.0,
                'avg_entity_density': 0.0,
                'overall_density_score': 0.0
            }
        
        lexical_scores = []
        content_scores = []
        entity_scores = []
        
        for chunk in chunks:
            if not chunk.strip():
                continue
            
            lexical_scores.append(self.calculate_lexical_diversity(chunk))
            content_scores.append(self.calculate_content_word_ratio(chunk, language))
            entity_scores.append(self.calculate_entity_density(chunk))
        
        # Calculate averages
        avg_lexical = sum(lexical_scores) / len(lexical_scores) if lexical_scores else 0.0
        avg_content = sum(content_scores) / len(content_scores) if content_scores else 0.0
        avg_entity = sum(entity_scores) / len(entity_scores) if entity_scores else 0.0
        
        # Overall score (weighted average)
        overall = 0.3 * avg_lexical + 0.5 * avg_content + 0.2 * avg_entity
        
        return {
            'avg_lexical_diversity': float(avg_lexical),
            'avg_content_ratio': float(avg_content),
            'avg_entity_density': float(avg_entity),
            'overall_density_score': float(overall),
            'lexical_scores': lexical_scores,
            'content_scores': content_scores,
            'entity_scores': entity_scores
        }
    
    def analyze_chunk_quality(self, chunk: str, language: str = 'en') -> Dict:
        """Phân tích chi tiết một chunk"""
        words = self._tokenize(chunk)
        
        return {
            'length': len(chunk),
            'word_count': len(words),
            'lexical_diversity': self.calculate_lexical_diversity(chunk),
            'content_ratio': self.calculate_content_word_ratio(chunk, language),
            'entity_density': self.calculate_entity_density(chunk),
            'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0.0
        }
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text thành words"""
        # Simple word tokenization
        words = re.findall(r'\b\w+\b', text.lower())
        return words


def evaluate_information_density(chunks: List[str], language: str = 'en') -> Dict:
    """
    Convenience function để đánh giá information density
    
    Args:
        chunks: List các chunks
        language: 'en' hoặc 'vi'
        
    Returns:
        Dictionary chứa information density metrics
    """
    evaluator = InformationDensityEvaluator()
    return evaluator.calculate_information_density(chunks, language)


if __name__ == "__main__":
    # Demo
    sample_chunks = [
        "Machine Learning is a subset of Artificial Intelligence.",
        "The quick brown fox jumps over the lazy dog.",
        "BERT and GPT are transformer-based models for NLP tasks."
    ]
    
    evaluator = InformationDensityEvaluator()
    results = evaluator.calculate_information_density(sample_chunks)
    
    print("Information Density Results:")
    print(f"  Lexical diversity: {results['avg_lexical_diversity']:.3f}")
    print(f"  Content ratio: {results['avg_content_ratio']:.3f}")
    print(f"  Entity density: {results['avg_entity_density']:.3f}")
    print(f"  Overall score: {results['overall_density_score']:.3f}")