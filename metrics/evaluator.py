import time
from typing import List, Dict, Optional
from metrics.coherence import CoherenceEvaluator
from metrics.boundary import BoundaryEvaluator
from metrics.information import InformationDensityEvaluator


class ChunkingEvaluator:
    def __init__(self, language: str = 'en', embedding_model: str = 'sentence-transformers/ms-marco-MiniLM-L-6-v2'):
        self.language = language
        eval_model_path = 'BAAI/bge-m3'
        print(f"--- Loading EVALUATION model from HuggingFace: {eval_model_path} ---")
        self.coherence_evaluator = CoherenceEvaluator(model_name=eval_model_path)
        self.boundary_evaluator = BoundaryEvaluator()
        self.density_evaluator = InformationDensityEvaluator()
    
    def evaluate_all(self, chunks: List[str]) -> Dict:
        """
        Đánh giá toàn diện một tập chunks
        
        Args:
            chunks: List các chunks
            
        Returns:
            Dictionary chứa tất cả metrics
        """
        if not chunks:
            return self._empty_results()
        
        start_time = time.time()
        
        # 1. Basic metrics
        basic_metrics = self._calculate_basic_metrics(chunks)
        
        # 2. Coherence metrics
        coherence_metrics = self.coherence_evaluator.calculate_overall_coherence(chunks)
        
        # 3. Boundary metrics
        boundary_metrics = self.boundary_evaluator.evaluate_chunk_boundaries(chunks)
        
        # 4. Information density metrics
        density_metrics = self.density_evaluator.calculate_information_density(chunks, self.language)
        
        # 5. Calculate overall quality score
        overall_score = self._calculate_overall_score(
            coherence_metrics,
            boundary_metrics,
            density_metrics
        )
        
        evaluation_time = time.time() - start_time
        
        return {
            'basic': basic_metrics,
            'coherence': coherence_metrics,
            'boundary': boundary_metrics,
            'information_density': density_metrics,
            'overall_score': overall_score,
            'evaluation_time': evaluation_time
        }
    
    def evaluate_comparison(self, chunks_dict: Dict[str, List[str]]) -> Dict:
        """
        So sánh nhiều chunking methods
        
        Args:
            chunks_dict: Dictionary {method_name: chunks}
            
        Returns:
            Dictionary chứa kết quả so sánh
        """
        results = {}
        
        for method_name, chunks in chunks_dict.items():
            results[method_name] = self.evaluate_all(chunks)
        
        # Tạo comparison summary
        summary = self._create_comparison_summary(results)
        
        return {
            'detailed_results': results,
            'summary': summary,
            'rankings': self._rank_methods(results)
        }
    
    def _calculate_basic_metrics(self, chunks: List[str]) -> Dict:
        """Tính các metrics cơ bản"""
        if not chunks:
            return {
                'num_chunks': 0,
                'total_length': 0,
                'avg_length': 0,
                'min_length': 0,
                'max_length': 0,
                'std_length': 0,
                'length_variance': 0
            }
        
        lengths = [len(chunk) for chunk in chunks]
        total_length = sum(lengths)
        avg_length = total_length / len(chunks)
        
        # Calculate standard deviation
        variance = sum((l - avg_length) ** 2 for l in lengths) / len(lengths)
        std_length = variance ** 0.5
        
        # Calculate coefficient of variation (normalized std)
        cv = (std_length / avg_length) if avg_length > 0 else 0
        
        return {
            'num_chunks': len(chunks),
            'total_length': total_length,
            'avg_length': avg_length,
            'min_length': min(lengths),
            'max_length': max(lengths),
            'std_length': std_length,
            'length_variance': variance,
            'coefficient_of_variation': cv
        }
    
    def _calculate_overall_score(
        self, 
        coherence: Dict, 
        boundary: Dict, 
        density: Dict
    ) -> Dict:
        """
        Tính overall quality score
        
        Weights:
        - Coherence: 35% 
        - Boundary: 30% 
        - Information Density: 25% 
        - Length consistency: 10% 
        """
        coherence_score = coherence.get('overall_score', 0.0)
        boundary_score = boundary.get('boundary_score', 0.0)
        density_score = density.get('overall_density_score', 0.0)
        
        overall = (
            0.25 * coherence_score +
            0.40 * boundary_score +
            0.20 * density_score +
            0.15 * (1.0 - min(boundary.get('bad_boundary_ratio', 0), 1.0))
        )
        
        if overall >= 0.8:
            grade = 'A'
        elif overall >= 0.7:
            grade = 'B'
        elif overall >= 0.6:
            grade = 'C'
        elif overall >= 0.5:
            grade = 'D'
        else:
            grade = 'F'
        
        return {
            'score': float(overall),
            'grade': grade,
            'coherence_contribution': 0.35 * coherence_score,
            'boundary_contribution': 0.30 * boundary_score,
            'density_contribution': 0.25 * density_score,
            'components': {
                'coherence': coherence_score,
                'boundary': boundary_score,
                'density': density_score
            }
        }
    
    def _create_comparison_summary(self, results: Dict) -> Dict:
        """Tạo summary so sánh các methods"""
        summary = {
            'num_methods': len(results),
            'metrics_comparison': {}
        }
        
        # So sánh từng metric
        for metric_category in ['coherence', 'boundary', 'information_density']:
            summary['metrics_comparison'][metric_category] = {}
            
            for method_name, result in results.items():
                if metric_category in result:
                    # Lấy score chính của mỗi category
                    if metric_category == 'coherence':
                        score = result[metric_category].get('overall_score', 0)
                    elif metric_category == 'boundary':
                        score = result[metric_category].get('boundary_score', 0)
                    else:  # information_density
                        score = result[metric_category].get('overall_density_score', 0)
                    
                    summary['metrics_comparison'][metric_category][method_name] = score
        
        # Overall scores
        summary['overall_scores'] = {
            method_name: result['overall_score']['score']
            for method_name, result in results.items()
        }
        
        return summary
    
    def _rank_methods(self, results: Dict) -> Dict:
        """Xếp hạng các methods theo từng tiêu chí"""
        rankings = {}
        
        # Rank by overall score
        overall_scores = {
            method: result['overall_score']['score']
            for method, result in results.items()
        }
        rankings['overall'] = sorted(
            overall_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Rank by coherence
        coherence_scores = {
            method: result['coherence']['overall_score']
            for method, result in results.items()
        }
        rankings['coherence'] = sorted(
            coherence_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Rank by boundary quality
        boundary_scores = {
            method: result['boundary']['boundary_score']
            for method, result in results.items()
        }
        rankings['boundary'] = sorted(
            boundary_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Rank by information density
        density_scores = {
            method: result['information_density']['overall_density_score']
            for method, result in results.items()
        }
        rankings['information_density'] = sorted(
            density_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return rankings
    
    def _empty_results(self) -> Dict:
        """Trả về kết quả rỗng khi không có chunks"""
        return {
            'basic': {
                'num_chunks': 0,
                'total_length': 0,
                'avg_length': 0,
                'min_length': 0,
                'max_length': 0,
                'std_length': 0
            },
            'coherence': {
                'intra_chunk_coherence': 0.0,
                'inter_chunk_coherence': 0.0,
                'overall_score': 0.0
            },
            'boundary': {
                'boundary_score': 0.0,
                'good_boundaries': 0,
                'bad_boundaries': 0
            },
            'information_density': {
                'avg_lexical_diversity': 0.0,
                'avg_content_ratio': 0.0,
                'avg_entity_density': 0.0,
                'overall_density_score': 0.0
            },
            'overall_score': {
                'score': 0.0,
                'grade': 'F'
            },
            'evaluation_time': 0.0
        }
    
    def print_results(self, results: Dict, method_name: str = "Method"):
        """In kết quả đánh giá ra console"""
        print("=" * 80)
        print(f"EVALUATION RESULTS: {method_name}")
        print("=" * 80)
        
        # Basic metrics
        print("\n📊 BASIC METRICS:")
        basic = results['basic']
        print(f"  • Number of chunks: {basic['num_chunks']}")
        print(f"  • Average length: {basic['avg_length']:.1f} chars")
        print(f"  • Length range: {basic['min_length']} - {basic['max_length']}")
        print(f"  • Std deviation: {basic['std_length']:.1f}")
        
        # Coherence
        print("\n🔗 COHERENCE:")
        coh = results['coherence']
        print(f"  • Intra-chunk: {coh['intra_chunk_coherence']:.3f}")
        print(f"  • Inter-chunk: {coh['inter_chunk_coherence']:.3f}")
        print(f"  • Overall: {coh['overall_score']:.3f}")
        
        # Boundary
        print("\n🎯 BOUNDARY QUALITY:")
        bnd = results['boundary']
        print(f"  • Boundary score: {bnd['boundary_score']:.3f}")
        print(f"  • Good boundaries: {bnd['good_boundaries']}")
        print(f"  • Bad boundaries: {bnd['bad_boundaries']}")
        
        # Information Density
        print("\n💡 INFORMATION DENSITY:")
        den = results['information_density']
        print(f"  • Lexical diversity: {den['avg_lexical_diversity']:.3f}")
        print(f"  • Content ratio: {den['avg_content_ratio']:.3f}")
        print(f"  • Entity density: {den['avg_entity_density']:.3f}")
        print(f"  • Overall: {den['overall_density_score']:.3f}")
        
        # Overall Score
        print("\n⭐ OVERALL QUALITY:")
        overall = results['overall_score']
        print(f"  • Score: {overall['score']:.3f}")
        print(f"  • Grade: {overall['grade']}")
        
        print("\n" + "=" * 80)
    
    def print_comparison(self, comparison_results: Dict):
        """In kết quả so sánh ra console"""
        print("=" * 80)
        print("CHUNKING METHODS COMPARISON")
        print("=" * 80)
        
        rankings = comparison_results['rankings']
        
        print("\n🏆 OVERALL RANKING:")
        for i, (method, score) in enumerate(rankings['overall'], 1):
            print(f"  {i}. {method}: {score:.3f}")
        
        print("\n🔗 COHERENCE RANKING:")
        for i, (method, score) in enumerate(rankings['coherence'], 1):
            print(f"  {i}. {method}: {score:.3f}")
        
        print("\n🎯 BOUNDARY RANKING:")
        for i, (method, score) in enumerate(rankings['boundary'], 1):
            print(f"  {i}. {method}: {score:.3f}")
        
        print("\n💡 INFORMATION DENSITY RANKING:")
        for i, (method, score) in enumerate(rankings['information_density'], 1):
            print(f"  {i}. {method}: {score:.3f}")
        
        print("\n" + "=" * 80)


def evaluate_chunks(chunks: List[str], language: str = 'en') -> Dict:
    """
    Convenience function để đánh giá chunks
    
    Args:
        chunks: List các chunks
        language: 'en' hoặc 'vi'
        
    Returns:
        Dictionary chứa tất cả metrics
    """
    evaluator = ChunkingEvaluator(language=language)
    return evaluator.evaluate_all(chunks)


def compare_methods(chunks_dict: Dict[str, List[str]], language: str = 'en') -> Dict:
    """
    Convenience function để so sánh nhiều methods
    
    Args:
        chunks_dict: Dictionary {method_name: chunks}
        language: 'en' hoặc 'vi'
        
    Returns:
        Dictionary chứa kết quả so sánh
    """
    evaluator = ChunkingEvaluator(language=language)
    return evaluator.evaluate_comparison(chunks_dict)


if __name__ == "__main__":
    # Demo
    from ..chunkers.traditional import FixedLengthChunker, SentenceChunker
    
    sample_text = """
    Machine learning is a subset of artificial intelligence. It enables computers to learn from data.
    Deep learning uses neural networks with multiple layers. These networks can process complex patterns.
    Natural language processing is another important AI field. It focuses on understanding human language.
    """
    
    # Test với 2 methods
    fixed_chunker = FixedLengthChunker(chunk_size=100)
    sentence_chunker = SentenceChunker(sentences_per_chunk=2)
    
    chunks_dict = {
        'Fixed-Length': fixed_chunker.chunk(sample_text),
        'Sentence-Based': sentence_chunker.chunk(sample_text)
    }
    
    # Compare
    evaluator = ChunkingEvaluator(language='en')
    results = evaluator.evaluate_comparison(chunks_dict)
    
    evaluator.print_comparison(results)