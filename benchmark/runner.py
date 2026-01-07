import time
from typing import Dict, List, Optional
from chunkers.base import BaseChunker
from chunkers.traditional import FixedLengthChunker, SentenceChunker, ParagraphChunker
from chunkers.advanced import SlidingWindowChunker, SemanticChunker, RecursiveChunker, GraphBasedChunker
from datasets.loader import DataLoader
from metrics.evaluator import ChunkingEvaluator


class ChunkingBenchmark:
    """
    Benchmark framework cho chunking methods
    """
    
    def __init__(self, language: str = 'en'):
        """
        Args:
            language: 'en' hoặc 'vi'
        """
        self.language = language
        self.data_loader = DataLoader()
        self.evaluator = ChunkingEvaluator(language=language)
        self.results = {}
    
    def register_chunker(self, name: str, chunker: BaseChunker):
        """Đăng ký một chunker để test"""
        if not hasattr(self, 'chunkers'):
            self.chunkers = {}
        self.chunkers[name] = chunker
    
    def setup_default_chunkers(self):
        """Setup các chunkers mặc định"""
        self.chunkers = {
            'Fixed-Length (200)': FixedLengthChunker(chunk_size=200, overlap=0),
            'Fixed-Length (500)': FixedLengthChunker(chunk_size=500, overlap=0),
            'Sentence (2)': SentenceChunker(sentences_per_chunk=2),
            'Sentence (3)': SentenceChunker(sentences_per_chunk=3),
            'Paragraph': ParagraphChunker(),
            'Sliding Window': SlidingWindowChunker(window_size=200, step_size=150),
        }
        
        # Thêm các chunkers nâng cao nếu có thư viện
        try:
            self.chunkers['Semantic (0.5)'] = SemanticChunker(threshold=0.5)
            self.chunkers['Semantic (0.7)'] = SemanticChunker(threshold=0.7)
        except ImportError:
            print("Semantic chunking not available (install sentence-transformers)")
        
        try:
            self.chunkers['Recursive'] = RecursiveChunker(chunk_size=800, chunk_overlap=80)
        except ImportError:
            print("Recursive chunking not available (install langchain)")
        
        try:
            if self.language == 'en':
                self.chunkers['Graph-Based'] = GraphBasedChunker(language='en')
        except ImportError:
            print("Graph-based chunking not available (install spacy)")
    
    def run_single_experiment(
        self, 
        dataset_name: str, 
        chunker_name: str, 
        chunker: BaseChunker
    ) -> Dict:
        """
        Chạy experiment cho một dataset và một chunker
        
        Args:
            dataset_name: Tên dataset
            chunker_name: Tên chunker
            chunker: Instance của chunker
            
        Returns:
            Dictionary chứa kết quả
        """
        print(f"  Running {chunker_name} on {dataset_name}...", end=" ")
        
        # Load data
        dataset = self.data_loader.load(dataset_name)
        text = dataset['text']
        
        # Chunking
        start_time = time.time()
        try:
            chunks = chunker.chunk(text)
            chunking_time = time.time() - start_time
            
            # Evaluate
            eval_results = self.evaluator.evaluate_all(chunks)
            eval_results['chunking_time'] = chunking_time
            eval_results['success'] = True
            eval_results['error'] = None
                        
        except Exception as e:
            print(f"✗ ({str(e)[:50]})")
            eval_results = {
                'success': False,
                'error': str(e),
                'chunking_time': 0,
                'basic': {'num_chunks': 0},
                'overall_score': {'score': 0.0, 'grade': 'F'}
            }
        
        return eval_results
    
    def run_benchmark(
        self, 
        dataset_names: Optional[List[str]] = None,
        chunker_names: Optional[List[str]] = None
    ) -> Dict:
        """
        Chạy benchmark đầy đủ
        
        Args:
            dataset_names: List tên datasets (None = tất cả)
            chunker_names: List tên chunkers (None = tất cả)
            
        Returns:
            Dictionary chứa tất cả kết quả
        """
        # Setup chunkers nếu chưa có
        if not hasattr(self, 'chunkers'):
            self.setup_default_chunkers()
        
        # Get datasets
        if dataset_names is None:
            dataset_names = self.data_loader.list_available()
        
        # Get chunkers
        if chunker_names is None:
            chunker_names = list(self.chunkers.keys())
        else:
            chunker_names = [name for name in chunker_names if name in self.chunkers]
        
        # Initialize results
        self.results = {}
        
        print("STARTING CHUNKING BENCHMARK")
        print(f"Datasets: {len(dataset_names)}")
        print(f"Chunkers: {len(chunker_names)}")
        print(f"Total experiments: {len(dataset_names) * len(chunker_names)}")
        
        # Run experiments
        for dataset_name in dataset_names:
            print(f"\nDataset: {dataset_name}")
            self.results[dataset_name] = {}
            
            for chunker_name in chunker_names:
                chunker = self.chunkers[chunker_name]
                result = self.run_single_experiment(dataset_name, chunker_name, chunker)
                self.results[dataset_name][chunker_name] = result
        
        print("BENCHMARK COMPLETED")
        
        return self.results
    
    def get_summary(self) -> Dict:
        """Tạo summary từ kết quả benchmark"""
        if not self.results:
            return {}
        
        summary = {
            'datasets': {},
            'chunkers': {},
            'best_performers': {}
        }
        
        # Summary cho mỗi dataset
        for dataset_name, chunkers_results in self.results.items():
            dataset_summary = {
                'num_chunkers': len(chunkers_results),
                'best_chunker': None,
                'best_score': 0.0,
                'avg_score': 0.0
            }
            
            scores = []
            for chunker_name, result in chunkers_results.items():
                if result.get('success', False):
                    score = result['overall_score']['score']
                    scores.append(score)
                    
                    if score > dataset_summary['best_score']:
                        dataset_summary['best_score'] = score
                        dataset_summary['best_chunker'] = chunker_name
            
            dataset_summary['avg_score'] = sum(scores) / len(scores) if scores else 0.0
            summary['datasets'][dataset_name] = dataset_summary
        
        # Summary cho mỗi chunker
        for chunker_name in self.chunkers.keys():
            chunker_summary = {
                'num_datasets': 0,
                'avg_score': 0.0,
                'wins': 0,
                'scores': []
            }
            
            for dataset_name, chunkers_results in self.results.items():
                if chunker_name in chunkers_results:
                    result = chunkers_results[chunker_name]
                    if result.get('success', False):
                        score = result['overall_score']['score']
                        chunker_summary['scores'].append(score)
                        chunker_summary['num_datasets'] += 1
                        
                        # Check if this is the best for this dataset
                        if summary['datasets'][dataset_name]['best_chunker'] == chunker_name:
                            chunker_summary['wins'] += 1
            
            if chunker_summary['scores']:
                chunker_summary['avg_score'] = sum(chunker_summary['scores']) / len(chunker_summary['scores'])
            
            summary['chunkers'][chunker_name] = chunker_summary
        
        # Best performers overall
        chunker_avg_scores = {
            name: data['avg_score'] 
            for name, data in summary['chunkers'].items()
        }
        
        summary['best_performers'] = {
            'overall_best': max(chunker_avg_scores.items(), key=lambda x: x[1]) if chunker_avg_scores else None,
            'most_wins': max(
                summary['chunkers'].items(), 
                key=lambda x: x[1]['wins']
            )[0] if summary['chunkers'] else None
        }
        
        return summary
    
    def print_summary(self):
        """In summary ra console"""
        summary = self.get_summary()
        
        if not summary:
            print("No results available. Run benchmark first.")
            return
        
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)
        
        # Best chunker per dataset
        print("\nBEST CHUNKER PER DATASET:")
        for dataset_name, data in summary['datasets'].items():
            print(f"  • {dataset_name}: {data['best_chunker']} (score: {data['best_score']:.3f})")
        
        # Overall performance
        print("\nOVERALL CHUNKER PERFORMANCE:")
        chunker_scores = [
            (name, data['avg_score'], data['wins']) 
            for name, data in summary['chunkers'].items()
        ]
        chunker_scores.sort(key=lambda x: x[1], reverse=True)
        
        for i, (name, score, wins) in enumerate(chunker_scores, 1):
            print(f"  {i}. {name}: {score:.3f} avg score, {wins} wins")
        
        # Best performers
        print("\nBEST PERFORMERS:")
        if summary['best_performers']['overall_best']:
            name, score = summary['best_performers']['overall_best']
            print(f"  • Overall Best: {name} ({score:.3f})")
        if summary['best_performers']['most_wins']:
            print(f"  • Most Wins: {summary['best_performers']['most_wins']}")
        
        print("\n" + "=" * 80)
    
    def get_results_table(self) -> Dict:
        """
        Tạo bảng kết quả dạng matrix
        
        Returns:
            Dictionary {metric: {dataset: {chunker: value}}}
        """
        if not self.results:
            return {}
        
        metrics = ['overall_score', 'coherence', 'boundary', 'information_density']
        tables = {}
        
        for metric in metrics:
            tables[metric] = {}
            
            for dataset_name, chunkers_results in self.results.items():
                tables[metric][dataset_name] = {}
                
                for chunker_name, result in chunkers_results.items():
                    if not result.get('success', False):
                        tables[metric][dataset_name][chunker_name] = 0.0
                        continue
                    
                    if metric == 'overall_score':
                        value = result['overall_score']['score']
                    elif metric == 'coherence':
                        value = result['coherence']['overall_score']
                    elif metric == 'boundary':
                        value = result['boundary']['boundary_score']
                    elif metric == 'information_density':
                        value = result['information_density']['overall_density_score']
                    else:
                        value = 0.0
                    
                    tables[metric][dataset_name][chunker_name] = value
        
        return tables
    
    def export_to_csv(self, filename: str):
        """Export kết quả ra CSV"""
        import csv
        
        if not self.results:
            print("No results to export")
            return
        
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            header = ['Dataset', 'Chunker', 'Overall Score', 'Coherence', 'Boundary', 
                     'Info Density', 'Num Chunks', 'Avg Length', 'Time (s)']
            writer.writerow(header)
            
            for dataset_name, chunkers_results in self.results.items():
                for chunker_name, result in chunkers_results.items():
                    if not result.get('success', False):
                        continue
                    
                    row = [
                        dataset_name,
                        chunker_name,
                        f"{result['overall_score']['score']:.3f}",
                        f"{result['coherence']['overall_score']:.3f}",
                        f"{result['boundary']['boundary_score']:.3f}",
                        f"{result['information_density']['overall_density_score']:.3f}",
                        result['basic']['num_chunks'],
                        f"{result['basic']['avg_length']:.1f}",
                        f"{result['chunking_time']:.3f}"
                    ]
                    writer.writerow(row)
        
        print(f"✓ Results exported to {filename}")


def run_quick_benchmark(language: str = 'en') -> Dict:
    """
    Convenience function để chạy benchmark nhanh
    
    Args:
        language: 'en' hoặc 'vi'
        
    Returns:
        Dictionary chứa kết quả
    """
    benchmark = ChunkingBenchmark(language=language)
    benchmark.setup_default_chunkers()
    results = benchmark.run_benchmark()
    benchmark.print_summary()
    return results


if __name__ == "__main__":
    # Demo
    print("Running quick benchmark...")
    benchmark = ChunkingBenchmark(language='en')
    benchmark.setup_default_chunkers()
    
    # Run on a subset of datasets
    results = benchmark.run_benchmark(
        dataset_names=['technical_en', 'conversational'],
        chunker_names=['Fixed-Length (200)', 'Sentence (2)', 'Paragraph']
    )
    
    benchmark.print_summary()