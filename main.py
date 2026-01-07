import argparse
import sys
from benchmark.runner import ChunkingBenchmark
from benchmark.visualizer import BenchmarkVisualizer


def run_full_benchmark(language='en', output_dir='./benchmark_results', export_csv=True):
    """
    Chạy full benchmark với tất cả datasets và chunkers
    
    Args:
        language: 'en' hoặc 'vi'
        output_dir: Thư mục để lưu kết quả
        export_csv: Có export CSV không
    """

    print("CHUNKING RESEARCH - FULL BENCHMARK")
    print(f"Language: {language}")
    print(f"Output directory: {output_dir}")
    
    # Initialize benchmark
    benchmark = ChunkingBenchmark(language=language)
    benchmark.setup_default_chunkers()
    
    # Run benchmark
    results = benchmark.run_benchmark()
    
    # Get summary
    summary = benchmark.get_summary()
    
    # Print summary
    benchmark.print_summary()
    
    # Export CSV
    if export_csv:
        csv_path = f"{output_dir}/benchmark_results.csv"
        benchmark.export_to_csv(csv_path)
    
    # Create visualizations
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)
    
    visualizer = BenchmarkVisualizer(results, summary)
    visualizer.create_full_report(output_dir)
    
    print("✓ BENCHMARK COMPLETED SUCCESSFULLY")
    print(f"\nResults saved to: {output_dir}")
    print("Files generated:")
    print("  • benchmark_results.csv - Raw data")
    print("  • 01_overall_comparison.png - Overall performance")
    print("  • 02-05_heatmap_*.png - Heatmaps for each metric")
    print("  • 06-XX_radar_*.png - Radar charts per dataset")
    print("  • 99_metrics_breakdown.png - Detailed breakdown")
    
    return results, summary


def run_quick_test(language='en'):
    """
    Chạy quick test với subset nhỏ để test code
    """
    print("=" * 80)
    print("QUICK TEST MODE")
    print("=" * 80)
    
    benchmark = ChunkingBenchmark(language=language)
    
    # Only use basic chunkers
    from chunkers.traditional import FixedLengthChunker, SentenceChunker, ParagraphChunker
    
    benchmark.chunkers = {
        'Fixed-Length': FixedLengthChunker(chunk_size=200),
        'Sentence': SentenceChunker(sentences_per_chunk=2),
        'Paragraph': ParagraphChunker()
    }
    
    # Run on limited datasets
    if language == 'en':
        datasets = ['technical_en', 'conversational']
    else:
        datasets = ['legal', 'technical_vi']
    
    results = benchmark.run_benchmark(dataset_names=datasets)
    benchmark.print_summary()
    
    return results


def run_custom_experiment():
    """
    Chạy custom experiment với user input
    """
    print("=" * 80)
    print("CUSTOM EXPERIMENT MODE")
    print("=" * 80)
    
    # Get language
    language = input("Enter language (en/vi) [en]: ").strip() or 'en'
    
    # Initialize
    benchmark = ChunkingBenchmark(language=language)
    benchmark.setup_default_chunkers()
    
    # Show available options
    print("\nAvailable datasets:")
    datasets = benchmark.data_loader.list_available()
    for i, ds in enumerate(datasets, 1):
        print(f"  {i}. {ds}")
    
    print("\nAvailable chunkers:")
    chunkers = list(benchmark.chunkers.keys())
    for i, ch in enumerate(chunkers, 1):
        print(f"  {i}. {ch}")
    
    # Get selections
    print("\nSelect datasets (comma-separated numbers, or 'all'): ", end='')
    ds_input = input().strip()
    
    if ds_input.lower() == 'all':
        selected_datasets = datasets
    else:
        ds_indices = [int(x.strip()) - 1 for x in ds_input.split(',')]
        selected_datasets = [datasets[i] for i in ds_indices]
    
    print("Select chunkers (comma-separated numbers, or 'all'): ", end='')
    ch_input = input().strip()
    
    if ch_input.lower() == 'all':
        selected_chunkers = chunkers
    else:
        ch_indices = [int(x.strip()) - 1 for x in ch_input.split(',')]
        selected_chunkers = [chunkers[i] for i in ch_indices]
    
    # Run
    results = benchmark.run_benchmark(
        dataset_names=selected_datasets,
        chunker_names=selected_chunkers
    )
    
    benchmark.print_summary()
    
    # visualization
    viz = input("\nCreate visualizations? (y/n) [y]: ").strip().lower()
    if viz != 'n':
        output_dir = input("Output directory [./custom_results]: ").strip() or './custom_results'
        summary = benchmark.get_summary()
        visualizer = BenchmarkVisualizer(results, summary)
        visualizer.create_full_report(output_dir)
        print(f"\n✓ Visualizations saved to {output_dir}")
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Chunking Research Benchmark - Comprehensive evaluation of text chunking methods'
    )
    
    parser.add_argument(
        '--mode',
        choices=['full', 'quick', 'custom'],
        default='full',
        help='Benchmark mode: full (all tests), quick (fast test), custom (interactive)'
    )
    
    parser.add_argument(
        '--language',
        choices=['en', 'vi'],
        default='en',
        help='Language for evaluation (en=English, vi=Vietnamese)'
    )
    
    parser.add_argument(
        '--output',
        default='./benchmark_results',
        help='Output directory for results and visualizations'
    )
    
    parser.add_argument(
        '--no-csv',
        action='store_true',
        help='Skip CSV export'
    )
    
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Skip visualizations'
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'full':
            run_full_benchmark(
                language=args.language,
                output_dir=args.output,
                export_csv=not args.no_csv
            )
        
        elif args.mode == 'quick':
            run_quick_test(language=args.language)
        
        elif args.mode == 'custom':
            run_custom_experiment()
        
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 80)
        print("CHUNKING RESEARCH BENCHMARK")
        print("=" * 80)
        print("\nQuick start options:")
        print("  1. Full benchmark (all datasets & methods):")
        print("     python main.py --mode full")
        print("\n  2. Quick test (fast, limited scope):")
        print("     python main.py --mode quick")
        print("\n  3. Custom experiment (interactive):")
        print("     python main.py --mode custom")
        print("\n  4. Vietnamese language:")
        print("     python main.py --language vi")
        print("\nFor more options, run: python main.py --help")
        print("=" * 80)
    else:
        main()