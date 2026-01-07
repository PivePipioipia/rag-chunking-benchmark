import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')


class BenchmarkVisualizer:
    """Class để tạo visualizations cho benchmark results"""
    
    def __init__(self, results: Dict, summary: Dict):
        """
        Args:
            results: Kết quả từ ChunkingBenchmark.results
            summary: Summary từ ChunkingBenchmark.get_summary()
        """
        self.results = results
        self.summary = summary
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
    
    def plot_overall_comparison(self, save_path: Optional[str] = None):
        """
        Vẽ biểu đồ so sánh overall scores
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Bar chart - Average scores by chunker
        chunkers = list(self.summary['chunkers'].keys())
        avg_scores = [self.summary['chunkers'][c]['avg_score'] for c in chunkers]
        wins = [self.summary['chunkers'][c]['wins'] for c in chunkers]
        
        # Sort by score
        sorted_indices = sorted(range(len(avg_scores)), key=lambda i: avg_scores[i], reverse=True)
        chunkers_sorted = [chunkers[i] for i in sorted_indices]
        scores_sorted = [avg_scores[i] for i in sorted_indices]
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(chunkers_sorted)))
        bars = ax1.barh(chunkers_sorted, scores_sorted, color=colors, edgecolor='black', alpha=0.8)
        
        ax1.set_xlabel('Average Overall Score', fontweight='bold')
        ax1.set_title('Chunking Methods - Average Performance', fontweight='bold', fontsize=14)
        ax1.set_xlim(0, 1)
        ax1.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, scores_sorted)):
            ax1.text(score + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{score:.3f}', va='center', fontsize=9)
        
        # 2. Wins per dataset
        wins_sorted = [wins[i] for i in sorted_indices]
        bars2 = ax2.barh(chunkers_sorted, wins_sorted, color=colors, edgecolor='black', alpha=0.8)
        
        ax2.set_xlabel('Number of Wins', fontweight='bold')
        ax2.set_title('Best Performance Count by Dataset', fontweight='bold', fontsize=14)
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for bar, win in zip(bars2, wins_sorted):
            if win > 0:
                ax2.text(win + 0.1, bar.get_y() + bar.get_height()/2, 
                        str(win), va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.show()
    
    def plot_heatmap(self, metric: str = 'overall_score', save_path: Optional[str] = None):
        """
        Vẽ heatmap so sánh methods vs datasets
        
        Args:
            metric: 'overall_score', 'coherence', 'boundary', 'information_density'
        """
        # Prepare data
        datasets = list(self.results.keys())
        chunkers = list(next(iter(self.results.values())).keys())
        
        matrix = []
        for dataset in datasets:
            row = []
            for chunker in chunkers:
                result = self.results[dataset][chunker]
                
                if not result.get('success', False):
                    row.append(0.0)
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
                
                row.append(value)
            matrix.append(row)
        
        matrix = np.array(matrix)
        
        # Plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks
        ax.set_xticks(np.arange(len(chunkers)))
        ax.set_yticks(np.arange(len(datasets)))
        ax.set_xticklabels(chunkers, rotation=45, ha='right')
        ax.set_yticklabels(datasets)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Score', rotation=270, labelpad=20, fontweight='bold')
        
        # Add values in cells
        for i in range(len(datasets)):
            for j in range(len(chunkers)):
                text = ax.text(j, i, f'{matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        metric_titles = {
            'overall_score': 'Overall Quality Score',
            'coherence': 'Coherence Score',
            'boundary': 'Boundary Quality Score',
            'information_density': 'Information Density Score'
        }
        
        ax.set_title(f'Heatmap: {metric_titles.get(metric, metric)}', 
                    fontweight='bold', fontsize=14, pad=20)
        ax.set_xlabel('Chunking Method', fontweight='bold')
        ax.set_ylabel('Dataset', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.show()
    
    def plot_radar_chart(self, dataset_name: str, chunkers: Optional[List[str]] = None, 
                        save_path: Optional[str] = None):
        """
        Vẽ radar chart so sánh các metrics của chunkers trên một dataset
        
        Args:
            dataset_name: Tên dataset
            chunkers: List tên chunkers (None = tất cả)
        """
        if dataset_name not in self.results:
            print(f"Dataset {dataset_name} not found")
            return
        
        dataset_results = self.results[dataset_name]
        
        if chunkers is None:
            chunkers = list(dataset_results.keys())
        
        # Metrics to compare
        metrics = ['Coherence', 'Boundary', 'Info Density']
        
        # Number of variables
        num_vars = len(metrics)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(chunkers)))
        
        for i, chunker_name in enumerate(chunkers):
            if chunker_name not in dataset_results:
                continue
            
            result = dataset_results[chunker_name]
            
            if not result.get('success', False):
                continue
            
            values = [
                result['coherence']['overall_score'],
                result['boundary']['boundary_score'],
                result['information_density']['overall_density_score']
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=chunker_name, color=colors[i])
            ax.fill(angles, values, alpha=0.15, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.7)
        
        ax.set_title(f'Radar Chart: {dataset_name}', 
                    fontweight='bold', fontsize=14, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_breakdown(self, save_path: Optional[str] = None):
        """
        Vẽ breakdown của các metrics components
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Collect data
        datasets = list(self.results.keys())
        chunkers = list(next(iter(self.results.values())).keys())
        
        metrics_data = {
            'coherence': [],
            'boundary': [],
            'info_density': [],
            'num_chunks': []
        }
        
        labels = []
        
        for dataset in datasets:
            for chunker in chunkers:
                result = self.results[dataset][chunker]
                
                if not result.get('success', False):
                    continue
                
                labels.append(f"{dataset}\n{chunker}")
                metrics_data['coherence'].append(result['coherence']['overall_score'])
                metrics_data['boundary'].append(result['boundary']['boundary_score'])
                metrics_data['info_density'].append(result['information_density']['overall_density_score'])
                metrics_data['num_chunks'].append(result['basic']['num_chunks'])
        
        # Plot 1: Coherence
        axes[0, 0].bar(range(len(labels)), metrics_data['coherence'], color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Coherence Score', fontweight='bold')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].grid(axis='y', alpha=0.3)
        axes[0, 0].axhline(y=np.mean(metrics_data['coherence']), color='r', linestyle='--', 
                          label=f"Avg: {np.mean(metrics_data['coherence']):.3f}")
        axes[0, 0].legend()
        
        # Plot 2: Boundary
        axes[0, 1].bar(range(len(labels)), metrics_data['boundary'], color='lightcoral', alpha=0.7)
        axes[0, 1].set_title('Boundary Quality', fontweight='bold')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(axis='y', alpha=0.3)
        axes[0, 1].axhline(y=np.mean(metrics_data['boundary']), color='r', linestyle='--',
                          label=f"Avg: {np.mean(metrics_data['boundary']):.3f}")
        axes[0, 1].legend()
        
        # Plot 3: Information Density
        axes[1, 0].bar(range(len(labels)), metrics_data['info_density'], color='lightgreen', alpha=0.7)
        axes[1, 0].set_title('Information Density', fontweight='bold')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].grid(axis='y', alpha=0.3)
        axes[1, 0].axhline(y=np.mean(metrics_data['info_density']), color='r', linestyle='--',
                          label=f"Avg: {np.mean(metrics_data['info_density']):.3f}")
        axes[1, 0].legend()
        
        # Plot 4: Number of Chunks
        axes[1, 1].bar(range(len(labels)), metrics_data['num_chunks'], color='plum', alpha=0.7)
        axes[1, 1].set_title('Number of Chunks Generated', fontweight='bold')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].grid(axis='y', alpha=0.3)
        axes[1, 1].axhline(y=np.mean(metrics_data['num_chunks']), color='r', linestyle='--',
                          label=f"Avg: {np.mean(metrics_data['num_chunks']):.1f}")
        axes[1, 1].legend()
        
        # Hide x-axis labels (too many)
        for ax in axes.flat:
            ax.set_xticks([])
        
        plt.suptitle('Metrics Breakdown Across All Experiments', 
                    fontweight='bold', fontsize=16, y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        plt.show()
    
    def create_full_report(self, output_dir: str = './benchmark_results'):
        """
        Tạo full report với tất cả visualizations
        
        Args:
            output_dir: Thư mục để lưu các plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("=" * 80)
        print("GENERATING FULL BENCHMARK REPORT")
        print("=" * 80)
        
        print("\n1. Overall Comparison...")
        self.plot_overall_comparison(save_path=f"{output_dir}/01_overall_comparison.png")
        
        print("\n2. Overall Score Heatmap...")
        self.plot_heatmap('overall_score', save_path=f"{output_dir}/02_heatmap_overall.png")
        
        print("\n3. Coherence Heatmap...")
        self.plot_heatmap('coherence', save_path=f"{output_dir}/03_heatmap_coherence.png")
        
        print("\n4. Boundary Heatmap...")
        self.plot_heatmap('boundary', save_path=f"{output_dir}/04_heatmap_boundary.png")
        
        print("\n5. Information Density Heatmap...")
        self.plot_heatmap('information_density', save_path=f"{output_dir}/05_heatmap_density.png")
        
        print("\n6. Radar Charts...")
        for i, dataset_name in enumerate(self.results.keys(), 6):
            print(f"   - {dataset_name}")
            self.plot_radar_chart(dataset_name, save_path=f"{output_dir}/{i:02d}_radar_{dataset_name}.png")
        
        print("\n7. Metrics Breakdown...")
        self.plot_metrics_breakdown(save_path=f"{output_dir}/99_metrics_breakdown.png")
        
        print("\n" + "=" * 80)
        print(f"✓ Full report generated in: {output_dir}")
        print("=" * 80)

def visualize_results(results: Dict, summary: Dict, output_dir: str = './benchmark_results'):
    """
    Convenience function để tạo visualizations
    
    Args:
        results: Results từ ChunkingBenchmark
        summary: Summary từ ChunkingBenchmark.get_summary()
        output_dir: Thư mục output
    """
    visualizer = BenchmarkVisualizer(results, summary)
    visualizer.create_full_report(output_dir)


if __name__ == "__main__":
    # Demo (requires results from benchmark)
    print("This module requires results from ChunkingBenchmark")
    print("Run benchmark/runner.py first to generate results")