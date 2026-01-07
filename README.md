# Chunking Research - RAG Text Chunking Benchmark

Benchmark framework để đánh giá các phương pháp chunking cho hệ thống RAG (Retrieval-Augmented Generation).

## 📋 Tổng quan

Project triển khai và so sánh **7 phương pháp chunking**:

| Phương pháp         | Mô tả                         | Điểm mạnh                 |
| ------------------- | ----------------------------- | ------------------------- |
| **Fixed-Length**    | Chia theo số ký tự cố định    | Đơn giản, nhanh           |
| **Sentence-Based**  | Chia theo câu (NLTK)          | Giữ nguyên câu hoàn chỉnh |
| **Paragraph-Based** | Chia theo đoạn văn            | Giữ ý nghĩa trọn vẹn      |
| **Sliding Window**  | Cửa sổ trượt với overlap      | Duy trì ngữ cảnh liên tục |
| **Semantic**        | Dựa trên embedding similarity | Chunks có ý nghĩa cao     |
| **Recursive**       | Phân cấp (LangChain)          | Tự động điều chỉnh        |
| **Graph-Based**     | Đồ thị thực thể (spaCy)       | Tốt cho dữ liệu liên kết  |

## 🚀 Cài đặt

```bash
# Clone project
git clone <repo-url>
cd chunking

# Tạo virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Cài đặt dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Dependencies bổ sung (Optional)

```bash
# Cho Graph-Based Chunking
python -m spacy download en_core_web_sm
```

## 📖 Sử dụng

### Quick Start

```bash
# Xem hướng dẫn
python main.py

# Quick test (nhanh)
python main.py --mode quick

# Full benchmark
python main.py --mode full

# Custom experiment (interactive)
python main.py --mode custom
```

### Command Line Options

```bash
python main.py --mode <mode> --language <lang> --output <dir>

Options:
  --mode      full | quick | custom   (default: full)
  --language  en | vi                 (default: en)
  --output    Output directory        (default: ./benchmark_results)
  --no-csv    Skip CSV export
  --no-viz    Skip visualizations
```

### Ví dụ

```bash
# Benchmark tiếng Việt
python main.py --mode full --language vi

# Chỉ export CSV, không visualization
python main.py --mode full --no-viz

# Output tùy chỉnh
python main.py --mode full --output ./my_results
```

## 📊 Metrics đánh giá

| Metric                  | Trọng số | Mô tả                                                |
| ----------------------- | -------- | ---------------------------------------------------- |
| **Boundary Quality**    | 40%      | Chất lượng ranh giới (không cắt ngang câu/từ)        |
| **Coherence**           | 25%      | Tính mạch lạc bên trong chunk                        |
| **Information Density** | 20%      | Mật độ thông tin (lexical diversity, entity density) |
| **Boundary Penalty**    | 15%      | Phạt cho ranh giới xấu                               |

## 📁 Cấu trúc Project

```
chunking/
├── main.py                 # Entry point
├── requirements.txt        # Dependencies
├── Research_chunking.md    # Tài liệu nghiên cứu
├── chunkers/
│   ├── base.py            # Abstract base class
│   ├── traditional.py     # Fixed, Sentence, Paragraph
│   └── advanced.py        # Sliding, Semantic, Recursive, Graph
├── metrics/
│   ├── coherence.py       # Coherence evaluation (BGE-M3)
│   ├── boundary.py        # Boundary quality (Regex)
│   ├── information.py     # Information density (NLTK)
│   └── evaluator.py       # Combined evaluator
├── datasets/
│   ├── samples.py         # Sample texts (EN/VI)
│   └── loader.py          # Data loader
└── benchmark/
    ├── runner.py          # Benchmark runner
    └── visualizer.py      # Charts & visualizations
```

## 📈 Output

Sau khi chạy benchmark, folder output sẽ chứa:

- `benchmark_results.csv` - Raw data
- `01_overall_comparison.png` - So sánh tổng quan
- `02-05_heatmap_*.png` - Heatmaps cho mỗi metric
- `06-XX_radar_*.png` - Radar charts per dataset
- `99_metrics_breakdown.png` - Chi tiết breakdown

## 🔧 Tùy chỉnh

### Thêm chunker mới

```python
from chunkers.base import BaseChunker

class MyChunker(BaseChunker):
    def __init__(self, my_param=100):
        super().__init__(my_param=my_param)
        self.my_param = my_param

    def chunk(self, text: str) -> List[str]:
        # Your logic here
        return chunks
```

### Thêm dataset mới

Sửa file `datasets/samples.py`:

```python
MY_TEXT = """Your sample text here..."""

DATASETS['my_dataset'] = {
    'name': 'My Dataset',
    'text': MY_TEXT,
    'language': 'en',
    'characteristics': 'Description'
}
```

## 📚 Tài liệu tham khảo

1. [Pinecone - Chunking Strategies](https://www.pinecone.io/learn/chunking-strategies/)
2. [IBM - Agentic Chunking](https://www.ibm.com/think/topics/agentic-chunking)
3. [Stack Overflow - Chunking in RAG](https://stackoverflow.blog/2024/12/27/breaking-up-is-hard-to-do-chunking-in-rag-applications/)
4. [Chroma Research - Evaluating Chunking](https://research.trychroma.com/evaluating-chunking)
5. [Microsoft - RAG Chunking Phase](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-chunking-phase)

## 📝 License

MIT License
