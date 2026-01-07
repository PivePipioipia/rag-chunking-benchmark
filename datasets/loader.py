from typing import Dict, List, Optional
from datasets.samples import DATASETS, get_dataset, get_all_datasets

class DataLoader:
    """Class để load và quản lý datasets"""
    
    def __init__(self):
        self.datasets = get_all_datasets()
    
    def load(self, name: str) -> Dict:
        """
        Load một dataset cụ thể
        
        Args:
            name: Tên dataset
            
        Returns:
            Dictionary chứa thông tin dataset
        """
        return get_dataset(name)
    
    def load_all(self) -> Dict:
        """Load tất cả datasets"""
        return self.datasets
    
    def load_by_language(self, language: str) -> Dict:
        """
        Load datasets theo ngôn ngữ
        
        Args:
            language: 'en' hoặc 'vi'
            
        Returns:
            Dictionary chứa các datasets có ngôn ngữ tương ứng
        """
        return {
            key: dataset for key, dataset in self.datasets.items()
            if dataset['language'] == language
        }
    
    def load_by_type(self, doc_type: str) -> Dict:
        """
        Load datasets theo loại
        
        Args:
            doc_type: 'legal', 'technical', 'conversational', 'mixed'
            
        Returns:
            Dictionary chứa các datasets có loại tương ứng
        """
        return {
            key: dataset for key, dataset in self.datasets.items()
            if doc_type in key
        }
    
    def get_text(self, name: str) -> str:
        """Lấy văn bản từ dataset"""
        dataset = self.load(name)
        return dataset['text']
    
    def get_info(self, name: str) -> Dict:
        """Lấy thông tin về dataset"""
        dataset = self.load(name)
        return {
            'name': dataset['name'],
            'language': dataset['language'],
            'length': len(dataset['text']),
            'characteristics': dataset['characteristics']
        }
    
    def list_available(self) -> List[str]:
        """Liệt kê tất cả dataset có sẵn"""
        return list(self.datasets.keys())
    
    def summary(self) -> str:
        """Tạo summary về tất cả datasets"""
        lines = ["=" * 80, "DATASET SUMMARY", "=" * 80]
        
        for key, dataset in self.datasets.items():
            text = dataset['text']
            lines.extend([
                f"\n{key.upper()}:",
                f"  • Name: {dataset['name']}",
                f"  • Language: {dataset['language']}",
                f"  • Length: {len(text):,} characters",
                f"  • Characteristics: {dataset['characteristics']}"
            ])
        
        lines.append("\n" + "=" * 80)
        return "\n".join(lines)


# Convenience functions
def load_dataset(name: str) -> Dict:
    """Load một dataset"""
    loader = DataLoader()
    return loader.load(name)


def load_all_datasets() -> Dict:
    """Load tất cả datasets"""
    loader = DataLoader()
    return loader.load_all()


if __name__ == "__main__":
    # Demo
    loader = DataLoader()
    print(loader.summary())