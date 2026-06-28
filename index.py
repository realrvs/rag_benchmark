import faiss
import numpy as np
from typing import List, Tuple
from pathlib import Path
import pickle

class VectorIndex:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # косинусная близость
        self.documents = []  # храним тексты чанков
        self.metadata = []   # храним метаданные
    
    def add_documents(self, embeddings: List[np.ndarray], texts: List[str], meta: List[dict] = None):
        """Добавление документов в индекс"""
        if meta is None:
            meta = [{} for _ in texts]
        
        embeddings_np = np.array(embeddings).astype('float32')
        # Нормализация для косинусной близости
        faiss.normalize_L2(embeddings_np)
        
        self.index.add(embeddings_np)
        self.documents.extend(texts)
        self.metadata.extend(meta)
        print(f"✅ Добавлено {len(texts)} документов. Всего: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float, dict]]:
        """Поиск похожих документов"""
        query_np = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query_np)
        
        distances, indices = self.index.search(query_np, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.documents):
                results.append({
                    'text': self.documents[idx],
                    'score': float(distances[0][i]),
                    'metadata': self.metadata[idx],
                    'index': int(idx)
                })
        return results
    
    def save(self, path: str):
        """Сохранение индекса и документов"""
        Path(path).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/documents.pkl", 'wb') as f:
            pickle.dump((self.documents, self.metadata), f)
        print(f"💾 Индекс сохранен в {path}")
    
    def load(self, path: str):
        """Загрузка индекса и документов"""
        self.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/documents.pkl", 'rb') as f:
            self.documents, self.metadata = pickle.load(f)
        print(f"📂 Индекс загружен из {path}. Документов: {self.index.ntotal}")