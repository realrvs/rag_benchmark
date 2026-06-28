from yandexcloud import SDK
from langchain_community.embeddings import YandexGPTEmbeddings
from config import Config
import numpy as np
from typing import List
import time

class YandexEmbedder:
    def __init__(self):
        print("🔧 Инициализация YandexEmbedder...")
        self.embeddings = YandexGPTEmbeddings(
            folder_id=Config.YC_FOLDER_ID,
            api_key=Config.YC_API_KEY,
            model=Config.EMBEDDING_DOC_MODEL
        )
        self.query_embeddings = YandexGPTEmbeddings(
            folder_id=Config.YC_FOLDER_ID,
            api_key=Config.YC_API_KEY,
            model=Config.EMBEDDING_QUERY_MODEL
        )
        print("✅ YandexEmbedder инициализирован")
    
    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        """Векторизация документов (чанков) с обработкой ошибок"""
        print(f"🔢 Векторизация {len(texts)} документов...")
        embeddings = []
        
        for i, text in enumerate(texts):
            try:
                # Ограничение по длине (2000 токенов у Yandex)
                if len(text) > 8000:  # примерное ограничение
                    text = text[:8000]
                
                emb = self.embeddings.embed_query(text)
                embeddings.append(emb)
                
                if (i + 1) % 5 == 0:
                    print(f"  Векторизовано: {i+1}/{len(texts)}")
                    
            except Exception as e:
                print(f"  ❌ Ошибка векторизации чанка {i+1}: {e}")
                # Добавляем нулевой вектор как заглушку
                embeddings.append(np.zeros(256))
        
        print(f"✅ Векторизация завершена: {len(embeddings)} векторов")
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Векторизация запроса"""
        try:
            print(f"🔍 Векторизация запроса: {query[:50]}...")
            return self.query_embeddings.embed_query(query)
        except Exception as e:
            print(f"❌ Ошибка векторизации запроса: {e}")
            return np.zeros(256)