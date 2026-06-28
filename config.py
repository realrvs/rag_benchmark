import os
from dotenv import load_dotenv
from pathlib import Path

BASE_DIR = Path(__file__).parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

class Config:
    # Yandex Cloud
    YC_FOLDER_ID = os.getenv("YC_FOLDER_ID")
    YC_API_KEY = os.getenv("YC_API_KEY")
    
    # Модели эмбеддингов
    EMBEDDING_QUERY_MODEL = "text-search-query"
    EMBEDDING_DOC_MODEL = "text-search-doc"
    
    # Модель генерации
    GENERATION_MODEL = "yandexgpt-lite"  # или "yandexgpt-pro"
    
    # Параметры RAG (оптимизированы для ТЗ)
    CHUNK_SIZE = 800          # Увеличил для сохранения смысла разделов
    CHUNK_OVERLAP = 100       # Больше перекрытия для связности
    TOP_K = 5                 # Количество возвращаемых чанков
    
    # Дополнительные параметры для сложных документов
    ENABLE_METADATA = True    # Сохранять метаданные (номера страниц, разделы)
    USE_HIERARCHICAL = True   # Использовать иерархическую разбивку
    
    # Пути
    DATA_DIR = os.path.join(BASE_DIR, "data")
    INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")