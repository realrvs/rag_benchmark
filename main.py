import os
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from config import Config
from embedding import YandexEmbedder
from index import VectorIndex
from generator import AnswerGenerator
from metrics import RAGMetrics
from table_parser import TableParser  # <-- НОВЫЙ ИМПОРТ


class RAGBenchmark:
    def __init__(self):
        print("🔧 Инициализация RAGBenchmark...")
        self.embedder = YandexEmbedder()
        self.generator = AnswerGenerator()
        self.index = None
        self.metrics = RAGMetrics()
        self.chunk_metadata = []
        self.table_parser = TableParser()  # <-- НОВЫЙ ПАРСЕР
        print("✅ RAGBenchmark инициализирован")
    
    # ========== ОЧИСТКА ТЕКСТА ==========
    def clean_pdf_text(self, text: str) -> str:
        """
        Очистка текста из PDF от мусорных символов и нормализация.
        Сохраняет номера страниц и заголовки.
        """
        # Удаляем управляющие символы (кроме \n и \t)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        
        # Удаляем повторяющиеся пробелы
        text = re.sub(r' +', ' ', text)
        
        # Нормализуем переносы строк
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Удаляем строки "===== Page X ====="
        text = re.sub(r'={5,}\s*Page\s*\d+\s*={5,}', '', text)
        
        # Удаляем строки с "Передан через Диадок"
        text = re.sub(r'Передан через Диадок.*', '', text)
        
        # Удаляем длинные UUID-идентификаторы
        text = re.sub(r'\b[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\b', '', text)
        
        # Удаляем длинные цифровые последовательности (> 10 цифр)
        text = re.sub(r'\b\d{10,}\b', '', text)
        
        # Удаляем строки с "Страница X из Y"
        text = re.sub(r'Страница\s+\d+\s+из\s+\d+', '', text)
        
        # Нормализуем пробелы и пустые строки
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    # ========== ИЗВЛЕЧЕНИЕ СТРУКТУРЫ ==========
    def extract_sections(self, text: str) -> List[Dict]:
        """
        Извлекает разделы и подразделы из текста ТЗ.
        Возвращает список словарей с метаданными.
        """
        sections = []
        lines = text.split('\n')
        
        current_section = None
        current_subsection = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Поиск заголовков разделов (например, "1.3. Цель выполнения работ")
            match = re.match(r'^(\d+\.\d+\.?\d*)\s+(.+)', line)
            if match:
                level = match.group(1)
                title = match.group(2).strip()
                
                # Определяем уровень вложенности
                dot_count = level.count('.')
                
                if dot_count == 1:  # Основной раздел
                    current_section = {'title': title, 'number': level, 'content': []}
                    sections.append(current_section)
                elif dot_count >= 2:  # Подраздел
                    current_subsection = {'title': title, 'number': level}
                    if current_section:
                        current_section['subsections'] = current_section.get('subsections', [])
                        current_section['subsections'].append(current_subsection)
            else:
                # Если строка не заголовок, добавляем как часть текущего раздела
                if current_section:
                    if 'content' not in current_section:
                        current_section['content'] = []
                    current_section['content'].append(line)
        
        return sections
    
    # ========== ЗАГРУЗКА ДОКУМЕНТОВ ==========
    def load_documents(self, data_dir: str) -> List[Dict]:
        """
        Загрузка документов из папки с сохранением метаданных.
        Возвращает список словарей с ключами 'text', 'source', 'page_count'.
        """
        print(f"📂 Загрузка документов из {data_dir}...")
        documents = []
        data_path = Path(data_dir)
        
        if not data_path.exists():
            print(f"⚠️ Папка {data_dir} не найдена. Создаю...")
            data_path.mkdir(parents=True, exist_ok=True)
            return []
        
        for file_path in data_path.iterdir():
            try:
                if file_path.suffix in ['.txt', '.md']:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    documents.append({
                        'text': text,
                        'source': file_path.name,
                        'type': 'text'
                    })
                    print(f"📄 Загружен: {file_path.name}")
                    
                elif file_path.suffix == '.pdf':
                    try:
                        from pypdf import PdfReader
                        reader = PdfReader(file_path)
                        text = ""
                        print(f"📄 Чтение PDF: {file_path.name} ({len(reader.pages)} страниц)")
                        
                        for i, page in enumerate(reader.pages):
                            page_text = page.extract_text()
                            text += page_text
                            if (i + 1) % 5 == 0:
                                print(f"  Обработано страниц: {i+1}/{len(reader.pages)}")
                        
                        # Очищаем текст
                        cleaned_text = self.clean_pdf_text(text)
                        
                        documents.append({
                            'text': cleaned_text,
                            'source': file_path.name,
                            'type': 'pdf',
                            'page_count': len(reader.pages)
                        })
                        print(f"✅ Загружен PDF: {file_path.name} ({len(cleaned_text)} символов)")
                        
                    except ImportError:
                        print(f"⚠️ Для чтения PDF установите pypdf: pip install pypdf")
                    except Exception as e:
                        print(f"❌ Ошибка чтения PDF {file_path.name}: {e}")
                else:
                    print(f"⏩ Пропущен: {file_path.name} (неподдерживаемый формат)")
            except Exception as e:
                print(f"❌ Ошибка загрузки {file_path.name}: {e}")
        
        print(f"📄 Итого загружено: {len(documents)} документов")
        return documents
    
    # ========== РАЗБИВКА НА ЧАНКИ (С ТАБЛИЦАМИ) ==========
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Разбивка документов на чанки с сохранением метаданных.
        Дополнительно извлекает таблицы и добавляет их как отдельные чанки.
        """
        print(f"✂️ Разбивка {len(documents)} документов на чанки...")
        
        if not documents:
            print("❌ Нет документов для разбивки")
            return []
        
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            print("✅ LangChain text splitters загружены")
        except ImportError:
            print("❌ Установите langchain-text-splitters: pip install langchain-text-splitters")
            return []
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=[
                "\n\n",          # Разделы
                "\n",            # Строки
                "2.", "3.", "4.", # Нумерация разделов
                ". ", "! ", "? ", # Предложения
                ", ", " ", ""    # Слова
            ]
        )
        
        all_chunks = []
        chunk_id = 0
        
        for i, doc in enumerate(documents):
            text = doc.get('text', '')
            source = doc.get('source', f'Документ_{i+1}')
            
            if not text:
                continue
            
            try:
                # 1. ИЗВЛЕКАЕМ ТАБЛИЦЫ
                print(f"  📊 Поиск таблиц в {source}...")
                parsed_tables = self.table_parser.parse_document(text)
                tables = parsed_tables.get('tables', [])
                
                # Добавляем таблицы как отдельные чанки
                for table_data in tables:
                    # Преобразуем таблицу в текст
                    table_text = self._table_to_text(table_data)
                    
                    if table_text:
                        all_chunks.append({
                            'text': table_text,
                            'source': source,
                            'chunk_id': chunk_id,
                            'doc_index': i,
                            'type': 'table',
                            'table_caption': table_data.get('caption', 'Без названия'),
                            'table_type': table_data.get('type', 'unknown'),
                            'row_count': table_data.get('row_count', 0),
                            'col_count': table_data.get('col_count', 0)
                        })
                        chunk_id += 1
                
                print(f"    ✅ Найдено таблиц: {len(tables)}")
                
                # 2. РАЗБИВАЕМ ОСТАЛЬНОЙ ТЕКСТ НА ЧАНКИ
                # (исключаем уже обработанные таблицы)
                text_without_tables = self._remove_tables_from_text(text)
                doc_chunks = splitter.split_text(text_without_tables)
                
                for chunk in doc_chunks:
                    if chunk.strip():
                        all_chunks.append({
                            'text': chunk,
                            'source': source,
                            'chunk_id': chunk_id,
                            'doc_index': i,
                            'type': 'text',
                            'has_structure': len(self.extract_sections(chunk)) > 0
                        })
                        chunk_id += 1
                
                print(f"    ✅ Текстовых чанков: {len(doc_chunks)}")
                
            except Exception as e:
                print(f"  ❌ Ошибка разбивки {source}: {e}")
                import traceback
                traceback.print_exc()
        
        # Сохраняем метаданные
        self.chunk_metadata = all_chunks
        
        print(f"🧩 Всего создано: {len(all_chunks)} чанков")
        return all_chunks
    
    def _table_to_text(self, table_data: Dict) -> str:
        """
        Преобразует таблицу из JSON в читаемый текст.
        """
        lines = []
        
        caption = table_data.get('caption', '')
        headers = table_data.get('headers', [])
        rows = table_data.get('rows', [])
        table_type = table_data.get('type', 'unknown')
        
        # Заголовок
        if caption:
            lines.append(f"[ТАБЛИЦА: {caption}]")
        else:
            lines.append(f"[ТАБЛИЦА (тип: {table_type})]")
        
        # Заголовки колонок
        if headers:
            lines.append("  " + " | ".join(headers))
            lines.append("  " + "-" * 40)
        
        # Данные
        for row in rows[:20]:  # Ограничиваем длину таблицы для RAG
            clean_row = [str(cell).strip() for cell in row if str(cell).strip()]
            if clean_row:
                lines.append("  " + " | ".join(clean_row))
        
        if len(rows) > 20:
            lines.append(f"  ... и еще {len(rows) - 20} строк")
        
        return "\n".join(lines)
    
    def _remove_tables_from_text(self, text: str) -> str:
        """
        Удаляет HTML-теги таблиц из текста.
        """
        # Удаляем таблицы в HTML-тегах
        text = re.sub(r'<table>.*?</table>', '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Удаляем Markdown-подобные таблицы
        lines = text.split('\n')
        cleaned_lines = []
        in_table = False
        
        for line in lines:
            # Если строка похожа на таблицу с пайпами
            if '|' in line and line.count('|') >= 2:
                in_table = True
                continue
            # Если это разделительная строка
            if in_table and line.strip().startswith('---'):
                continue
            # Выход из таблицы
            if in_table and line.strip() and '|' not in line:
                in_table = False
                cleaned_lines.append(line)
            elif not in_table:
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    # ========== ПОСТРОЕНИЕ ИНДЕКСА ==========
    def build_index(self, chunks: List[Dict]) -> Optional[VectorIndex]:
        """
        Построение индекса из чанков.
        """
        print(f"🏗️ Построение индекса для {len(chunks)} чанков...")
        
        if not chunks:
            print("❌ Нет чанков для индексации")
            return None
        
        # Извлекаем тексты для векторизации
        texts = [chunk['text'] for chunk in chunks]
        
        try:
            print("📤 Отправка документов на векторизацию...")
            embeddings = self.embedder.embed_documents(texts)
            print(f"✅ Получено {len(embeddings)} эмбеддингов")
            
            if not embeddings:
                print("❌ Не удалось получить эмбеддинги")
                return None
            
            dimension = len(embeddings[0])
            print(f"📐 Размерность эмбеддингов: {dimension}")
            
            self.index = VectorIndex(dimension)
            self.index.add_documents(embeddings, texts)
            
            print(f"✅ Индекс построен. Количество векторов: {self.index.index.ntotal}")
            return self.index
            
        except Exception as e:
            print(f"❌ Ошибка построения индекса: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    # ========== ПОИСК ==========
    def retrieve(self, query: str, k: int = None) -> List[Dict]:
        """
        Поиск релевантных документов.
        """
        if self.index is None:
            print("❌ Индекс не построен")
            return []
        
        if k is None:
            k = Config.TOP_K
        
        try:
            query_embedding = self.embedder.embed_query(query)
            results = self.index.search(query_embedding, k)
            return results
        except Exception as e:
            print(f"❌ Ошибка поиска: {e}")
            return []
    
    # ========== ГЕНЕРАЦИЯ ОТВЕТА ==========
    def answer(self, query: str) -> Dict:
        """
        Полный цикл: поиск + генерация.
        """
        # 1. Поиск
        retrieved = self.retrieve(query)
        
        # 2. Генерация
        try:
            answer = self.generator.generate(query, retrieved)
        except Exception as e:
            answer = f"Ошибка генерации: {e}"
        
        return {
            'query': query,
            'retrieved_docs': retrieved,
            'answer': answer
        }
    
    # ========== ЗАПУСК БЕНЧМАРКА ==========
    def run_benchmark(self, queries: List[str], ground_truth: List[List[int]] = None):
        """
        Запуск бенчмарка с оценкой.
        """
        if not queries:
            print("❌ Нет тестовых запросов")
            return []
        
        print(f"🚀 Запуск бенчмарка ({len(queries)} запросов)...")
        results = []
        all_retrieved = []
        
        for i, query in enumerate(tqdm(queries, desc="Обработка запросов")):
            # Поиск
            retrieved = self.retrieve(query)
            all_retrieved.append(retrieved)
            
            # Генерация
            answer = self.generator.generate(query, retrieved)
            
            results.append({
                'query': query,
                'retrieved': [
                    {
                        'text': r['text'][:300],
                        'score': r['score'],
                        'index': r.get('index', -1)
                    } for r in retrieved[:3]
                ],
                'answer': answer
            })
        
        # Оценка качества, если есть ground_truth
        if ground_truth and all_retrieved:
            try:
                metrics = self.metrics.evaluate_retrieval(queries, all_retrieved, ground_truth)
                print("\n📊 Метрики:")
                for k, v in metrics.items():
                    print(f"  {k}: {v:.4f}")
            except Exception as e:
                print(f"⚠️ Ошибка вычисления метрик: {e}")
        
        # Сохраняем результаты
        try:
            with open("benchmark_results.json", "w", encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print("\n💾 Результаты сохранены в benchmark_results.json")
        except Exception as e:
            print(f"⚠️ Ошибка сохранения результатов: {e}")
        
        return results


# ========== ОСНОВНАЯ ФУНКЦИЯ ==========
def main():
    """Основной пайплайн"""
    print("=" * 60)
    print("🧪 RAG Benchmark с YandexGPT (с поддержкой таблиц)")
    print("=" * 60)
    
    # Инициализация
    benchmark = RAGBenchmark()
    
    # 1. Загрузка документов
    print(f"\n📁 Проверка папки: {Config.DATA_DIR}")
    if not os.path.exists(Config.DATA_DIR):
        os.makedirs(Config.DATA_DIR)
        print(f"\n⚠️ Папка {Config.DATA_DIR} создана.")
        print("   Добавьте .txt или .pdf файлы в папку data/ и запустите снова.")
        return
    
    raw_docs = benchmark.load_documents(Config.DATA_DIR)
    if not raw_docs:
        print("\n⚠️ Нет документов для обработки.")
        print("   Добавьте .txt или .pdf файлы в папку data/ и запустите снова.")
        return
    
    # 2. Разбивка на чанки (с таблицами)
    print("\n" + "=" * 60)
    chunks = benchmark.chunk_documents(raw_docs)
    if not chunks:
        print("❌ Не удалось создать чанки")
        return
    
    # 3. Построение индекса
    print("\n" + "=" * 60)
    index = benchmark.build_index(chunks)
    if index is None:
        print("❌ Не удалось построить индекс")
        return
    
    # 4. Сохранение индекса
    print("\n" + "=" * 60)
    try:
        index.save(Config.INDEX_PATH)
        print("✅ Индекс сохранен")
    except Exception as e:
        print(f"⚠️ Ошибка сохранения индекса: {e}")
    
    # 5. Тестовые запросы (адаптированы под ТЗ)
    test_queries = [
        "Каковы цели и задачи проекта по доработке АИСУЗ?",
        "Какие требования к интеграции с ЕИС и внешними ЭТП?",
        "Какие требования к защите информации и информационной безопасности?",
        "Какие сервисы должны быть реализованы в системе?",
        "Какие требования к сервису «База знаний»?",
        "Какие операционные системы и СУБД поддерживаются?",
        "Каковы требования к резервному копированию и восстановлению?",
        "Какие этапы работ предусмотрены и какие отчетные документы?",
        "Кто является заказчиком и функциональным заказчиком?",
        "Какие требования к надежности и доступности системы?"
    ]
    
    # 6. Запуск бенчмарка
    print("\n" + "=" * 60)
    results = benchmark.run_benchmark(test_queries)
    
    # 7. Вывод примеров
    print("\n" + "=" * 60)
    print("📝 Пример результатов:")
    print("=" * 60)
    
    for i, r in enumerate(results[:3]):
        print(f"\n{i+1}. Вопрос: {r['query']}")
        if r['retrieved']:
            print(f"   Топ-1 чанк (score: {r['retrieved'][0]['score']:.3f}):")
            print(f"   {r['retrieved'][0]['text'][:200]}...")
        else:
            print("   ⚠️ Релевантных чанков не найдено")
        print(f"   Ответ: {r['answer'][:200]}...")
        print("-" * 60)
    
    # 8. Сохраняем метаданные чанков для отладки
    try:
        with open("chunks_metadata.json", "w", encoding='utf-8') as f:
            table_chunks = [c for c in chunks if c.get('type') == 'table']
            text_chunks = [c for c in chunks if c.get('type') == 'text']
            
            json.dump({
                'total_chunks': len(chunks),
                'table_chunks': len(table_chunks),
                'text_chunks': len(text_chunks),
                'sample_chunks': [
                    {
                        'chunk_id': c['chunk_id'],
                        'source': c['source'],
                        'type': c.get('type', 'unknown'),
                        'text_preview': c['text'][:100]
                    } for c in chunks[:10]
                ]
            }, f, ensure_ascii=False, indent=2)
        print("\n📋 Метаданные чанков сохранены в chunks_metadata.json")
        print(f"   Всего чанков: {len(chunks)}")
        print(f"   Из них табличных: {len(table_chunks)}")
    except Exception as e:
        print(f"⚠️ Ошибка сохранения метаданных: {e}")


if __name__ == "__main__":
    main()