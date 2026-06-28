"""
Модуль для парсинга таблиц из PDF-документов.
Поддерживает:
- Извлечение таблиц из текстового представления (с разделителями)
- Сохранение структуры таблиц в формате JSON
- Преобразование таблиц в читаемый текст для RAG
- Определение типа таблицы (содержание, требования, смета и т.д.)
"""

import re
import json
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum


class TableType(Enum):
    """Типы таблиц, встречающиеся в ТЗ"""
    CONTENT = "содержание"
    REQUIREMENTS = "требования"
    INTEGRATION = "интеграция"
    SPECIFICATION = "спецификация"
    COST = "смета"
    TIMELINE = "сроки"
    HARDWARE = "оборудование"
    SOFTWARE = "программное_обеспечение"
    UNKNOWN = "неизвестно"


@dataclass
class TableCell:
    """Ячейка таблицы"""
    value: str
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1


@dataclass
class Table:
    """Структура таблицы"""
    content: List[List[str]]  # Двумерный массив строк
    headers: List[str]        # Заголовки колонок (если есть)
    caption: Optional[str]    # Название таблицы
    page: Optional[int]       # Номер страницы
    table_type: TableType     # Тип таблицы
    raw_text: str             # Исходный текст
    
    def to_text(self) -> str:
        """
        Преобразует таблицу в читаемый текст для RAG.
        """
        if not self.content:
            return ""
        
        lines = []
        
        # Добавляем название таблицы
        if self.caption:
            lines.append(f"[Таблица: {self.caption}]")
        
        # Добавляем заголовки
        if self.headers:
            lines.append("  " + " | ".join(self.headers))
            lines.append("  " + "-" * 40)
        
        # Добавляем строки
        for row in self.content:
            clean_row = [str(cell).strip() for cell in row]
            if any(clean_row):  # Пропускаем пустые строки
                lines.append("  " + " | ".join(clean_row))
        
        return "\n".join(lines)
    
    def to_markdown(self) -> str:
        """
        Преобразует таблицу в Markdown-формат.
        """
        if not self.content:
            return ""
        
        lines = []
        
        if self.caption:
            lines.append(f"**{self.caption}**")
        
        # Заголовки
        if self.headers:
            lines.append("| " + " | ".join(self.headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(self.headers)) + " |")
        else:
            # Если заголовков нет, используем первую строку как заголовок
            headers = self.content[0] if self.content else []
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            self.content = self.content[1:] if len(self.content) > 1 else []
        
        # Данные
        for row in self.content:
            lines.append("| " + " | ".join(row) + " |")
        
        return "\n".join(lines)
    
    def to_json(self) -> Dict:
        """
        Возвращает таблицу в виде JSON-словаря.
        """
        return {
            'caption': self.caption,
            'headers': self.headers,
            'rows': self.content,
            'page': self.page,
            'type': self.table_type.value,
            'row_count': len(self.content),
            'col_count': len(self.content[0]) if self.content else 0
        }


class TableParser:
    """Парсер таблиц из текста PDF"""
    
    def __init__(self):
        self.tables: List[Table] = []
        
        # Регулярки для поиска таблиц
        self.table_start_patterns = [
            r'<table>',
            r'\|.*\|.*\|',  # Markdown-подобные таблицы
            r'^[А-Яа-яA-Za-z]+\s+[А-Яа-яA-Za-z]+\s+[А-Яа-яA-Za-z]+',  # Простые колонки
        ]
        
        # Паттерны для определения типа таблицы
        self.type_patterns = {
            TableType.CONTENT: [r'оглавлени', r'содержани', r'№\s*п/п'],
            TableType.REQUIREMENTS: [r'требовани', r'параметр', r'характеристик'],
            TableType.INTEGRATION: [r'интеграци', r'система', r'поток'],
            TableType.SPECIFICATION: [r'спецификаци', r'комплект', r'состав'],
            TableType.COST: [r'смет', r'стоимость', r'цена', r'руб'],
            TableType.TIMELINE: [r'срок', r'этап', r'период', r'дата'],
            TableType.HARDWARE: [r'сервер', r'CPU', r'RAM', r'HDD', r'оборудовани'],
            TableType.SOFTWARE: [r'СУБД', r'ОС', r'программн', r'ПО'],
        }
    
    def detect_table_type(self, text: str) -> TableType:
        """
        Определяет тип таблицы по тексту.
        """
        text_lower = text.lower()
        
        for table_type, patterns in self.type_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return table_type
        
        return TableType.UNKNOWN
    
    def extract_caption(self, text: str) -> Optional[str]:
        """
        Извлекает название таблицы из текста.
        """
        # Ищем "Таблица X. Название" или "Таблица №X"
        patterns = [
            r'Таблица\s*№?\s*\d+\.?\s*["«]?(.+?)["»]?',
            r'Таблица\s*\d+\.?\s*["«]?(.+?)["»]?',
            r'Табл\.\s*\d+\.?\s*["«]?(.+?)["»]?',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        return None
    
    def extract_table_from_text(self, text: str) -> Optional[Table]:
        """
        Извлекает таблицу из текста в формате HTML-тегов <table>.
        """
        # Ищем таблицу в HTML-тегах
        match = re.search(r'<table>(.*?)</table>', text, re.DOTALL | re.IGNORECASE)
        if not match:
            return None
        
        table_html = match.group(1)
        
        # Извлекаем строки
        rows = []
        row_matches = re.findall(r'<tr>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE)
        
        for row_html in row_matches:
            # Извлекаем ячейки
            cells = re.findall(r'<td[^>]*>(.*?)</td>', row_html, re.DOTALL | re.IGNORECASE)
            if cells:
                clean_cells = [re.sub(r'<[^>]+>', '', cell).strip() for cell in cells]
                rows.append(clean_cells)
        
        if not rows:
            return None
        
        # Определяем заголовки (первая строка часто является заголовком)
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        
        # Извлекаем название
        caption = self.extract_caption(text)
        
        # Определяем тип
        table_type = self.detect_table_type(text)
        
        return Table(
            content=data_rows if data_rows else rows,
            headers=headers,
            caption=caption,
            page=None,
            table_type=table_type,
            raw_text=text
        )
    
    def extract_markdown_table(self, text: str) -> Optional[Table]:
        """
        Извлекает таблицу в Markdown-подобном формате (с разделителями |).
        """
        lines = text.split('\n')
        table_lines = []
        in_table = False
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Проверяем, похоже ли на таблицу
            if '|' in line and line.count('|') >= 2:
                # Проверяем, что это не просто строка с пайпами
                cells = [c.strip() for c in line.split('|') if c.strip()]
                if len(cells) >= 2:
                    in_table = True
                    table_lines.append(line)
            elif in_table and line and not line.startswith('---'):
                # Возможно продолжение таблицы
                if '|' in line:
                    table_lines.append(line)
                else:
                    break
        
        if len(table_lines) < 2:
            return None
        
        # Парсим строки
        rows = []
        for line in table_lines:
            cells = [c.strip() for c in line.split('|') if c.strip()]
            if cells:
                rows.append(cells)
        
        if not rows:
            return None
        
        # Определяем заголовки (первая строка)
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        
        # Извлекаем название
        caption = self.extract_caption(text)
        
        # Определяем тип
        table_type = self.detect_table_type(text)
        
        return Table(
            content=data_rows if data_rows else rows,
            headers=headers,
            caption=caption,
            page=None,
            table_type=table_type,
            raw_text=text
        )
    
    def extract_simple_table(self, text: str) -> Optional[Table]:
        """
        Извлекает простую таблицу (с пробельными разделителями).
        """
        lines = text.split('\n')
        table_lines = []
        in_table = False
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Проверяем, похоже ли на таблицу с пробельными разделителями
            # (несколько колонок с выравниванием)
            parts = re.split(r'\s{2,}', line)
            if len(parts) >= 3 and all(len(p) > 0 for p in parts):
                in_table = True
                table_lines.append(line)
            elif in_table and line:
                # Проверяем, не закончилась ли таблица
                parts = re.split(r'\s{2,}', line)
                if len(parts) >= 3 and all(len(p) > 0 for p in parts):
                    table_lines.append(line)
                else:
                    break
        
        if len(table_lines) < 2:
            return None
        
        # Парсим строки
        rows = []
        for line in table_lines:
            cells = re.split(r'\s{2,}', line)
            cells = [c.strip() for c in cells if c.strip()]
            if cells:
                rows.append(cells)
        
        if not rows:
            return None
        
        # Определяем заголовки
        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        
        # Извлекаем название
        caption = self.extract_caption(text)
        
        # Определяем тип
        table_type = self.detect_table_type(text)
        
        return Table(
            content=data_rows if data_rows else rows,
            headers=headers,
            caption=caption,
            page=None,
            table_type=table_type,
            raw_text=text
        )
    
    def parse(self, text: str) -> List[Table]:
        """
        Основной метод для парсинга таблиц из текста.
        """
        tables = []
        
        # 1. Пробуем извлечь HTML-таблицы
        html_table = self.extract_table_from_text(text)
        if html_table:
            tables.append(html_table)
        
        # 2. Пробуем извлечь Markdown-таблицы
        md_table = self.extract_markdown_table(text)
        if md_table:
            # Проверяем, не дублируем ли мы уже найденную таблицу
            if not any(t.caption == md_table.caption for t in tables):
                tables.append(md_table)
        
        # 3. Пробуем извлечь простые таблицы
        simple_table = self.extract_simple_table(text)
        if simple_table:
            if not any(t.caption == simple_table.caption for t in tables):
                tables.append(simple_table)
        
        return tables
    
    def parse_document(self, text: str) -> Dict[str, Any]:
        """
        Полный анализ документа: поиск всех таблиц.
        """
        tables = self.parse(text)
        
        return {
            'total_tables': len(tables),
            'tables': [t.to_json() for t in tables],
            'types': {t.table_type.value: t for t in tables},
            'text_representations': [t.to_text() for t in tables]
        }
    
    def tables_to_text(self, tables: List[Table]) -> str:
        """
        Преобразует список таблиц в один текст для RAG.
        """
        result = []
        for i, table in enumerate(tables):
            result.append(f"=== Таблица {i+1} ===")
            result.append(table.to_text())
            result.append("")
        
        return "\n".join(result)


# ========== ПРИМЕР ИСПОЛЬЗОВАНИЯ ==========
def demo():
    """
    Демонстрация работы парсера на примере.
    """
    sample_text = """
    <table>
    <tr>
        <td>№ п/п</td>
        <td>Наименование работ</td>
        <td>Кол-во</td>
    </tr>
    <tr>
        <td>1</td>
        <td>Этап 1. Приобретение ПО</td>
        <td>1</td>
    </tr>
    <tr>
        <td>2</td>
        <td>Этап 2. Анализ текущего состояния</td>
        <td>1</td>
    </tr>
    </table>
    """
    
    parser = TableParser()
    tables = parser.parse(sample_text)
    
    print("📊 Найдено таблиц:", len(tables))
    for table in tables:
        print("\n" + "=" * 50)
        print("Название:", table.caption or "Без названия")
        print("Тип:", table.table_type.value)
        print("Заголовки:", table.headers)
        print("Строк:", len(table.content))
        print("\nТекст для RAG:")
        print(table.to_text())


if __name__ == "__main__":
    demo()