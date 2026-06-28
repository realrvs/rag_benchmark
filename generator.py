from yandexcloud import SDK
from langchain_community.llms import YandexGPT
from config import Config

class AnswerGenerator:
    def __init__(self):
        self.llm = YandexGPT(
            folder_id=Config.YC_FOLDER_ID,
            api_key=Config.YC_API_KEY,
            model=Config.GENERATION_MODEL,
            temperature=0.3,
            max_tokens=500
        )
    
    def generate(self, query: str, context: list) -> str:
        """Генерация ответа на основе контекста"""
        if not context:
            return "Нет релевантных документов для ответа."
        
        # Формируем контекст
        context_text = "\n\n---\n\n".join([c['text'] for c in context])
        
        prompt = f"""
Ты — ассистент, который отвечает на вопросы на основе предоставленного контекста.

Контекст:
{context_text}

Вопрос: {query}

Ответь на вопрос, используя только информацию из контекста. Если ответа нет в контексте, скажи об этом прямо.
"""
        try:
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            return f"Ошибка генерации: {e}"