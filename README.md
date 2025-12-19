# 📚 Учебный ассистент RAG

Диалоговый ассистент на базе LLM для дисциплин:

- **Исследование операций в экономике**
- **Математическое и компьютерное моделирование социально-экономических процессов**

## 🎯 Возможности

- 💬 Диалоговый интерфейс для вопросов по учебным материалам
- 📄 Поддержка форматов: PDF, PPTX, DOCX
- 🔍 Семантический поиск по базе знаний
- 📚 Отображение источников информации (файл, страница)
- 🔄 Автоматическое переформулирование запросов при низком качестве поиска

## 🛠 Технологический стек

| Компонент    | Технология                 |
| ------------ | -------------------------- |
| LLM          | Google Gemini              |
| Оркестрация  | LangChain                  |
| Agentic RAG  | LangGraph                  |
| Векторная БД | ChromaDB                   |
| Embeddings   | HuggingFace (multilingual) |
| Интерфейс    | Streamlit                  |

## 📁 Структура проекта

```
iso_proj/
├── app.py                 # Streamlit приложение
├── main.py                # Точка входа
├── pyproject.toml         # Зависимости проекта
├── .env.example           # Пример конфигурации
├── data/
│   ├── documents/         # Учебные материалы (PDF, PPTX, DOCX)
│   └── vectorstore/       # Хранилище ChromaDB
├── scripts/
│   └── ingest.py          # Скрипт загрузки документов
└── src/
    ├── config/            # Конфигурация
    │   └── settings.py
    ├── document_processing/  # Обработка документов
    │   ├── loaders.py     # Загрузчики PDF/PPTX/DOCX
    │   └── chunker.py     # Разбиение на чанки
    ├── vectorstore/       # Работа с векторной БД
    │   └── vectorstore.py
    └── rag/               # RAG pipeline
        ├── prompts.py     # Промпты
        ├── chain.py       # Базовый RAG Chain
        └── graph.py       # Agentic RAG с LangGraph
```

## 🚀 Быстрый старт

### 1. Клонирование и настройка окружения

```bash
#Установите PIP

python get_pip.py

# Клонируйте репозиторий
cd iso_proj

# Создайте виртуальное окружение
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# или
.venv\Scripts\activate     # Windows

# Установите зависимости
pip install -e .
```

### 2. Конфигурация

```bash
# Скопируйте пример конфигурации
cp .env.example .env

# Отредактируйте .env и добавьте ваш Google API ключ
# GOOGLE_API_KEY=your_api_key_here
```

> 💡 Получить API ключ: https://makersuite.google.com/app/apikey

### 3. Загрузка документов

```bash
# Поместите учебные материалы в data/documents/
# Поддерживаемые форматы: PDF, PPTX, DOCX

# Запустите загрузку в базу знаний
python scripts/ingest.py

# Или с очисткой существующей базы
python scripts/ingest.py --clear
```

### 4. Запуск приложения

```bash
# Через main.py
python main.py

# Или напрямую через Streamlit
streamlit run app.py
```

Откройте браузер: http://localhost:8501

## ⚙️ Конфигурация

Основные параметры в `.env`:

```env
# Обязательно
GOOGLE_API_KEY=your_google_api_key

# Опционально
LLM_MODEL=gemini-1.5-flash
LLM_TEMPERATURE=0.3
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVER_K=5
```

## 📖 Использование

### Веб-интерфейс

1. Откройте приложение в браузере
2. Загрузите документы через боковую панель (если ещё не загружены)
3. Задавайте вопросы в чате
4. Просматривайте источники ответов

### Программный API

```python
from src.rag import RAGGraph
from src.vectorstore import VectorStoreManager

# Инициализация
vectorstore = VectorStoreManager()
rag = RAGGraph(vectorstore_manager=vectorstore)
rag.build_graph()

# Запрос
result = rag.invoke("Что такое симплекс-метод?")
print(result["answer"])
print(result["sources"])
```

## 🔧 Разработка

```bash
# Установка dev-зависимостей
pip install -e ".[dev]"

# Форматирование кода
black .
ruff check .
```

## 📝 Примеры вопросов

- "Объясни симплекс-метод простыми словами"
- "Как решать транспортную задачу?"
- "Что такое теория игр в экономике?"
- "Формула для расчёта оптимального решения в ЛП"
- "Какие бывают эконометрические модели?"

## 🤝 Авторы

Проект разработан в рамках дисциплин:

- Исследование операций в экономике
- Математическое и компьютерное моделирование социально-экономических процессов

## 📄 Лицензия

MIT License
