from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from src.vectorstore import VectorStoreManager
from src.rag.prompts import SYSTEM_PROMPT, RAG_WITH_SOURCES_TEMPLATE


class RAGChain:
    def __init__(
        self,
        vectorstore_manager: Optional[VectorStoreManager] = None,
    ):
        from src.config import settings

        self.settings = settings
        self.vectorstore_manager = vectorstore_manager or VectorStoreManager()

        self._llm = None
        self._chain = None

    @property
    def llm(self) -> ChatGoogleGenerativeAI:
        if self._llm is None:
            if not self.settings.GOOGLE_API_KEY:
                raise ValueError(
                    "GOOGLE_API_KEY не установлен. Создайте файл .env и добавьте ключ API."
                )

            self._llm = ChatGoogleGenerativeAI(
                model=self.settings.LLM_MODEL,
                google_api_key=self.settings.GOOGLE_API_KEY,
                temperature=self.settings.LLM_TEMPERATURE,
                max_output_tokens=self.settings.LLM_MAX_OUTPUT_TOKENS,
            )
        return self._llm

    def _format_docs(self, docs: List[Document]) -> str:
        formatted = []
        for i, doc in enumerate(docs, 1):
            # Просто контент без шумных меток — источники покажем отдельно
            formatted.append(doc.page_content.strip())
        return "\n\n".join(formatted)

    def _format_sources(self, docs: List[Document]) -> List[Dict[str, Any]]:
        sources = []
        seen = set()

        for doc in docs:
            # Получаем имя файла из разных полей метаданных
            file_name = doc.metadata.get("source_file") or doc.metadata.get("file_name")
            if not file_name and doc.metadata.get("source"):
                from pathlib import Path

                file_name = Path(doc.metadata["source"]).name

            # Получаем номер страницы
            page_number = doc.metadata.get("page_label") or doc.metadata.get("page")
            if isinstance(page_number, int):
                page_number = page_number + 1  # Страницы с 0, добавляем 1

            # Пропускаем если нет имени файла
            if not file_name:
                continue

            source_key = (file_name, page_number)
            if source_key not in seen:
                seen.add(source_key)
                source_info = {"file_name": file_name}
                if page_number:
                    source_info["page_number"] = page_number
                slide_title = doc.metadata.get("slide_title")
                if slide_title:
                    source_info["slide_title"] = slide_title
                sources.append(source_info)

        return sources

    def build_chain(self):
        retriever = self.vectorstore_manager.get_retriever()

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", RAG_WITH_SOURCES_TEMPLATE),
            ]
        )

        def retrieve_and_format(question: str) -> dict:
            docs = retriever.invoke(question)
            return {
                "context": self._format_docs(docs),
                "question": question,
                "source_documents": docs,
            }

        self._chain = RunnableLambda(retrieve_and_format) | RunnablePassthrough.assign(
            answer=lambda x: (prompt | self.llm | StrOutputParser()).invoke(
                {"context": x["context"], "question": x["question"]}
            )
        )

        return self._chain

    def invoke(self, question: str) -> Dict[str, Any]:
        if self._chain is None:
            self.build_chain()

        result = self._chain.invoke(question)

        return {
            "answer": result["answer"],
            "sources": self._format_sources(result["source_documents"]),
            "context": result["context"],
        }

    def stream(self, question: str):
        retriever = self.vectorstore_manager.get_retriever()
        docs = retriever.invoke(question)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", RAG_WITH_SOURCES_TEMPLATE),
            ]
        )

        messages = prompt.invoke(
            {
                "context": self._format_docs(docs),
                "question": question,
            }
        )

        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

        # Форматируем источники красиво
        sources = self._format_sources(docs)
        if sources:
            sources_text = "\n\n---\n\n📚 **Источники:**\n"
            for s in sources:
                if s.get("page_number"):
                    sources_text += f"• {s['file_name']}, стр. {s['page_number']}\n"
                else:
                    sources_text += f"• {s['file_name']}\n"
            yield sources_text


class ConversationalRAGChain(RAGChain):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chat_history: List[tuple[str, str]] = []

    def _format_chat_history(self) -> str:
        if not self.chat_history:
            return "История диалога пуста."

        formatted = []
        for human, ai in self.chat_history[-5:]:
            formatted.append(f"Студент: {human}")
            formatted.append(f"Ассистент: {ai[:200]}...")

        return "\n".join(formatted)

    def invoke(self, question: str) -> Dict[str, Any]:
        retriever = self.vectorstore_manager.get_retriever()
        docs = retriever.invoke(question)

        contextualized_prompt = f"""КОНТЕКСТ ИЗ УЧЕБНЫХ МАТЕРИАЛОВ:
{self._format_docs(docs)}

ИСТОРИЯ ДИАЛОГА:
{self._format_chat_history()}

ТЕКУЩИЙ ВОПРОС СТУДЕНТА:
{question}

Учитывай историю диалога при ответе. Если вопрос ссылается на предыдущие ответы, используй контекст из истории.

ОТВЕТ:"""

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", contextualized_prompt),
            ]
        )

        response = (prompt | self.llm | StrOutputParser()).invoke({})

        self.chat_history.append((question, response))

        return {
            "answer": response,
            "sources": self._format_sources(docs),
            "context": self._format_docs(docs),
        }

    def clear_history(self):
        self.chat_history = []
