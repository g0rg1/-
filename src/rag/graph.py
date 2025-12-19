from typing import TypedDict, List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from src.vectorstore import VectorStoreManager
from src.rag.prompts import (
    SYSTEM_PROMPT,
    RAG_WITH_SOURCES_TEMPLATE,
    QUERY_REWRITE_PROMPT,
    RELEVANCE_CHECK_PROMPT,
)


class GraphState(TypedDict):
    question: str
    rewritten_question: Optional[str]
    documents: List[Document]
    context: str
    answer: str
    sources: List[dict]
    relevance_score: str
    retry_count: int


class RAGGraph:
    MAX_RETRIES = 2

    def __init__(
        self,
        vectorstore_manager: Optional[VectorStoreManager] = None,
    ):
        from src.config import settings

        self.settings = settings
        self.vectorstore_manager = vectorstore_manager or VectorStoreManager()

        self._llm = None
        self._graph = None

    @property
    def llm(self) -> ChatGoogleGenerativeAI:
        if self._llm is None:
            if not self.settings.GOOGLE_API_KEY:
                raise ValueError("GOOGLE_API_KEY не установлен.")

            self._llm = ChatGoogleGenerativeAI(
                model=self.settings.LLM_MODEL,
                google_api_key=self.settings.GOOGLE_API_KEY,
                temperature=self.settings.LLM_TEMPERATURE,
            )
        return self._llm

    def _format_docs(self, docs: List[Document]) -> str:
        if not docs:
            return "Релевантные документы не найдены."

        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("file_name", "Неизвестный источник")
            page = doc.metadata.get("page_number", "?")
            formatted.append(f"[Источник {i}: {source}, стр. {page}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)

    def _extract_sources(self, docs: List[Document]) -> List[dict]:
        sources = []
        seen = set()

        for doc in docs:
            key = (
                doc.metadata.get("file_name", ""),
                doc.metadata.get("page_number", 0),
            )
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "file_name": doc.metadata.get("file_name", "Неизвестный файл"),
                        "page_number": doc.metadata.get("page_number"),
                        "file_type": doc.metadata.get("file_type", ""),
                        "slide_title": doc.metadata.get("slide_title"),
                    }
                )

        return sources

    def retrieve(self, state: GraphState) -> GraphState:
        print("Поиск релевантных документов...")

        query = state.get("rewritten_question") or state["question"]
        retriever = self.vectorstore_manager.get_retriever()
        documents = retriever.invoke(query)

        return {
            **state,
            "documents": documents,
            "context": self._format_docs(documents),
        }

    def check_relevance(self, state: GraphState) -> GraphState:
        print("Проверка качества контекста...")

        if not state["documents"]:
            return {**state, "relevance_score": "НЕТ"}

        prompt = ChatPromptTemplate.from_template(RELEVANCE_CHECK_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        result = chain.invoke(
            {
                "question": state["question"],
                "context": state["context"],
            }
        )

        relevance = "ДА" if "ДА" in result.upper() else "НЕТ"
        print(f"   Релевантность: {relevance}")

        return {**state, "relevance_score": relevance}

    def rewrite_query(self, state: GraphState) -> GraphState:
        print("Переформулирование запроса...")

        prompt = ChatPromptTemplate.from_template(QUERY_REWRITE_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        rewritten = chain.invoke({"question": state["question"]})
        print(f"   Новый запрос: {rewritten[:100]}...")

        return {
            **state,
            "rewritten_question": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def generate(self, state: GraphState) -> GraphState:
        print("Генерация ответа...")

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", RAG_WITH_SOURCES_TEMPLATE),
            ]
        )

        chain = prompt | self.llm | StrOutputParser()

        answer = chain.invoke(
            {
                "context": state["context"],
                "question": state["question"],
            }
        )

        return {
            **state,
            "answer": answer,
            "sources": self._extract_sources(state["documents"]),
        }

    def generate_no_info(self, state: GraphState) -> GraphState:
        print("Генерация ответа об отсутствии информации...")

        answer = (
            f"К сожалению, в базе знаний не найдено достаточно информации "
            f"для ответа на вопрос: «{state['question']}».\n\n"
            f"Попробуйте:\n"
            f"- Переформулировать вопрос\n"
            f"- Использовать другие ключевые слова\n"
            f"- Уточнить, какую именно тему вы изучаете"
        )

        return {**state, "answer": answer, "sources": []}

    def should_rewrite(self, state: GraphState) -> str:
        if state["relevance_score"] == "ДА":
            return "generate"

        if state.get("retry_count", 0) >= self.MAX_RETRIES:
            return "no_info"

        return "rewrite"

    def build_graph(self) -> StateGraph:
        workflow = StateGraph(GraphState)

        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("check_relevance", self.check_relevance)
        workflow.add_node("rewrite", self.rewrite_query)
        workflow.add_node("generate", self.generate)
        workflow.add_node("no_info", self.generate_no_info)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "check_relevance")

        workflow.add_conditional_edges(
            "check_relevance",
            self.should_rewrite,
            {
                "generate": "generate",
                "rewrite": "rewrite",
                "no_info": "no_info",
            },
        )

        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", END)
        workflow.add_edge("no_info", END)

        self._graph = workflow.compile()
        return self._graph

    def invoke(self, question: str) -> dict:
        if self._graph is None:
            self.build_graph()

        initial_state: GraphState = {
            "question": question,
            "rewritten_question": None,
            "documents": [],
            "context": "",
            "answer": "",
            "sources": [],
            "relevance_score": "",
            "retry_count": 0,
        }

        result = self._graph.invoke(initial_state)

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "context": result["context"],
            "retries": result.get("retry_count", 0),
        }
