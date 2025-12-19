import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Учебный ассистент",
    page_icon="book",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    if "vectorstore_manager" not in st.session_state:
        st.session_state.vectorstore_manager = None


def load_rag_components():
    from src.vectorstore import VectorStoreManager
    from src.rag import RAGGraph

    if st.session_state.vectorstore_manager is None:
        with st.spinner("Загрузка векторной базы данных..."):
            st.session_state.vectorstore_manager = VectorStoreManager()

    if st.session_state.rag_chain is None:
        with st.spinner("Инициализация RAG системы..."):
            st.session_state.rag_chain = RAGGraph(
                vectorstore_manager=st.session_state.vectorstore_manager
            )
            st.session_state.rag_chain.build_graph()


def render_sidebar():
    from src.config import settings

    with st.sidebar:
        st.header("Настройки")

        st.subheader("Статус системы")

        if settings.GOOGLE_API_KEY:
            st.success("Google API ключ настроен")
        else:
            st.error("Google API ключ не найден")
            st.info("Добавьте GOOGLE_API_KEY в файл .env")

        if st.session_state.vectorstore_manager:
            try:
                stats = st.session_state.vectorstore_manager.get_collection_stats()
                st.metric("Документов в базе", stats["document_count"])
            except Exception:
                st.warning("База знаний пуста")

        st.divider()

        st.subheader("База знаний")

        if st.button("Загрузить документы", use_container_width=True):
            load_documents()

        if st.button("Очистить базу", use_container_width=True):
            if st.session_state.vectorstore_manager:
                st.session_state.vectorstore_manager.clear_collection()
                st.success("База очищена")
                st.rerun()

        st.divider()

        st.subheader("Чат")
        if st.button("Новый диалог", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        st.subheader("О системе")
        st.markdown("""
        **Дисциплины:**
        - Исследование операций в экономике
        - Математическое моделирование

        **Технологии:**
        - LLM: Google Gemini
        - Embeddings: HuggingFace
        - Vector DB: ChromaDB
        - Framework: LangChain + LangGraph
        """)


def load_documents():
    from src.document_processing import DocumentLoader, TextChunker
    from src.config import settings

    docs_dir = settings.DOCUMENTS_DIR

    if not docs_dir.exists():
        st.error(f"Директория {docs_dir} не существует")
        return

    files = list(docs_dir.glob("*.*"))
    supported = [f for f in files if f.suffix.lower() in {".pdf", ".pptx", ".docx"}]

    if not supported:
        st.warning(f"Нет документов в {docs_dir}")
        st.info("Поддерживаемые форматы: PDF, PPTX, DOCX")
        return

    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("Загрузка документов...")
        loader = DocumentLoader()
        documents = loader.load_all_documents()
        progress_bar.progress(33)

        status_text.text("Разбиение на фрагменты...")
        chunker = TextChunker()
        chunks = chunker.split_documents(documents)
        progress_bar.progress(66)

        status_text.text("Векторизация и сохранение...")
        if st.session_state.vectorstore_manager is None:
            from src.vectorstore import VectorStoreManager

            st.session_state.vectorstore_manager = VectorStoreManager()

        st.session_state.vectorstore_manager.add_documents(chunks)
        progress_bar.progress(100)

        status_text.text("")
        st.success(f"Загружено {len(chunks)} фрагментов из {len(supported)} файлов")

    except Exception as e:
        st.error(f"Ошибка загрузки: {e}")
    finally:
        progress_bar.empty()


def render_sources(sources: list):
    if not sources:
        return

    # Фильтруем пустые источники
    valid_sources = [s for s in sources if s.get("file_name")]

    if not valid_sources:
        return

    with st.expander("📚 Источники", expanded=False):
        for source in valid_sources:
            file_name = source["file_name"]
            page = source.get("page_number")
            slide_title = source.get("slide_title")

            if slide_title:
                st.markdown(f"• **{file_name}** — Слайд {page}: _{slide_title}_")
            elif page:
                st.markdown(f"• **{file_name}** — стр. {page}")
            else:
                st.markdown(f"• **{file_name}**")


def render_chat():
    st.title("Учебный ассистент")
    st.markdown(
        "Задавайте вопросы по дисциплинам «Исследование операций» и «Математическое моделирование»"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                render_sources(message["sources"])

    if prompt := st.chat_input("Введите ваш вопрос..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                from src.config import settings

                if not settings.GOOGLE_API_KEY:
                    st.error("Google API ключ не настроен. Добавьте GOOGLE_API_KEY в файл .env")
                    return

                load_rag_components()

                stats = st.session_state.vectorstore_manager.get_collection_stats()
                if stats["document_count"] == 0:
                    st.warning("База знаний пуста. Загрузите документы через боковую панель.")
                    return

                with st.spinner("Думаю..."):
                    result = st.session_state.rag_chain.invoke(prompt)

                st.markdown(result["answer"])
                render_sources(result["sources"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )

            except Exception as e:
                st.error(f"Ошибка: {e}")
                import traceback

                with st.expander("Детали ошибки"):
                    st.code(traceback.format_exc())


def main():
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
