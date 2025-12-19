from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class E5Embeddings(HuggingFaceEmbeddings):
    """Embeddings с поддержкой E5-формата (query:/passage: prefixes)."""

    def embed_query(self, text: str) -> List[float]:
        """Добавляет 'query: ' префикс для поисковых запросов."""
        return super().embed_query(f"query: {text}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Добавляет 'passage: ' префикс для документов."""
        prefixed = [f"passage: {t}" for t in texts]
        return super().embed_documents(prefixed)


class VectorStoreManager:
    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        from src.config import settings

        self.persist_directory = str(persist_directory or settings.VECTORSTORE_DIR)
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.embedding_model_name = embedding_model or settings.EMBEDDING_MODEL

        self._embeddings = None
        self._vectorstore = None

    @property
    def embeddings(self) -> E5Embeddings:
        if self._embeddings is None:
            print(f"Загрузка модели embeddings: {self.embedding_model_name}")

            # Используем E5Embeddings для мультиязычных E5 моделей
            if "e5" in self.embedding_model_name.lower():
                self._embeddings = E5Embeddings(
                    model_name=self.embedding_model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
            else:
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self.embedding_model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
            print("Модель embeddings загружена")
        return self._embeddings

    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._vectorstore

    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            print("Нет документов для добавления")
            return

        print(f"Добавление {len(documents)} документов в базу знаний...")

        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            self.vectorstore.add_documents(batch)
            print(f"   Обработано: {min(i + batch_size, len(documents))}/{len(documents)}")

        print(f"Документы успешно добавлены в коллекцию '{self.collection_name}'")

    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> List[Document]:
        from src.config import settings

        k = k or settings.RETRIEVER_K
        return self.vectorstore.similarity_search(query, k=k)

    def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> List[tuple[Document, float]]:
        from src.config import settings

        k = k or settings.RETRIEVER_K
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_retriever(self, k: Optional[int] = None):
        from src.config import settings

        k = k or settings.RETRIEVER_K
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def get_collection_stats(self) -> dict:
        collection = self.vectorstore._collection
        return {
            "collection_name": self.collection_name,
            "document_count": collection.count(),
            "persist_directory": self.persist_directory,
        }

    def clear_collection(self) -> None:
        self._vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        collection = self._vectorstore._collection
        if collection.count() > 0:
            all_ids = collection.get()["ids"]
            if all_ids:
                collection.delete(ids=all_ids)
        print(f"Коллекция '{self.collection_name}' очищена")

    def delete_collection(self) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=self.persist_directory)
        try:
            client.delete_collection(self.collection_name)
            print(f"Коллекция '{self.collection_name}' удалена")
        except ValueError:
            print(f"Коллекция '{self.collection_name}' не найдена")

        self._vectorstore = None
