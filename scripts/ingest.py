import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Загрузка документов в базу знаний RAG системы")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Очистить базу перед загрузкой",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Директория с документами (по умолчанию: data/documents)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Загрузка документов в базу знаний")
    print("=" * 60)

    from src.config import settings
    from src.document_processing import DocumentLoader, TextChunker
    from src.vectorstore import VectorStoreManager

    docs_dir = Path(args.dir) if args.dir else settings.DOCUMENTS_DIR

    print(f"\nДиректория документов: {docs_dir}")

    if not docs_dir.exists():
        print(f"Директория не существует: {docs_dir}")
        print("   Создайте директорию и добавьте документы (PDF, PPTX, DOCX)")
        return 1

    supported_extensions = {".pdf", ".pptx", ".docx"}
    files = [f for f in docs_dir.rglob("*") if f.suffix.lower() in supported_extensions]

    if not files:
        print(f"Нет документов в директории {docs_dir}")
        print("   Поддерживаемые форматы: PDF, PPTX, DOCX")
        return 1

    print(f"   Найдено файлов: {len(files)}")
    for f in files:
        print(f"   - {f.name}")

    print("\nИнициализация компонентов...")
    vectorstore = VectorStoreManager()

    if args.clear:
        print("\nОчистка существующей базы...")
        vectorstore.clear_collection()

    print("\nЗагрузка документов...")
    loader = DocumentLoader(docs_dir)
    documents = loader.load_all_documents()

    if not documents:
        print("Не удалось загрузить документы")
        return 1

    print("\nРазбиение на фрагменты...")
    chunker = TextChunker()
    chunks = chunker.split_documents(documents)

    chunk_info = chunker.get_chunk_info(chunks)
    print(f"   Всего чанков: {chunk_info['total_chunks']}")
    print(f"   Средний размер: {chunk_info['avg_chunk_size']:.0f} символов")
    print(f"   Мин/Макс: {chunk_info['min_chunk_size']}/{chunk_info['max_chunk_size']}")

    print("\nВекторизация и сохранение в базу...")
    vectorstore.add_documents(chunks)

    stats = vectorstore.get_collection_stats()
    print("\n" + "=" * 60)
    print("Загрузка завершена!")
    print("=" * 60)
    print(f"   Коллекция: {stats['collection_name']}")
    print(f"   Документов в базе: {stats['document_count']}")
    print(f"   Директория хранения: {stats['persist_directory']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
