from pathlib import Path
from typing import List, Optional, Union

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPowerPointLoader,
    UnstructuredWordDocumentLoader,
)


class DocumentLoader:
    """Loads documents from files or directories."""

    SUPPORTED_EXTENSIONS = {
        ".pdf": PyPDFLoader,
        ".pptx": UnstructuredPowerPointLoader,
        ".docx": UnstructuredWordDocumentLoader,
    }

    def __init__(self, path: Optional[Union[str, Path]] = None):
        from src.config import settings

        self.path = Path(path) if path else settings.DOCUMENTS_DIR

    def load(self) -> List[Document]:
        """Load documents from the configured path."""
        if self.path.is_file():
            return self._load_file(self.path)
        elif self.path.is_dir():
            return self._load_directory(self.path)
        else:
            raise ValueError(f"Path {self.path} does not exist")

    def load_all_documents(self) -> List[Document]:
        """Load all documents from the configured directory."""
        return self.load()

    def _load_file(self, file_path: Path) -> List[Document]:
        """Load a single file."""
        extension = file_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {extension}")

        loader_class = self.SUPPORTED_EXTENSIONS[extension]
        loader = loader_class(str(file_path))

        documents = loader.load()

        for doc in documents:
            doc.metadata["source_file"] = file_path.name
            doc.metadata["file_type"] = extension

        return documents

    def _load_directory(self, dir_path: Path) -> List[Document]:
        """Load all supported files from a directory."""
        all_documents = []

        for extension in self.SUPPORTED_EXTENSIONS.keys():
            pattern = f"**/*{extension}"
            matching_files = list(dir_path.glob(pattern))

            for file_path in matching_files:
                try:
                    print(f"   Загрузка: {file_path.name}")
                    documents = self._load_file(file_path)
                    all_documents.extend(documents)
                    print(f"      → {len(documents)} страниц/слайдов")
                except Exception as e:
                    print(f"   Ошибка загрузки {file_path.name}: {e}")

        return all_documents

    def get_supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        return list(self.SUPPORTED_EXTENSIONS.keys())
