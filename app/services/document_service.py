import os
import re
import uuid
from typing import Dict, List, Tuple

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings


class DocumentService:
    def __init__(self) -> None:
        separators = [
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            ".",
            "!",
            "?",
            "；",
            ";",
            "，",
            ",",
            " ",
        ]
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.parent_chunk_size,
            chunk_overlap=settings.parent_chunk_overlap,
            separators=separators,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.child_chunk_size,
            chunk_overlap=settings.child_chunk_overlap,
            separators=separators,
        )

    def save_upload(self, filename: str, content: bytes) -> Tuple[str, str]:
        document_id = str(uuid.uuid4())
        safe_name = os.path.basename(filename)
        saved_name = "{0}_{1}".format(document_id, safe_name)
        saved_path = os.path.join(settings.upload_dir, saved_name)
        os.makedirs(settings.upload_dir, exist_ok=True)
        with open(saved_path, "wb") as output_file:
            output_file.write(content)
        return document_id, saved_path

    def parse_file(self, file_path: str) -> str:
        extension = os.path.splitext(file_path)[1].lower()
        if extension in [".txt", ".md"]:
            return self._read_text(file_path)
        if extension == ".pdf":
            return self._read_pdf(file_path)
        if extension == ".docx":
            return self._read_docx(file_path)
        raise ValueError("Unsupported file type: {0}".format(extension))

    def build_document_index(
        self, document_id: str, filename: str, text: str
    ) -> Tuple[Dict[str, str], List[Dict[str, str]], List[Document], List[Dict[str, str]]]:
        clean_text = self.normalize_text(text)
        if not clean_text:
            raise ValueError("Uploaded document contains no readable text.")

        document_record = {
            "document_id": document_id,
            "filename": filename,
            "preview": clean_text[:200],
            "char_count": len(clean_text),
        }

        parent_records = []
        child_documents = []
        child_records = []

        parent_chunks = self.parent_splitter.split_text(clean_text)
        if not parent_chunks:
            parent_chunks = [clean_text]

        for parent_index, parent_text in enumerate(parent_chunks):
            parent_id = "{0}-parent-{1}".format(document_id, parent_index)
            parent_record = {
                "parent_id": parent_id,
                "document_id": document_id,
                "source_file": filename,
                "parent_index": parent_index,
                "content": parent_text,
                "char_count": len(parent_text),
            }
            parent_records.append(parent_record)

            child_chunks = self.child_splitter.split_text(parent_text)
            if not child_chunks:
                child_chunks = [parent_text]

            for child_index, child_text in enumerate(child_chunks):
                child_id = "{0}-child-{1}-{2}".format(document_id, parent_index, child_index)
                metadata = {
                    "document_id": document_id,
                    "source_file": filename,
                    "parent_id": parent_id,
                    "parent_index": parent_index,
                    "child_id": child_id,
                    "child_index": child_index,
                    "char_count": len(child_text),
                }
                child_documents.append(Document(page_content=child_text, metadata=metadata))
                child_records.append(
                    {
                        "child_id": child_id,
                        "document_id": document_id,
                        "parent_id": parent_id,
                        "source_file": filename,
                        "parent_index": parent_index,
                        "child_index": child_index,
                        "content": child_text,
                        "char_count": len(child_text),
                    }
                )

        return document_record, parent_records, child_documents, child_records

    def normalize_text(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _read_text(self, file_path: str) -> str:
        for encoding in ["utf-8", "utf-8-sig", "gbk", "gb18030"]:
            try:
                with open(file_path, "r", encoding=encoding) as input_file:
                    return input_file.read()
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode text file with supported encodings.")

    def _read_pdf(self, file_path: str) -> str:
        reader = PdfReader(file_path)
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)

    def _read_docx(self, file_path: str) -> str:
        document = DocxDocument(file_path)
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        return "\n".join(paragraphs)
