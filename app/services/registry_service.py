import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import settings


class RegistryService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if not os.path.exists(settings.registry_path):
            return {"documents": {}, "parents": {}, "children": {}}
        with open(settings.registry_path, "r", encoding="utf-8") as input_file:
            return json.load(input_file)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(settings.registry_path), exist_ok=True)
        with open(settings.registry_path, "w", encoding="utf-8") as output_file:
            json.dump(self._data, output_file, ensure_ascii=False, indent=2)

    def add_document_index(
        self,
        document_record: Dict[str, Any],
        parent_records: List[Dict[str, Any]],
        child_records: List[Dict[str, Any]],
    ) -> None:
        with self._lock:
            document_id = document_record["document_id"]
            record = dict(document_record)
            record["uploaded_at"] = datetime.utcnow().isoformat() + "Z"
            record["parent_ids"] = [item["parent_id"] for item in parent_records]
            record["child_ids"] = [item["child_id"] for item in child_records]
            self._data["documents"][document_id] = record

            for parent in parent_records:
                self._data["parents"][parent["parent_id"]] = parent

            for child in child_records:
                self._data["children"][child["child_id"]] = child

            self._save()

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._lock:
            documents = list(self._data["documents"].values())
        normalized = []
        for item in documents:
            normalized.append(
                {
                    "document_id": item.get("document_id", ""),
                    "filename": item.get("filename", ""),
                    "preview": item.get("preview", ""),
                    "char_count": item.get("char_count", 0),
                    "uploaded_at": item.get("uploaded_at", ""),
                }
            )
        return sorted(normalized, key=lambda item: item.get("uploaded_at", ""), reverse=True)

    def get_document_count(self) -> int:
        with self._lock:
            return len(self._data["documents"])

    def get_child_records(self, document_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            children = list(self._data["children"].values())
        if document_id:
            return [item for item in children if item["document_id"] == document_id]
        return children

    def get_parent_record(self, parent_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._data["parents"].get(parent_id)


registry_service = RegistryService()
