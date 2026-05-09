import threading
import uuid
from collections import deque
from typing import Deque, Dict, List

from app.config import settings


class SessionService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions = {}

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = deque(maxlen=settings.session_memory_turns * 2)
        return session_id

    def append_message(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(
                session_id, deque(maxlen=settings.session_memory_turns * 2)
            )
            session.append({"role": role, "content": content})

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            session = self._sessions.setdefault(
                session_id, deque(maxlen=settings.session_memory_turns * 2)
            )
            return list(session)

    def format_history(self, session_id: str) -> str:
        messages = self.get_history(session_id)
        if not messages:
            return "无历史对话。"

        lines = []
        for item in messages:
            prefix = "用户" if item["role"] == "user" else "助手"
            lines.append("{0}: {1}".format(prefix, item["content"]))
        return "\n".join(lines)


session_service = SessionService()
