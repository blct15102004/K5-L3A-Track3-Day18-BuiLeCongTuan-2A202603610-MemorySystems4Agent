from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


_RECALL_FIELD_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên gì|tên mình|tên của mình|là ai|tên)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|còn ở|sống ở đâu|đang ở)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề gì|nghề nghiệp|làm nghề|nghề hiện tại|công việc)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|phong cách)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:mối quan tâm|quan tâm|sở thích)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống gì)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|ăn gì|món yêu thích)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi con gì|thú cưng|con gì)\b", re.IGNORECASE)),
)

_RECALL_INTENT_RE = re.compile(
    r"(?:\?|\b(?:nhắc lại|tóm tắt|cho mình biết|bạn có biết|mình tên gì|ở đâu|nghề gì|"
    r"là gì|như thế nào|con gì|đâu mới là)\b)",
    re.IGNORECASE,
)


def _requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    fields: list[str] = []
    for field_key, pattern in _RECALL_FIELD_CUES:
        if pattern.search(text):
            fields.append(field_key)
    return fields


def _collect_thread_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    facts: dict[str, str] = {}
    for item in messages:
        if item.get("role") != "user":
            continue
        updates = extract_profile_updates(item.get("content", ""))
        for key, value in updates.items():
            facts[key] = value
    return facts


class BaselineAgent:
    """Agent A: within-session memory only, no persistent profile or compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Optional live mode (bonus) stays disabled unless explicitly configured.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting for one turn."""

        _ = user_id  # Baseline does not share memory across threads for the same user.
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline path using only current-thread message history."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt context for this turn includes the full uncompacted thread history once.
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        response_text = self._offline_response(session.messages, message)
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _offline_response(self, messages: list[dict[str, str]], message: str) -> str:
        norm_msg = normalize_text(message)
        if not norm_msg:
            return "Mình đã nhận tin nhắn trong phiên hiện tại."

        is_recall = bool(_RECALL_INTENT_RE.search(norm_msg))
        requested = _requested_fields(norm_msg)
        thread_facts = _collect_thread_facts(messages)

        if is_recall:
            target_keys = requested if requested else list(thread_facts.keys())
            matched = [
                f"{PROFILE_FIELDS.get(k, k)}: {thread_facts[k]}"
                for k in target_keys
                if k in thread_facts
            ]
            if matched:
                return "Trong phiên hiện tại, mình nhớ: " + "; ".join(matched) + "."
            return "Mình chưa có thông tin này trong phiên hiện tại."

        return "Mình đã ghi nhận chia sẻ của bạn trong phiên hiện tại."

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        # Fallback if live path is invoked without a wired LangChain agent.
        return self._reply_offline(thread_id, message)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
