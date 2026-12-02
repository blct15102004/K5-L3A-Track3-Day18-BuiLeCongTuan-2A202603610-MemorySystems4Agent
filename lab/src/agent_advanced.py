from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


_RECALL_FIELD_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên gì|tên mình|tên của mình|tên\b|mình là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|còn ở|sống ở đâu|đang ở|nơi mình đang sống|sống ở)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề gì|nghề nghiệp|làm nghề|nghề hiện tại|công việc hiện tại)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|phong cách)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:mối quan tâm|quan tâm chính|sở thích)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống gì)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|ăn gì|món yêu thích)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi con gì|thú cưng|con gì)\b", re.IGNORECASE)),
)

_RECALL_INTENT_RE = re.compile(
    r"(?:\?|\b(?:nhắc lại|tóm tắt|mô tả ngắn gọn mình là ai|cho mình biết|"
    r"bạn có biết|nhớ lại xem|mình tên gì|ở đâu|nghề gì|là gì|như thế nào|con gì|đâu mới là)\b)",
    re.IGNORECASE,
)


def _requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    fields: list[str] = []
    for field_key, pattern in _RECALL_FIELD_CUES:
        if pattern.search(text):
            fields.append(field_key)
    return fields


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent User.md, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, list[str]] = {}

        # Optional live mode (bonus) stays disabled unless explicitly configured.
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode, returning a dict with `response`."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path: extract -> persist -> compact -> measure -> respond."""

        scoped_thread = self._scoped_thread_id(user_id, thread_id)

        # 1. Extract stable profile facts from incoming message.
        updates = extract_profile_updates(message)

        # 2. Persist those facts into User.md for this user.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message into compact memory.
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Estimate prompt context load (User.md + summary + recent messages, user msg once).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        if self.compact_memory.keep_messages == 0:
            turn_prompt_tokens += estimate_tokens(message)

        # 5. Generate deterministic response using persisted profile and thread context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update counters.
        self.compact_memory.append(scoped_thread, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context tokens carried into one turn: User.md + summary + recent messages."""

        scoped_thread = f"{user_id}::{thread_id}"
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary)
        for msg in recent_messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer grounded in persisted User.md and compact context."""

        norm_msg = normalize_text(message)
        if not norm_msg:
            return "Mình đã nhận tin nhắn của bạn."

        facts = self.profile_store.facts(user_id)
        is_recall = bool(_RECALL_INTENT_RE.search(norm_msg))
        requested = _requested_fields(norm_msg)

        if is_recall:
            target_keys = requested if requested else list(facts.keys())
            items = [
                (PROFILE_FIELDS.get(key, key), facts[key])
                for key in target_keys
                if key in facts
            ]
            if items:
                style_pref = facts.get("response_style", "").casefold()
                if "bullet" in style_pref:
                    lines = [f"- {label}: {value}" for label, value in items]
                    return "\n".join(lines)
                return "; ".join(f"{label}: {value}" for label, value in items) + "."

            # Fallback to current thread summary if no profile fact matches.
            scoped_thread = f"{user_id}::{thread_id}"
            summary = str(self.compact_memory.context(scoped_thread).get("summary", "")).strip()
            if summary:
                return f"Tóm tắt ngữ cảnh hiện tại:\n{summary}"
            return "Mình chưa có thông tin này trong hồ sơ của bạn."

        return "Mình đã ghi nhận và cập nhật ngữ cảnh của bạn."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
