from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {
    unicodedata.normalize("NFC", label).casefold(): key
    for key, label in PROFILE_FIELDS.items()
}
for _k in PROFILE_FIELDS:
    _LABEL_TO_FIELD[_k.casefold()] = _k

_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_QUESTION_PATTERNS = (
    re.compile(r"\?\s*$"),
    re.compile(
        r"\b(?:phải không|có phải|là gì|ở đâu|tên gì|nghề gì|con gì|như thế nào|"
        r"có biết\b.+\bkhông|có sống ở\b.+\bkhông|còn ở\b.+\bkhông|"
        r"đâu mới là|nhắc lại giúp mình|nhắc lại style|hãy nhắc ngắn gọn|"
        r"tóm tắt ngắn về mình|bạn thử nhớ lại|bạn có thể nhắc lại)\b",
        re.IGNORECASE,
    ),
)

_HYPOTHETICAL_NOISE_RE = re.compile(
    r"(?:đừng lấy\b.+\blàm nơi ở|đừng nói\b.+\bnữa|thông tin cũ|ví dụ cũ)",
    re.IGNORECASE,
)

_JOKE_RE = re.compile(r"(?:chỉ là câu đùa|đùa với|nói đùa)", re.IGNORECASE)

_LOCATION_NEG_BEFORE_RE = re.compile(
    r"(?:không còn ở|không còn sống ở|không sống ở|không ở|không phải ở|"
    r"chứ không còn ở|lúc đầu[^,.;]*|trước đây[^,.;]*|trước kia[^,.;]*|"
    r"trước đó[^,.;]*|từng ở|từng sống ở|nhắc lại|đừng lấy|đừng nhắc|"
    r"đi họp ở|bay ra họp|công tác ở|du lịch ở)\s*$",
    re.IGNORECASE,
)

_LOCATION_NEG_AFTER_RE = re.compile(
    r"^\s*(?:chỉ là nơi|chỉ là chỗ|không phải nơi ở|chứ không phải nơi ở|"
    r"như ví dụ cũ|là thông tin cũ|mình không sống ở đó)",
    re.IGNORECASE,
)

_LOCATION_POS_BEFORE_RE = re.compile(
    r"(?:đang sống ở|chuyển sang sống ở|chuyển sang ở|chuyển đến|chuyển tới|"
    r"chuyển về|chuyển ra|chuyển vào|sống ở|sống tại|đang ở|hiện ở|hiện tại ở|"
    r"vẫn ở|mình ở|tôi ở|nơi ở hiện tại là|nơi ở mới là|nơi ở là|"
    r"đang làm việc ở)\s*$",
    re.IGNORECASE,
)

_LOCATION_CORRECTION_RE = re.compile(
    r"(?:giờ|hiện tại|thực ra|chuyển sang|cập nhật|mới)",
    re.IGNORECASE,
)

_LOCATION_FROM_TO_RE = re.compile(
    r"(?:cập nhật|chuyển|đổi)\s+(?:nơi ở\s+)?từ\s+([^,.;!?]+?)\s+(?:sang|qua|đến|tới)\s+([^,.;!?]+)",
    re.IGNORECASE,
)

_PROFESSION_NEG_CLAUSE_RE = re.compile(
    r"(?:không còn làm|không còn là|không phải là|đừng nói|chỉ là câu đùa|"
    r"nói đùa|đùa với|thông tin cũ|giống case|ví dụ cũ|hay là chuyển sang)",
    re.IGNORECASE,
)

_PROFESSION_PATTERNS = (
    re.compile(
        r"(?:nghề nghiệp hiện tại|nghề nghiệp|nghề của mình|nghề hiện tại|công việc hiện tại)"
        r"\s+(?:thì\s+)?(?:vẫn là|hiện là|là)\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:mình|tôi|hiện|đang|vẫn|và)\s+(?:đang\s+|vẫn\s+)?làm\s+"
        r"(?:nghề\s+|vị trí\s+|vai trò\s+)?([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:chuyển sang làm|chuyển sang|đổi sang)\s+(?:nghề\s+|vị trí\s+)?([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[:,;]\s*)nghề\s+(?!nghiệp\b|cũ\b|mới\b|của\b|hiện\b|gì\b)([^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_PROFESSION_TAIL_CUT_RE = re.compile(
    r"\s+(?:cho|tại|ở|với|chứ|nhưng|vì|nên|nữa|nhé|nha|thôi|để|không đổi)\b.*$",
    re.IGNORECASE,
)

_PROFESSION_INVALID_PREFIXES = (
    "việc ",
    "việc",
    "sạch ",
    "bài ",
    "test ",
    "sống ",
    "ở ",
    "benchmark",
    "được ",
    "gì",
)

_NAME_PATTERNS = (
    re.compile(
        r"(?<!giúp\s)(?:mình tên là|tôi tên là|tên mình là|tên tôi là|mình tên|tôi tên)\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:nhắc lại[^:]*:\s*|thứ nhất\s*,\s*)tên(?:\s+mình)?(?:\s+là)?\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_NAME_TAIL_CUT_RE = re.compile(
    r"(?:^|\s+)(?:và|hiện|đang|ở|làm|nghề|nơi ở|còn|nhé|nha|hay|hoặc)\b.*$",
    re.IGNORECASE,
)

_STYLE_KEYWORDS_RE = re.compile(
    r"(?:ngắn gọn|ngắn|bullet|ví dụ|trade-off|rõ ý|cấu trúc|lan man|định lượng|súc tích|chi tiết|thực tế|thực chiến)",
    re.IGNORECASE,
)

_STYLE_PATTERNS = (
    re.compile(
        r"(?:mình\s+(?:vẫn\s+)?muốn\s+(?:bạn\s+)?(?:trả lời|style trả lời|câu trả lời(?:\s+theo\s+dạng)?)|"
        r"hãy\s+trả lời(?:\s+thành)?|"
        r"style trả lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?(?:\s*:\s*|\s+là\s+)|"
        r"cách giải thích)\s*(?:thành\s+|theo\s+|dạng\s+)?([^.;!?]+)",
        re.IGNORECASE,
    ),
)

_STYLE_TAIL_CUT_RE = re.compile(
    r"\s+(?:như mình từng nhắc|khi nói về\b.*|khi có thể|nếu có thể)$",
    re.IGNORECASE,
)

_DRINK_PATTERNS = (
    re.compile(
        r"(?:đồ uống yêu thích|thức uống yêu thích)\s*(?:của mình\s*)?(?:vẫn là|là|:)\s*([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:mình\s+vẫn\s+uống|mình\s+thích\s+uống)\s+([^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_DRINK_TAIL_CUT_RE = re.compile(
    r"\s+(?:như cũ|nhưng|để|mỗi ngày|vào buổi|nhé|nha)\b.*$",
    re.IGNORECASE,
)

_FOOD_PATTERNS = (
    re.compile(
        r"(?:món ăn yêu thích|món yêu thích)\s*(?:của mình\s*)?(?:vẫn là|là|:)\s*([^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:mình\s+(?:thích\s+)?ăn)\s+([^,.;!?]+?)\s+(?:và thấy đúng là món ruột|là món ruột|là món yêu thích)",
        re.IGNORECASE,
    ),
)

_PET_PATTERNS = (
    re.compile(
        r"(?:mình|tôi|nhà mình)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|em\s+)?([^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_INTEREST_PATTERNS = (
    re.compile(
        r"(?:mình đang quan tâm(?:\s+nhiều)?\s+đến|mình quan tâm\s+(?:đến|tới)|"
        r"mình\s+(?:vẫn\s+)?thích)\s+([^.;!?]+)",
        re.IGNORECASE,
    ),
)

_INTEREST_IGNORE_RE = re.compile(
    r"(?:cách giải thích|cách trình bày|kiểu trả lời|kiểu khái quát|tin này|markdown|"
    r"quá lan man|chạy bộ|nghe lo-fi|uống|cà phê|ăn|so sánh)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _merge_unique_csv(existing: str, incoming: str, max_items: int = 6) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in (existing, incoming):
        for raw in re.split(r"\s*,\s*", chunk or ""):
            item = normalize_text(raw).strip(" .;:")
            if not item:
                continue
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                parts.append(item)
    return ", ".join(parts[:max_items])


def _merge_style(existing: str, incoming: str) -> str:
    old = normalize_text(existing)
    new = normalize_text(incoming)
    if not old:
        return new
    if not new:
        return old

    new_cf = new.casefold()
    old_cf = old.casefold()

    # If the user explicitly asks to switch away from concise answers, replace directly.
    if any(cue in new_cf for cue in ("chi tiết", "đổi sang", "không muốn ngắn", "không ngắn", "dài hơn")):
        return new

    # Preserve core concise / 3-bullet cues when a follow-up adds complementary style preferences.
    result = new
    if "ngắn gọn" in old_cf and "ngắn gọn" not in result.casefold():
        result = f"ngắn gọn, {result}"
    if "3 bullet" in old_cf and "3 bullet" not in result.casefold():
        result = f"{result} (3 bullet)"
    return normalize_text(result)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        cleaned = user_id.strip()
        if (
            not cleaned
            or ".." in cleaned
            or "/" in cleaned
            or "\\" in cleaned
            or ":" in cleaned
            or not _SAFE_USER_ID_RE.match(cleaned)
        ):
            raise ValueError(f"Unsafe or invalid user_id: {user_id!r}")

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / cleaned / "User.md")
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"User profile path escapes root_dir: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        content = self.read_text(user_id)
        if not content.strip():
            return {}
        parsed: dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped.startswith("- ") or ":" not in stripped:
                continue
            raw_label, raw_value = stripped[2:].split(":", 1)
            label_norm = normalize_text(raw_label).casefold()
            value = normalize_text(raw_value)
            if not value:
                continue
            field_key = _LABEL_TO_FIELD.get(label_norm, normalize_text(raw_label))
            parsed[field_key] = value
        return parsed

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Persist extracted facts into `User.md`, replacing superseded values."""

        clean_updates = {
            k: normalize_text(v)
            for k, v in updates.items()
            if isinstance(k, str) and isinstance(v, str) and normalize_text(v)
        }
        if not clean_updates:
            return None

        current_facts = self.facts(user_id)
        changed = False
        for key, new_val in clean_updates.items():
            old_val = current_facts.get(key, "")
            if key == "interests" and old_val:
                merged = _merge_unique_csv(old_val, new_val)
            elif key == "response_style" and old_val:
                merged = _merge_style(old_val, new_val)
            else:
                merged = new_val
            if merged != old_val:
                current_facts[key] = merged
                changed = True

        path = self.path_for(user_id)
        if not changed and path.exists():
            return path

        lines = ["# User Profile", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in current_facts]
        extra_keys = [k for k in current_facts if k not in PROFILE_FIELDS]
        for key in ordered_keys + extra_keys:
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- {label}: {current_facts[key]}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    return any(pattern.search(s) for pattern in _QUESTION_PATTERNS)


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _NAME_TAIL_CUT_RE.sub("", match.group(1))
        candidate = normalize_text(candidate).strip(" .,:;\"'")
        if candidate and len(candidate) <= 60 and not _is_question(candidate):
            return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    if _HYPOTHETICAL_NOISE_RE.search(sentence):
        return None

    from_to = _LOCATION_FROM_TO_RE.search(sentence)
    if from_to:
        target_locs = find_known_locations(from_to.group(2))
        if target_locs:
            return target_locs[0][0]

    locations = find_known_locations(sentence)
    if not locations:
        return None

    best_loc: str | None = None
    best_score = -1

    for loc, pos in locations:
        left_start = max(0, pos - 60)
        left_window = sentence[left_start:pos]
        # Restrict left window to the current clause when a clause boundary exists.
        clause_split = re.split(r"[,;:]|\b(?:nhưng|chứ|dù)\b", left_window, flags=re.IGNORECASE)
        left_clause = clause_split[-1] if clause_split else left_window

        right_window = sentence[pos + len(loc) : pos + len(loc) + 60]
        right_clause = re.split(r"[.;!?]", right_window)[0]

        if _LOCATION_NEG_BEFORE_RE.search(left_clause) or _LOCATION_NEG_AFTER_RE.search(right_clause):
            continue

        # Also check if "từ <loc> sang" appears.
        if re.search(r"\btừ\s*$", left_clause, re.IGNORECASE) and re.search(
            r"^\s*(?:sang|qua|đến|tới)\b", right_clause, re.IGNORECASE
        ):
            continue

        if not _LOCATION_POS_BEFORE_RE.search(left_clause):
            continue

        score = 1
        if _LOCATION_CORRECTION_RE.search(left_window):
            score += 2
        if score >= best_score:
            best_score = score
            best_loc = loc

    return best_loc


def _extract_profession(sentence: str) -> str | None:
    if _HYPOTHETICAL_NOISE_RE.search(sentence):
        return None

    clauses = re.split(r"[,;]|\b(?:chứ|nhưng)\b", sentence, flags=re.IGNORECASE)
    found: str | None = None
    for clause in clauses:
        clause = normalize_text(clause)
        if not clause:
            continue
        if _PROFESSION_NEG_CLAUSE_RE.search(clause) or _JOKE_RE.search(clause):
            continue

        for pattern in _PROFESSION_PATTERNS:
            match = pattern.search(clause)
            if not match:
                continue
            candidate = _PROFESSION_TAIL_CUT_RE.sub("", match.group(1))
            candidate = normalize_text(candidate).strip(" .,:;\"'")
            cand_cf = candidate.casefold()
            if not candidate or len(candidate) > 60:
                continue
            if any(cand_cf.startswith(prefix) for prefix in _PROFESSION_INVALID_PREFIXES):
                continue
            if find_known_locations(candidate):
                continue
            found = candidate
            break

    return found


def _extract_response_style(sentence: str) -> str | None:
    if "hỏi lại về style" in sentence.casefold() or "nhớ luôn style" in sentence.casefold():
        return None
    for pattern in _STYLE_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _STYLE_TAIL_CUT_RE.sub("", match.group(1))
        candidate = normalize_text(candidate).strip(" .,:;\"'")
        if candidate and _STYLE_KEYWORDS_RE.search(candidate):
            return candidate
    return None


def _extract_drink(sentence: str) -> str | None:
    for pattern in _DRINK_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _DRINK_TAIL_CUT_RE.sub("", match.group(1))
        candidate = normalize_text(candidate).strip(" .,:;\"'")
        if candidate and len(candidate) <= 50:
            return candidate
    return None


def _extract_food(sentence: str) -> str | None:
    for pattern in _FOOD_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = normalize_text(match.group(1)).strip(" .,:;\"'")
        if candidate and len(candidate) <= 50:
            return candidate
    return None


def _extract_pet(sentence: str) -> str | None:
    for pattern in _PET_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = normalize_text(match.group(1)).strip(" .,:;\"'")
        if candidate and len(candidate) <= 50:
            return candidate
    return None


def _extract_interests(sentence: str) -> str | None:
    if "không thích" in sentence.casefold():
        return None
    for pattern in _INTEREST_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        raw_list = re.split(r"\s+(?:vì|để|nên|khi|nhưng)\b", match.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        raw_head = normalize_text(raw_list)
        if not raw_head or re.match(
            r"^(?:hơn là\b|cách\b|kiểu\b|tin này\b|markdown\b|so sánh\b|uống\b|ăn\b|chạy bộ\b|nghe\b|câu trả lời\b)",
            raw_head,
            re.IGNORECASE,
        ):
            continue
        # Split by commas and "và".
        raw_items = re.split(r"\s*,\s*|\s+và\s+", raw_head)
        kept: list[str] = []
        for item in raw_items:
            cleaned = normalize_text(item).strip(" .,:;\"'")
            if not cleaned or len(cleaned) > 45:
                continue
            if _INTEREST_IGNORE_RE.search(cleaned):
                continue
            kept.append(cleaned)
        if kept:
            return ", ".join(kept)
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable structured profile facts."""

    if not isinstance(message, str) or not message.strip():
        return {}

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = (
                _merge_style(updates["response_style"], style)
                if "response_style" in updates
                else style
            )

        drink = _extract_drink(sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _extract_food(sentence)
        if food:
            updates["favorite_food"] = food

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = (
                _merge_unique_csv(updates["interests"], interests)
                if "interests" in updates
                else interests
            )

    return updates


def _condense_message(content: str, max_chars: int = 96) -> str:
    text = normalize_text(content)
    if not text:
        return ""
    sentences = split_sentences(text)
    first = sentences[0] if sentences else text
    if len(first) <= max_chars:
        return first
    return first[: max_chars - 3].rstrip() + "..."


def _render_summary(facts: dict[str, str], notes: list[str], max_items: int = 6) -> str:
    lines: list[str] = []
    if facts:
        fact_parts = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]
        lines.append("Facts: " + "; ".join(fact_parts))
    for note in notes[-max_items:]:
        lines.append(f"- {note}")
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = str(msg.get("content", ""))
        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                if k == "interests" and k in facts:
                    facts[k] = _merge_unique_csv(facts[k], v)
                elif k == "response_style" and k in facts:
                    facts[k] = _merge_style(facts[k], v)
                else:
                    facts[k] = v

        snippet = _condense_message(content)
        if not snippet:
            continue
        dedupe_key = snippet[:48].casefold()
        if dedupe_key in seen_notes:
            continue
        seen_notes.add(dedupe_key)
        notes.append(f"{role}: {snippet}")

    return _render_summary(facts, notes, max_items=max_items)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads: keep recent messages and compress older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "_summary_facts": {},
                "_summary_notes": [],
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(item["content"]) for item in messages
        )

        keep = max(0, int(self.keep_messages))
        if total_tokens <= self.threshold_tokens or len(messages) <= keep:
            return

        cutoff = len(messages) - keep
        older = messages[:cutoff]
        recent = messages[cutoff:]

        facts: dict[str, str] = thread["_summary_facts"]  # type: ignore[assignment]
        notes: list[str] = thread["_summary_notes"]  # type: ignore[assignment]
        seen_notes = {note[:48].casefold() for note in notes}

        for msg in older:
            msg_role = str(msg.get("role", "user")).strip() or "user"
            msg_content = str(msg.get("content", ""))
            if msg_role == "user":
                for k, v in extract_profile_updates(msg_content).items():
                    if k == "interests" and k in facts:
                        facts[k] = _merge_unique_csv(facts[k], v)
                    elif k == "response_style" and k in facts:
                        facts[k] = _merge_style(facts[k], v)
                    else:
                        facts[k] = v

            snippet = _condense_message(msg_content)
            if not snippet:
                continue
            entry = f"{msg_role}: {snippet}"
            dedupe_key = entry[:48].casefold()
            if dedupe_key not in seen_notes:
                seen_notes.add(dedupe_key)
                notes.append(entry)

        # Keep bounded notes so summary stays compact over repeated compactions.
        max_notes = 6
        if len(notes) > max_notes:
            del notes[:-max_notes]

        thread["messages"] = recent
        thread["summary"] = _render_summary(facts, notes, max_items=max_notes)
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if thread is None:
            return 0
        return int(thread["compactions"])
