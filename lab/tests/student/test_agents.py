from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline LabConfig backed by tmp_path."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md supports read, write, single-occurrence edit, isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("tuan") == ""
    assert store.file_size("tuan") == 0

    initial = "# User Profile\n\n- Nơi ở hiện tại: Đà Nẵng\n- Ghi chú: thích Đà Nẵng\n"
    written_path = store.write_text("tuan", initial)
    assert written_path == store.path_for("tuan")
    assert store.read_text("tuan") == initial
    assert store.file_size("tuan") == len(initial.encode("utf-8"))

    # Edit replaces only the first occurrence and returns True.
    assert store.edit_text("tuan", "Đà Nẵng", "Huế") is True
    updated = store.read_text("tuan")
    assert "- Nơi ở hiện tại: Huế" in updated
    assert "- Ghi chú: thích Đà Nẵng" in updated

    # Missing target returns False without mutating the file.
    assert store.edit_text("tuan", "không có trong file", "X") is False
    assert store.read_text("tuan") == updated

    # Separate users do not share files.
    store.write_text("other_user", "# User Profile\n\n- Tên: Minh\n")
    assert "Minh" not in store.read_text("tuan")
    assert "Huế" not in store.read_text("other_user")

    # Unsafe path traversal IDs are rejected.
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent turns and earlier stable facts."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("tuan", "long-thread", "Mình tên là Công Tuấn và đang sống ở Huế.")
    assert agent.compaction_count("long-thread") == 0

    for idx in range(10):
        long_note = (
            f"Ghi chú phiên {idx}: hệ thống đang đo lượng ngữ cảnh cần xử lý khi cuộc hội thoại kéo dài "
            "nhiều lượt liên tiếp với nội dung kỹ thuật về bộ nhớ agent và tối ưu token. "
        ) * 2
        agent.reply("tuan", "long-thread", long_note)

    assert agent.compaction_count("long-thread") >= 2

    scoped_key = "tuan::long-thread"
    ctx = agent.compact_memory.context(scoped_key)
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "công tuấn" in ctx["summary"].casefold()
    assert len(ctx["messages"]) <= config.compact_keep_messages
    assert "phiên 9" in ctx["messages"][-2]["content"]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across fresh threads and restarts while Baseline forgets across threads."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    intro = "Mình tên là Công Tuấn. Mình đang sống ở Đà Nẵng và làm MLOps engineer."
    baseline.reply("tuan", "session-1", intro)
    advanced.reply("tuan", "session-1", intro)

    # Same thread: Baseline remembers.
    base_same = baseline.reply("tuan", "session-1", "Mình tên gì và làm nghề gì?")["response"].casefold()
    assert "công tuấn" in base_same and "mlops engineer" in base_same

    # Fresh thread: Baseline forgets and never creates User.md.
    base_fresh = baseline.reply("tuan", "session-2", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "công tuấn" not in base_fresh and "đà nẵng" not in base_fresh
    assert baseline.memory_file_size("tuan") == 0

    # Fresh thread on a brand-new AdvancedAgent instance: still recalls from User.md on disk.
    restarted = AdvancedAgent(config, force_offline=True)
    assert restarted.memory_file_size("tuan") > 0
    adv_fresh = restarted.reply(
        "tuan", "session-2", "Mình tên gì, đang ở đâu và làm nghề gì?"
    )["response"].casefold()
    assert "công tuấn" in adv_fresh
    assert "đà nẵng" in adv_fresh
    assert "mlops engineer" in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of Baseline vs Advanced on a long thread outside the bundled datasets."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    intro = "Mình tên là Tuấn và đồ uống yêu thích là trà ô long."
    baseline.reply("tuan", "stress-custom", intro)
    advanced.reply("tuan", "stress-custom", intro)

    for idx in range(25):
        turn = (
            f"Lượt thảo luận số {idx} về việc giảm chi phí ngữ cảnh cho agent chạy nhiều phiên, "
            "tách riêng dữ liệu ổn định trong hồ sơ và nén lịch sử cũ thành bản tóm tắt ngắn gọn. "
        ) * 3
        baseline.reply("tuan", "stress-custom", turn)
        advanced.reply("tuan", "stress-custom", turn)

    assert advanced.compaction_count("stress-custom") > 0
    assert baseline.compaction_count("stress-custom") == 0
    assert 0 < advanced.prompt_token_usage("stress-custom") < baseline.prompt_token_usage("stress-custom")

    # Even after heavy compaction, Advanced still answers cross-session recall accurately.
    recall = advanced.reply("tuan", "after-stress", "Mình tên gì và đồ uống yêu thích là gì?")["response"].casefold()
    assert "tuấn" in recall and "trà ô long" in recall


def test_recall_prompt_without_question_mark_does_not_corrupt_profile(tmp_path: Path) -> None:
    """Extra case: imperative recall requests without '?' must not overwrite stored profile facts."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("tuan", "t1", "Mình tên là Công Tuấn. Mình muốn bạn trả lời ngắn gọn thành 3 bullet.")
    ans = agent.reply("tuan", "t2", "Nhắc lại giúp mình tên và style trả lời mình thích.")["response"].casefold()

    assert "công tuấn" in ans
    assert "3 bullet" in ans
    assert agent.profile_store.facts("tuan").get("name") == "Công Tuấn"


def test_correction_noise_and_same_thread_name_isolation(tmp_path: Path) -> None:
    """Extra case: verify corrections, noise filtering, and user isolation on identical thread IDs."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("user_one", "shared-name", "Mình tên là Hoàng Nam. Mình đang sống ở Cần Thơ. Mình làm data engineer.")
    agent.reply("user_one", "shared-name", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Đà Lạt.")
    agent.reply("user_one", "shared-name", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("user_one", "shared-name", "CTO chỉ là câu đùa, nghề của mình vẫn là data engineer.")

    agent.reply("user_two", "shared-name", "Mình tên là Minh Thư. Mình đang sống ở Quy Nhơn.")

    ans_one = agent.reply("user_one", "fresh-one", "Hiện tại mình tên gì, đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "hoàng nam" in ans_one
    assert "đà lạt" in ans_one
    assert "data engineer" in ans_one
    assert "cần thơ" not in ans_one
    assert "tokyo" not in ans_one
    assert "cto" not in ans_one
    assert "minh thư" not in ans_one

    ans_two = agent.reply("user_two", "fresh-two", "Mình tên gì và đang ở đâu?")["response"].casefold()
    assert "minh thư" in ans_two and "quy nhơn" in ans_two
    assert "hoàng nam" not in ans_two and "đà lạt" not in ans_two
