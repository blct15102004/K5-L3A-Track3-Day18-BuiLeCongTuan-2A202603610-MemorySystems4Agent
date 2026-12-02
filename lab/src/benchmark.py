from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear (NFC + casefold)."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic offline quality heuristic in [0.0, 5.0].

    Formula:
    - Fact coverage (0.0 to 3.5): 3.5 * (matched_expected / len(expected)) if expected else 0.0
    - Structure & conciseness (0.0 to 1.0):
        +0.5 if length >= 12 chars
        +0.5 if length <= 400 chars
    - Groundedness / honesty (0.0 to 0.5):
        +0.5 if hits > 0 and answer does not claim lack of info,
        OR if hits == 0 and answer honestly states missing info ("chưa có thông tin" / "không biết").
    Note: This is a lightweight string-based heuristic, not semantic LLM evaluation.
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    hits = sum(1 for item in expected if _norm(item) in norm_answer) if expected else 0

    coverage_score = 3.5 * (hits / len(expected)) if expected else 0.0

    structure_score = 0.0
    if len(cleaned) >= 12:
        structure_score += 0.5
    if len(cleaned) <= 400:
        structure_score += 0.5

    uncertainty_cues = ("chưa có thông tin", "không biết", "chưa nhớ")
    admits_missing = any(cue in norm_answer for cue in uncertainty_cues)
    grounded_score = 0.5 if (hits > 0 and not admits_missing) or (hits == 0 and admits_missing) else 0.0

    total = coverage_score + structure_score + grounded_score
    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations under the unified protocol."""

    _ = config
    unique_users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in unique_users:
            unique_users.append(uid)

    initial_sizes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    slug = agent_name.strip().lower().replace(" ", "_")
    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx + 1}"))

        train_thread = f"{slug}_{conv_id}_train_{conv_idx}"
        used_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{slug}_{conv_id}_recall_{conv_idx}_{q_idx}"
            used_threads.append(recall_thread)
            question = str(item["question"])
            expected = [str(x) for x in item.get("expected_contains", [])]

            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(tid)) for tid in used_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(tid)) for tid in used_threads)
    compactions = sum(int(agent.compaction_count(tid)) for tid in used_threads)

    final_sizes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}
    memory_growth_bytes = sum(final_sizes[uid] - initial_sizes[uid] for uid in unique_users)

    avg_recall = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_quality = (sum(quality_scores) / len(quality_scores)) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(
        table_data,
        headers=headers,
        tablefmt="github",
        floatfmt=("", "", "", ".2f", ".2f", "", ""),
    )


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> list[BenchmarkRow]:
    total_turns = sum(len(conv.get("turns", [])) for conv in conversations)
    total_recalls = sum(len(conv.get("recall_questions", [])) for conv in conversations)

    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    print(f"## {title} ({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions)")
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites offline."""

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    _run_suite("Standard Benchmark", standard, config)
    _run_suite("Long-Context Stress Benchmark", stress, config)


if __name__ == "__main__":
    main()
