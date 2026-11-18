"""Store traces on disk: JSON lines while collecting (crash-safe, resumable), Parquet at the end.

data/traces/
  questions.jsonl             the sampled benchmark questions
  experts/<model>.jsonl       one TraceRecord per question for one expert model
  combiner/<model>.jsonl      combiner TraceRecords (with the combined types)
  matching_scores.jsonl       question_id, expert_type_id, score
  *.parquet                   the same tables, written by export_parquet()
"""

import json
import re
from pathlib import Path
from typing import Any

from guthi.domain.models.trace_record import TraceRecord
from guthi.evaluation.benchmark_loader import BenchmarkQuestion

QUESTIONS_FILE = "questions.jsonl"
MATCHING_FILE = "matching_scores.jsonl"


def build_model_file_name(ollama_model: str) -> str:
    """A file name for a model: 'qwen2-math:1.5b' -> 'qwen2-math_1.5b'."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", ollama_model)


class TraceStore:
    """Reads and appends trace files under one directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save_questions(self, questions: list[BenchmarkQuestion]) -> None:
        self._write_lines(
            self.directory / QUESTIONS_FILE, [q.model_dump(mode="json") for q in questions]
        )

    def load_questions(self) -> list[BenchmarkQuestion]:
        return [
            BenchmarkQuestion.model_validate(r)
            for r in self._read_lines(self.directory / QUESTIONS_FILE)
        ]

    def append_expert_record(self, record: TraceRecord) -> None:
        self._append_line(self._expert_file(record.ollama_model), record.model_dump(mode="json"))

    def load_expert_records(self, ollama_model: str) -> list[TraceRecord]:
        return [
            TraceRecord.model_validate(r) for r in self._read_lines(self._expert_file(ollama_model))
        ]

    def append_combiner_record(self, record: TraceRecord) -> None:
        self._append_line(self._combiner_file(record.ollama_model), record.model_dump(mode="json"))

    def load_combiner_records(self, ollama_model: str) -> list[TraceRecord]:
        return [
            TraceRecord.model_validate(r)
            for r in self._read_lines(self._combiner_file(ollama_model))
        ]

    def save_matching_scores(self, rows: list[dict[str, Any]]) -> None:
        self._write_lines(self.directory / MATCHING_FILE, rows)

    def load_matching_scores(self) -> list[dict[str, Any]]:
        return self._read_lines(self.directory / MATCHING_FILE)

    def export_parquet(self) -> list[Path]:
        """Write a Parquet file next to every JSON lines file (needs the sim extra)."""
        import pandas as pd

        written: list[Path] = []
        for jsonl_file in sorted(self.directory.rglob("*.jsonl")):
            rows = self._read_lines(jsonl_file)
            if not rows:
                continue
            parquet_file = jsonl_file.with_suffix(".parquet")
            pd.DataFrame(rows).to_parquet(parquet_file, index=False)
            written.append(parquet_file)
        return written

    def _expert_file(self, ollama_model: str) -> Path:
        return self.directory / "experts" / f"{build_model_file_name(ollama_model)}.jsonl"

    def _combiner_file(self, ollama_model: str) -> Path:
        return self.directory / "combiner" / f"{build_model_file_name(ollama_model)}.jsonl"

    @staticmethod
    def _read_lines(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a line cut off by a crash
        return rows

    @staticmethod
    def _append_line(path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")

    @staticmethod
    def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row) + "\n")
