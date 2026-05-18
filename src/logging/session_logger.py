from __future__ import annotations

from datetime import datetime
import csv
from pathlib import Path
from typing import Any

from ..config import LOGS_DIR
from ..models import ItemMetricsRecord, SessionMetrics

_ITEM_FIELDS = [
    "session_id",
    "mode",
    "round_name",
    "item_id",
    "trash_type",
    "grabbed",
    "grab_duration_s",
    "dropped_correctly",
    "ai_correct",
    "ai_confidence",
]


class SessionLogger:
    def __init__(self, mode: str, *, ai_assist: bool) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_id = f"{mode}_{stamp}"
        self._items_file = LOGS_DIR / f"{self._session_id}_items.csv"
        self._mode = mode
        self._ai_assist = ai_assist

    @property
    def session_id(self) -> str:
        return self._session_id

    def log_item(self, record: ItemMetricsRecord) -> None:
        row: dict[str, Any] = {
            "session_id": self._session_id,
            "mode": self._mode,
            "round_name": record.round_name,
            "item_id": record.item_id,
            "trash_type": record.trash_type,
            "grabbed": record.grabbed,
            "grab_duration_s": (
                round(record.grab_duration_s, 4)
                if record.grab_duration_s is not None
                else ""
            ),
            "dropped_correctly": (
                record.dropped_correctly if record.dropped_correctly is not None else ""
            ),
            "ai_correct": record.ai_correct if self._ai_assist else "",
            "ai_confidence": (
                round(record.ai_confidence, 6)
                if self._ai_assist and record.ai_confidence is not None
                else ""
            ),
        }
        self._append_csv_row(self._items_file, row, _ITEM_FIELDS)

    def write_session_footer(self, metrics: SessionMetrics, elapsed_s: float) -> None:
        path = LOGS_DIR / "sessions.csv"
        row = {
            "session_id": self._session_id,
            "mode": metrics.mode,
            "ai_assist": metrics.ai_assist,
            "elapsed_s": round(elapsed_s, 4),
            "item_count": len(metrics.items),
        }
        self._append_csv_row(
            path,
            row,
            ["session_id", "mode", "ai_assist", "elapsed_s", "item_count"],
        )

    def _append_csv_row(self, path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
        needs_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if needs_header:
                writer.writeheader()
            writer.writerow(row)
