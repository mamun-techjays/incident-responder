"""Incident memory (SPEC §5.5): past incidents in SQLite, searched by TF-IDF similarity.

Memory is advisory history from other incidents, never evidence about this one. Records hold
structured fields only, written by the harness: the simulator's alert title, enum values, and a
culprit that is one of the system's services. The summary is built from those fields, so no
model text is ever stored, and anything read back is still wrapped as untrusted data.

A new store is seeded with synthetic history from the ground truth of worlds generated from
`HISTORY_SEEDS`, which never overlap the eval dev and test seeds (`sim/seeds.py`). The store is in
memory by default, so each run starts from the same history; a file path makes it persistent.
"""

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

from responder.errors import ConfigError
from responder.sim.generator import generate
from responder.sim.metrics import SERVICES
from responder.sim.seeds import HISTORY_SEEDS
from responder.types import (
    ActionName,
    EscalationReason,
    FaultName,
    FaultType,
    IncidentMatch,
    IncidentRecord,
    Outcome,
)

IN_MEMORY: Final = ":memory:"
MAX_K: Final = 5
DEFAULT_K: Final = 3
HISTORY_SIZE: Final = 2 * len(FaultName)  # every incident type twice
_HISTORY_START: Final = date(2026, 10, 1)
_TOKEN: Final = re.compile(r"[a-z0-9]+")
_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    alert_text TEXT NOT NULL,
    summary TEXT NOT NULL,
    fault_type TEXT,
    culprit TEXT,
    fix_action TEXT,
    outcome TEXT NOT NULL,
    tags TEXT NOT NULL
)
"""
_COLUMNS: Final = (
    "id, created_at, alert_text, summary, fault_type, culprit, fix_action, outcome, tags"
)


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class IncidentMemory:
    """One SQLite store of past incidents. Not shared between threads at the same time."""

    def __init__(self, path: str | Path = IN_MEMORY, *, today: Callable[[], str] = _today) -> None:
        # check_same_thread=False: the UI may resume a run on another Streamlit thread; one
        # session uses its store from one thread at a time.
        try:
            self._db = sqlite3.connect(str(path), check_same_thread=False)
            self._db.execute(_SCHEMA)
        except sqlite3.Error as exc:
            raise ConfigError(f"cannot open incident memory at {path}: {exc}") from exc
        self._today = today
        self.persistent = str(path) != IN_MEMORY

    @classmethod
    def seeded(
        cls,
        path: str | Path = IN_MEMORY,
        seeds: Sequence[int] = HISTORY_SEEDS[:HISTORY_SIZE],
        *,
        today: Callable[[], str] = _today,
    ) -> "IncidentMemory":
        """A store holding the synthetic history, added only if the store is empty."""
        memory = cls(path, today=today)
        if memory.count() == 0:
            seed_history(memory, seeds)
        return memory

    def count(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM incidents").fetchone()
        return int(row[0])

    def remember(
        self,
        *,
        alert_text: str,
        fault_type: FaultType | None,
        culprit: str | None,
        fix_action: ActionName | None,
        outcome: Outcome,
        reason: EscalationReason | None = None,
        created_at: str | None = None,
    ) -> IncidentRecord:
        """Store one incident; the summary and tags are built here from the fields."""
        where = culprit if culprit in SERVICES else None
        summary = summarize(fault_type, where, fix_action, outcome, reason)
        tags = _tags(alert_text, fault_type, where, fix_action, outcome, reason)
        when = created_at or self._today()
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO incidents (created_at, alert_text, summary, fault_type, culprit, "
                "fix_action, outcome, tags) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    when,
                    alert_text,
                    summary,
                    fault_type.value if fault_type else None,
                    where,
                    fix_action.value if fix_action else None,
                    outcome.value,
                    json.dumps(tags),
                ),
            )
        return IncidentRecord(
            id=f"inc_{cursor.lastrowid}",
            created_at=when,
            alert_text=alert_text,
            summary=summary,
            fault_type=fault_type,
            culprit=where,
            fix_action=fix_action,
            outcome=outcome,
            tags=tags,
        )

    def records(self) -> list[IncidentRecord]:
        rows = self._db.execute(f"SELECT {_COLUMNS} FROM incidents ORDER BY id").fetchall()  # noqa: S608 - constant column list
        return [_record(row) for row in rows]

    def search(self, query: str, k: int = DEFAULT_K) -> list[IncidentMatch]:
        """The `k` records most similar to `query` (TF-IDF cosine), best first, newest on ties.

        Records with no word in common with the query are left out, and a record that repeats a
        better match's alert and summary is shown once (the newest), so `k` slots show `k`
        different past incidents.
        """
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be 1-{MAX_K}")
        records = self.records()
        documents = [Counter(_tokens(_text(record))) for record in records]
        weights = _idf(documents)
        wanted = _vector(Counter(_tokens(query)), weights)
        scored = []
        for record, document in zip(records, documents, strict=True):
            score = _cosine(wanted, _vector(document, weights))
            if score > 0:
                scored.append(IncidentMatch(record=record, score=round(score, 3)))
        scored.sort(key=lambda match: (-match.score, -_number(match.record.id)))
        seen: set[tuple[str, str]] = set()
        distinct = []
        for match in scored:
            key = (match.record.alert_text, match.record.summary)
            if key not in seen:
                seen.add(key)
                distinct.append(match)
        return distinct[:k]

    def close(self) -> None:
        self._db.close()


def seed_history(memory: IncidentMemory, seeds: Sequence[int]) -> None:
    """Add one past incident per seed, from the ground truth of the world that seed generates.

    Seed `HISTORY_SEEDS[i]` gets incident type `i mod 10`, so the default 20 seeds hold every
    type twice. Only history seeds are accepted, so no eval scenario can leak into memory.
    """
    faults = list(FaultName)
    for seed in seeds:
        if seed not in HISTORY_SEEDS:
            raise ValueError(f"seed {seed} is not a history seed; memory uses HISTORY_SEEDS only")
        index = seed - HISTORY_SEEDS.start
        _, scenario = generate(seed, faults[index % len(faults)], "medium")
        truth = scenario.ground_truth
        fix = truth.primary_fix
        memory.remember(
            alert_text=scenario.alert.title,
            fault_type=truth.fault_type,
            culprit=truth.culprit_service,
            fix_action=fix.action if fix else None,
            outcome=Outcome.RESOLVED if fix else Outcome.ESCALATED,
            reason=None if fix else "external_cause",
            created_at=(_HISTORY_START + timedelta(days=index)).isoformat(),
        )


def summarize(
    fault_type: FaultType | None,
    culprit: str | None,
    fix_action: ActionName | None,
    outcome: Outcome,
    reason: EscalationReason | None,
) -> str:
    """One line built from enum values and a service name only."""
    cause = fault_type.value if fault_type else "no cause found"
    where = f" in {culprit}" if culprit else " outside the system or not found"
    if outcome is Outcome.RESOLVED and fix_action is not None:
        return f"{cause}{where}; {fix_action.value} cleared the alert (verified)."
    escalated = f"escalated ({reason})" if reason else "escalated"
    return f"{cause}{where}; {escalated}; no fix was verified."


def _tags(
    alert_text: str,
    fault_type: FaultType | None,
    culprit: str | None,
    fix_action: ActionName | None,
    outcome: Outcome,
    reason: EscalationReason | None,
) -> list[str]:
    alerting = [word for word in alert_text.split()[:1] if word in SERVICES]
    values = [*alerting, culprit, fault_type, fix_action, outcome.value, reason]
    return list(dict.fromkeys(str(value) for value in values if value))


def _record(row: tuple[object, ...]) -> IncidentRecord:
    number, created_at, alert_text, summary, fault_type, culprit, fix_action, outcome, tags = row
    return IncidentRecord(
        id=f"inc_{number}",
        created_at=str(created_at),
        alert_text=str(alert_text),
        summary=str(summary),
        fault_type=FaultType(str(fault_type)) if fault_type else None,
        culprit=str(culprit) if culprit else None,
        fix_action=ActionName(str(fix_action)) if fix_action else None,
        outcome=Outcome(str(outcome)),
        tags=json.loads(str(tags)),
    )


def _number(record_id: str) -> int:
    return int(record_id.removeprefix("inc_"))


def _text(record: IncidentRecord) -> str:
    return " ".join([record.alert_text, record.summary, *record.tags])


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _idf(documents: Sequence[Counter[str]]) -> dict[str, float]:
    count = len(documents)
    frequency: Counter[str] = Counter(word for document in documents for word in document)
    return {word: math.log((1 + count) / (1 + df)) + 1 for word, df in frequency.items()}


def _vector(counts: Counter[str], weights: dict[str, float]) -> dict[str, float]:
    return {word: n * weights[word] for word, n in counts.items() if word in weights}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(value * b[word] for word, value in a.items() if word in b)
    if dot == 0:
        return 0.0
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm
