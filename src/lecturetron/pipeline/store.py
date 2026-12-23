"""SQLite-backed chunk store.

With the cache enabled, each chunk result commits as soon as the chunk finishes,
so a crash or a Ctrl-C costs the chunk in flight and nothing earlier.

Design:

- chunks holds one row per chunk, keyed by chunk_key: a digest of the audio
  slice and the settings fingerprint. A change to either changes the key, and
  the stale row is never read again.
- WAL mode plus synchronous=NORMAL commits after every chunk without fsync
  storms and stays crash-safe.
- Results are stored as compressed JSON, so a whole lecture's segments fit in
  a few hundred KB.
- runs is an append-only journal for lecturetron status and bench.

No table depends on a model, so a new engine takes a cache miss on every chunk.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lecturetron.errors import ConfigError
from lecturetron.logging_setup import get_logger
from lecturetron.types import ChunkPlan, JobState, Segment, digest_of

__all__ = [
    "ChunkDiagnostic",
    "ChunkResult",
    "ChunkStore",
    "RunChunkDiagnostic",
    "StoredRun",
    "open_store",
]

log = get_logger(__name__)

_SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_key      TEXT PRIMARY KEY,
    chunk_id       TEXT NOT NULL,
    project        TEXT NOT NULL DEFAULT '',
    plan_fingerprint TEXT NOT NULL DEFAULT '',
    audio_digest   TEXT NOT NULL DEFAULT '',
    start_s        REAL NOT NULL,
    end_s          REAL NOT NULL,
    model_id       TEXT NOT NULL DEFAULT '',
    device         TEXT NOT NULL DEFAULT '',
    language       TEXT,
    payload        BLOB NOT NULL,
    segments       INTEGER NOT NULL DEFAULT 0,
    words          INTEGER NOT NULL DEFAULT 0,
    audio_seconds  REAL NOT NULL DEFAULT 0,
    elapsed_s      REAL NOT NULL DEFAULT 0,
    realtime_factor REAL,
    attempts       INTEGER NOT NULL DEFAULT 1,
    created_at     REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_plan ON chunks(plan_fingerprint, chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_created ON chunks(created_at);

CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at      REAL NOT NULL,
    finished_at     REAL,
    model_id        TEXT,
    device          TEXT,
    state           TEXT NOT NULL,
    plan_fingerprint TEXT,
    chunks_total    INTEGER NOT NULL DEFAULT 0,
    chunks_cached   INTEGER NOT NULL DEFAULT 0,
    chunks_done     INTEGER NOT NULL DEFAULT 0,
    chunks_failed   INTEGER NOT NULL DEFAULT 0,
    audio_seconds   REAL NOT NULL DEFAULT 0,
    elapsed_s       REAL NOT NULL DEFAULT 0,
    realtime_factor REAL,
    notes           TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS exports (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    format     TEXT NOT NULL,
    path       TEXT NOT NULL,
    bytes      INTEGER NOT NULL DEFAULT 0,
    segments   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS run_chunks (
    run_id          INTEGER NOT NULL,
    chunk_id        TEXT NOT NULL,
    start_s         REAL NOT NULL,
    end_s           REAL NOT NULL,
    state           TEXT NOT NULL,
    model_id        TEXT NOT NULL DEFAULT '',
    device          TEXT NOT NULL DEFAULT '',
    segments        INTEGER NOT NULL DEFAULT 0,
    words           INTEGER NOT NULL DEFAULT 0,
    audio_seconds   REAL NOT NULL DEFAULT 0,
    elapsed_s       REAL NOT NULL DEFAULT 0,
    realtime_factor REAL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    cached          INTEGER NOT NULL DEFAULT 0,
    error           TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(run_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_run_chunks_run ON run_chunks(run_id, start_s);
"""


@dataclass(slots=True)
class ChunkResult:
    """One cached chunk transcription."""

    chunk_id: str
    segments: list[Segment]
    model_id: str = ""
    device: str = ""
    language: str | None = None
    elapsed_s: float = 0.0
    realtime_factor: float | None = None
    audio_seconds: float = 0.0
    attempts: int = 1
    cached: bool = False

    @property
    def segments_count(self) -> int:
        return len(self.segments)

    @property
    def words_count(self) -> int:
        return sum(len(s.words) for s in self.segments)


@dataclass(slots=True)
class StoredRun:
    id: int
    started_at: float
    finished_at: float | None
    model_id: str | None
    device: str | None
    state: JobState
    chunks_total: int
    chunks_cached: int
    chunks_done: int
    chunks_failed: int
    audio_seconds: float
    elapsed_s: float
    realtime_factor: float | None
    notes: str
    plan_fingerprint: str | None = None


@dataclass(frozen=True, slots=True)
class ChunkDiagnostic:
    """Persisted metrics for one completed chunk checkpoint."""

    chunk_id: str
    start_s: float
    end_s: float
    model_id: str
    device: str
    segments: int
    words: int
    audio_seconds: float
    elapsed_s: float
    realtime_factor: float | None
    attempts: int


@dataclass(frozen=True, slots=True)
class RunChunkDiagnostic:
    """One chunk's outcome within a particular run."""

    run_id: int
    chunk_id: str
    start_s: float
    end_s: float
    state: str
    model_id: str
    device: str
    segments: int
    words: int
    audio_seconds: float
    elapsed_s: float
    realtime_factor: float | None
    attempts: int
    cached: bool
    error: str


class ChunkStore:
    """Thin, explicit wrapper around the SQLite state file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread stays at its default True on purpose. The runner keeps
        # every store call on the pipeline thread: _transcribe_parallel's pool
        # transcribes, then the parent thread writes through PipelineRunner
        # ._cache_chunk. A cross-thread call here is a bug and must raise.
        # check_same_thread=False does not fix that: two threads calling
        # execute() on one Connection still raise ProgrammingError.
        try:
            self._conn = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            self._init()
        except sqlite3.OperationalError as exc:
            # A locked state file is another process holding it. The advice
            # differs from a corrupt one, so the two are told apart.
            msg = (
                f"the state file {self.path.name} is locked ({exc}). "
                "Another running process holds it. Close it and try again."
            )
            raise ConfigError(msg) from exc
        except sqlite3.DatabaseError as exc:
            # A corrupt state file is the moment a clean message matters, and
            # the chunks in it are recomputable, so the answer names the file
            # to delete.
            msg = (
                f"the state file {self.path.name} is unreadable ({exc}). "
                "Delete it and run again; the chunks are recomputed."
            )
            raise ConfigError(msg) from exc

    # -- lifecycle ---------------------------------------------------------
    def _init(self) -> None:
        # executescript() issues its own COMMIT, so it must not run inside the
        # explicit transaction opened by transaction().
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(_SCHEMA_VERSION),),
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        if self._conn.in_transaction:
            yield self._conn
            return
        self._conn.execute("BEGIN")
        try:
            yield self._conn
        except BaseException:
            # The rollback covers the interrupt as well. An exception that
            # only Exception catches left the transaction open, and the
            # runner committed it afterwards.
            self._conn.execute("ROLLBACK")
            raise
        else:
            if self._conn.in_transaction:
                self._conn.execute("COMMIT")

    def begin_group(self) -> None:
        """Open a write transaction that a checkpoint group will close."""
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN")

    def commit_group(self) -> None:
        """Commit an open checkpoint group."""
        if self._conn.in_transaction:
            self._conn.execute("COMMIT")

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):  # pragma: no cover
            self._conn.execute("PRAGMA optimize")
        with contextlib.suppress(sqlite3.Error):
            self.commit_group()
        self._conn.close()

    def __enter__(self) -> ChunkStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- pragmas -----------------------------------------------------------
    def _tune(self) -> None:
        cur = self._conn
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA temp_store=MEMORY")
        cur.execute("PRAGMA cache_size=-32000")

    # -- keys --------------------------------------------------------------
    @staticmethod
    def chunk_key(
        *,
        audio_digest: str,
        chunk_id: str,
        plan_fingerprint: str,
        settings_fingerprint: str,
        model_id: str,
    ) -> str:
        return digest_of(audio_digest, chunk_id, plan_fingerprint, settings_fingerprint, model_id)

    # -- writes ------------------------------------------------------------
    def put_chunk(
        self,
        *,
        key: str,
        chunk_id: str,
        plan_fingerprint: str,
        audio_digest: str,
        start: float,
        end: float,
        result: ChunkResult,
        project: str = "",
    ) -> None:
        payload = zlib.compress(
            json.dumps(
                [s.model_dump(mode="json", exclude_none=True) for s in result.segments],
                ensure_ascii=False,
            ).encode("utf-8"),
            level=6,
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO chunks(
                chunk_key, chunk_id, project, plan_fingerprint, audio_digest,
                start_s, end_s, model_id, device, language, payload,
                segments, words, audio_seconds, elapsed_s, realtime_factor,
                attempts, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                key,
                chunk_id,
                project,
                plan_fingerprint,
                audio_digest,
                start,
                end,
                result.model_id,
                result.device,
                result.language,
                payload,
                result.segments_count,
                result.words_count,
                result.audio_seconds,
                result.elapsed_s,
                result.realtime_factor,
                result.attempts,
                time.time(),
            ),
        )

    def mark_failed(
        self, *, key: str, chunk_id: str, attempts: int = 1
    ) -> None:  # pragma: no cover
        self._conn.execute(
            "UPDATE chunks SET attempts = ? WHERE chunk_key = ? AND chunk_id = ?",
            (attempts, key, chunk_id),
        )

    # -- reads -------------------------------------------------------------
    def get_chunk(self, key: str) -> ChunkResult | None:
        row = self._conn.execute("SELECT * FROM chunks WHERE chunk_key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            raw = json.loads(zlib.decompress(row["payload"]).decode("utf-8"))
            if not isinstance(raw, list):
                raise TypeError("expected a list of segments")
            segments = [Segment.model_validate(item) for item in raw]
        except (
            zlib.error,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValidationError,
            TypeError,
        ) as exc:
            log.warning("corrupt chunk payload %s (%s); ignoring", row["chunk_id"], exc)
            return None
        return ChunkResult(
            chunk_id=row["chunk_id"],
            segments=segments,
            model_id=row["model_id"],
            device=row["device"],
            language=row["language"],
            elapsed_s=row["elapsed_s"],
            realtime_factor=row["realtime_factor"],
            audio_seconds=row["audio_seconds"],
            attempts=row["attempts"],
            cached=True,
        )

    def cached_ids(self, plan_fingerprint: str, model_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE plan_fingerprint = ? AND model_id = ?",
            (plan_fingerprint, model_id),
        ).fetchall()
        return {row["chunk_id"] for row in rows}

    def collect(self, plan: ChunkPlan, keys: dict[str, str]) -> dict[str, ChunkResult]:
        """Fetch every cached result for a plan, in one pass."""
        out: dict[str, ChunkResult] = {}
        for chunk in plan:
            key = keys.get(chunk.id)
            if not key:
                continue
            result = self.get_chunk(key)
            if result is not None:
                out[chunk.id] = result
        return out

    # -- run journal -------------------------------------------------------
    def start_run(
        self,
        *,
        model_id: str,
        device: str,
        state: JobState,
        plan_fingerprint: str,
        chunks_total: int,
    ) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO runs(started_at, model_id, device, state, plan_fingerprint, chunks_total)
            VALUES(?,?,?,?,?,?)
            """,
            (time.time(), model_id, device, state.value, plan_fingerprint, chunks_total),
        )
        return int(cursor.lastrowid or 0)

    def finish_run(self, run_id: int, *, state: JobState, **fields: Any) -> None:
        allowed = {
            "chunks_cached",
            "chunks_done",
            "chunks_failed",
            "audio_seconds",
            "elapsed_s",
            "realtime_factor",
            "notes",
        }
        # Ignoring an unknown field let a typo such as chunk_done= record a run
        # with stale counters and no warning.
        unknown = sorted(set(fields) - allowed)
        if unknown:
            msg = (
                f"finish_run() got unexpected field(s) {', '.join(unknown)}; "
                f"allowed: {', '.join(sorted(allowed))}"
            )
            raise TypeError(msg)
        sets = ["finished_at = ?", "state = ?"]
        values: list[Any] = [time.time(), state.value]
        for key, value in fields.items():
            sets.append(f"{key} = ?")
            values.append(value)
        values.append(run_id)
        self._conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id = ?", values)

    def set_run_state(self, run_id: int, state: JobState) -> None:
        """Update a live run state without marking the journal finished."""
        self._conn.execute("UPDATE runs SET state = ? WHERE id = ?", (state.value, run_id))

    def recent_runs(self, limit: int = 10) -> list[StoredRun]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            StoredRun(
                id=row["id"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                model_id=row["model_id"],
                device=row["device"],
                state=JobState(row["state"]),
                chunks_total=row["chunks_total"],
                chunks_cached=row["chunks_cached"],
                chunks_done=row["chunks_done"],
                chunks_failed=row["chunks_failed"],
                audio_seconds=row["audio_seconds"],
                elapsed_s=row["elapsed_s"],
                realtime_factor=row["realtime_factor"],
                notes=row["notes"],
                plan_fingerprint=row["plan_fingerprint"],
            )
            for row in rows
        ]

    def chunk_diagnostics(
        self, plan_fingerprint: str, *, model_id: str | None = None, device: str | None = None
    ) -> list[ChunkDiagnostic]:
        """Return completed chunk metrics for a run's plan, in audio order."""
        filters = ["plan_fingerprint = ?"]
        values: list[str] = [plan_fingerprint]
        if model_id is not None:
            filters.append("model_id = ?")
            values.append(model_id)
        if device is not None:
            filters.append("device = ?")
            values.append(device)
        rows = self._conn.execute(
            f"""
            SELECT chunk_id, start_s, end_s, model_id, device, segments, words,
                   audio_seconds, elapsed_s, realtime_factor, attempts
            FROM chunks
            WHERE {" AND ".join(filters)}
            ORDER BY start_s, end_s, chunk_id
            """,
            values,
        ).fetchall()
        return [ChunkDiagnostic(**dict(row)) for row in rows]

    def record_run_chunk(
        self,
        *,
        run_id: int,
        chunk_id: str,
        start: float,
        end: float,
        state: str,
        result: ChunkResult | None = None,
        error: str = "",
        attempts: int = 1,
    ) -> None:
        """Persist one run-specific success, cache hit, or failure."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO run_chunks(
                run_id, chunk_id, start_s, end_s, state, model_id, device,
                segments, words, audio_seconds, elapsed_s, realtime_factor,
                attempts, cached, error
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                run_id,
                chunk_id,
                start,
                end,
                state,
                result.model_id if result else "",
                result.device if result else "",
                result.segments_count if result else 0,
                result.words_count if result else 0,
                result.audio_seconds if result else 0.0,
                result.elapsed_s if result else 0.0,
                result.realtime_factor if result else None,
                result.attempts if result else attempts,
                int(bool(result and result.cached)),
                error,
            ),
        )

    def run_chunk_diagnostics(self, run_id: int) -> list[RunChunkDiagnostic]:
        rows = self._conn.execute(
            "SELECT * FROM run_chunks WHERE run_id = ? ORDER BY start_s, end_s, chunk_id",
            (run_id,),
        ).fetchall()
        return [RunChunkDiagnostic(**{**dict(row), "cached": bool(row["cached"])}) for row in rows]

    # -- exports -----------------------------------------------------------
    def record_export(self, path: str | Path, fmt: str, segments: int) -> None:
        p = Path(path)
        self._conn.execute(
            "INSERT INTO exports(created_at, format, path, bytes, segments) VALUES(?,?,?,?,?)",
            (time.time(), fmt, str(p), p.stat().st_size if p.is_file() else 0, segments),
        )

    def recent_exports(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return export records newest first for workspace history."""
        rows = self._conn.execute(
            "SELECT created_at, format, path, bytes, segments FROM exports ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    # -- maintenance -------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        chunks = self._conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(audio_seconds), 0) AS audio,
                   COALESCE(SUM(elapsed_s), 0) AS elapsed,
                   COALESCE(SUM(segments), 0) AS segments
            FROM chunks
            """
        ).fetchone()
        runs = self._conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()
        size = self.path.stat().st_size if self.path.is_file() else 0
        elapsed = float(chunks["elapsed"]) or 0.0
        return {
            "path": str(self.path),
            "size_bytes": size,
            "chunks": int(chunks["n"]),
            "segments": int(chunks["segments"]),
            "audio_seconds": float(chunks["audio"]),
            "elapsed_seconds": elapsed,
            "realtime_factor": round(float(chunks["audio"]) / elapsed, 2) if elapsed else None,
            "runs": int(runs["n"]),
        }

    def vacuum(self) -> None:  # pragma: no cover - manual maintenance
        self._conn.execute("VACUUM")

    def prune(self, *, keep_plan: str | None = None) -> int:
        """Drop cached chunks that no longer belong to the current plan."""
        with self.transaction():
            if keep_plan:
                cursor = self._conn.execute(
                    "DELETE FROM chunks WHERE plan_fingerprint != ?", (keep_plan,)
                )
            else:
                cursor = self._conn.execute("DELETE FROM chunks")
        return cursor.rowcount if cursor.rowcount and cursor.rowcount > 0 else 0


def open_store(path: str | Path) -> ChunkStore:
    store = ChunkStore(path)
    store._tune()
    return store
