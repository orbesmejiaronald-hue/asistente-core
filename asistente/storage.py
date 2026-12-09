"""Capa de persistencia SQLite transaccional, FTS5 y reconciliación."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


class StorageError(Exception):
    """Error base de persistencia."""


class IdempotencyConflictError(StorageError):
    """Misma clave de petición reutilizada con parámetros distintos."""


class ConfirmationError(StorageError):
    """Error de validación o estado de confirmación."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    target = dt or _utc_now()
    return target.isoformat(timespec="microseconds")


_STOPWORDS_ES = {
    "a", "al", "algo", "ante", "antes", "bajo", "con", "contra", "cual", "de",
    "del", "desde", "donde", "el", "ella", "ellas", "ellos", "en", "entre",
    "era", "es", "esa", "ese", "eso", "esta", "este", "esto", "fue", "ha",
    "hacia", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas",
    "me", "mi", "mis", "muy", "no", "nos", "o", "para", "pero", "por", "que",
    "qué", "se", "si", "sin", "sobre", "solo", "su", "sus", "te", "tu", "tus",
    "un", "una", "uno", "unos", "y", "ya", "yo",
}


def _build_fts_match_query(text: str) -> str:
    """Construye una consulta FTS5 segura escapando puntuación y operadores."""
    raw_tokens = re.findall(r"[0-9A-Za-zÀ-ÿ_]+", text.lower())
    filtered = [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS_ES]
    tokens = filtered if filtered else [tok for tok in raw_tokens if len(tok) >= 2]
    if not tokens:
        return ""
    # Limita a 8 términos únicos para consultas rápidas
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= 8:
            break
    return " OR ".join(f'"{tok}"' for tok in seen)


class Storage:
    """Almacén SQLite serializado en un escritor con WAL, FTS5 y borrado seguro."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA secure_delete = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Ejecuta una transacción corta serializada con BEGIN IMMEDIATE."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            else:
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT;")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "Storage":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    client_request_key TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    state TEXT NOT NULL,
                    result_text TEXT,
                    context_snapshot_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, client_request_key)
                );

                CREATE TABLE IF NOT EXISTS run_steps (
                    step_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    skill_name TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    effect_class TEXT NOT NULL,
                    state TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    receipt_json TEXT,
                    error_msg TEXT,
                    started_at TEXT,
                    committed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS confirmations (
                    confirmation_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    step_id TEXT NOT NULL REFERENCES run_steps(step_id) ON DELETE CASCADE,
                    params_hash TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    consumed_at TEXT,
                    consumed_by_device TEXT
                );

                CREATE TABLE IF NOT EXISTS run_events (
                    event_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS preferences_fts USING fts5(
                    user_id UNINDEXED,
                    text,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS preferences_ai AFTER INSERT ON preferences BEGIN
                    INSERT INTO preferences_fts(rowid, user_id, text)
                    VALUES (new.id, new.user_id, new.text);
                END;

                CREATE TRIGGER IF NOT EXISTS preferences_ad AFTER DELETE ON preferences BEGIN
                    DELETE FROM preferences_fts WHERE rowid = old.id;
                END;

                CREATE TRIGGER IF NOT EXISTS preferences_au AFTER UPDATE ON preferences BEGIN
                    DELETE FROM preferences_fts WHERE rowid = old.id;
                    INSERT INTO preferences_fts(rowid, user_id, text)
                    VALUES (new.id, new.user_id, new.text);
                END;

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, title)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    user_id UNINDEXED,
                    title,
                    body,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
                    INSERT INTO notes_fts(rowid, user_id, title, body)
                    VALUES (new.id, new.user_id, new.title, new.body);
                END;

                CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
                    DELETE FROM notes_fts WHERE rowid = old.id;
                END;

                CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
                    DELETE FROM notes_fts WHERE rowid = old.id;
                    INSERT INTO notes_fts(rowid, user_id, title, body)
                    VALUES (new.id, new.user_id, new.title, new.body);
                END;
                """
            )

    def _insert_event(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> int:
        now = _utc_iso()
        cur = conn.execute(
            """
            INSERT INTO run_events(run_id, event_type, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, event_type, json.dumps(payload, ensure_ascii=False), now),
        )
        return int(cur.lastrowid)

    def append_event(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> int:
        with self._tx() as conn:
            return self._insert_event(conn, run_id, event_type, payload)

    def create_or_get_run(
        self,
        user_id: str,
        client_request_key: str,
        input_text: str,
        params_hash: str,
    ) -> tuple[dict[str, Any], bool]:
        with self._tx() as conn:
            existing = conn.execute(
                """
                SELECT * FROM runs
                WHERE user_id = ? AND client_request_key = ?
                """,
                (user_id, client_request_key),
            ).fetchone()
            if existing is not None:
                if existing["params_hash"] != params_hash:
                    raise IdempotencyConflictError(
                        "La clave de petición ya existe con parámetros diferentes."
                    )
                return dict(existing), False

            run_id = uuid.uuid4().hex
            now = _utc_iso()
            conn.execute(
                """
                INSERT INTO runs(
                    run_id, user_id, client_request_key, params_hash,
                    input_text, state, result_text, context_snapshot_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'received', NULL, NULL, ?, ?)
                """,
                (run_id, user_id, client_request_key, params_hash, input_text, now, now),
            )
            self._insert_event(
                conn,
                run_id,
                "run_received",
                {"state": "received", "input_text": input_text},
            )
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return dict(row), True

    def update_run(
        self,
        run_id: str,
        *,
        state: str | None = None,
        result_text: str | None = None,
        context_snapshot: dict[str, Any] | None = None,
        event_type: str | None = None,
        event_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is None:
                raise StorageError(f"Ejecución no encontrada: {run_id}")

            new_state = state if state is not None else existing["state"]
            new_result = result_text if result_text is not None else existing["result_text"]
            new_ctx = (
                json.dumps(context_snapshot, ensure_ascii=False)
                if context_snapshot is not None
                else existing["context_snapshot_json"]
            )
            now = _utc_iso()
            conn.execute(
                """
                UPDATE runs
                SET state = ?, result_text = ?, context_snapshot_json = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (new_state, new_result, new_ctx, now, run_id),
            )
            if event_type is not None:
                self._insert_event(conn, run_id, event_type, event_payload or {})
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return dict(row)

    def create_step(
        self,
        run_id: str,
        seq: int,
        skill_name: str,
        params: dict[str, Any],
        params_hash: str,
        effect_class: str,
        state: str = "pending",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        step_id = uuid.uuid4().hex
        now = _utc_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO run_steps(
                    step_id, run_id, seq, skill_name, params_json, params_hash,
                    effect_class, state, idempotency_key, attempt_count,
                    receipt_json, error_msg, started_at, committed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, ?, NULL)
                """,
                (
                    step_id,
                    run_id,
                    seq,
                    skill_name,
                    json.dumps(params, ensure_ascii=False),
                    params_hash,
                    effect_class,
                    state,
                    idempotency_key,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM run_steps WHERE step_id = ?",
                (step_id,),
            ).fetchone()
            return dict(row)

    def create_confirmation(
        self,
        run_id: str,
        step_id: str,
        params_hash: str,
        ttl_seconds: int = 300,
    ) -> dict[str, Any]:
        confirmation_id = uuid.uuid4().hex
        expires_at = _utc_iso(_utc_now() + timedelta(seconds=ttl_seconds))
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO confirmations(
                    confirmation_id, run_id, step_id, params_hash,
                    version, status, expires_at, consumed_at, consumed_by_device
                )
                VALUES (?, ?, ?, ?, 1, 'pending', ?, NULL, NULL)
                """,
                (confirmation_id, run_id, step_id, params_hash, expires_at),
            )
            self._insert_event(
                conn,
                run_id,
                "confirmation_requested",
                {
                    "confirmation_id": confirmation_id,
                    "step_id": step_id,
                    "params_hash": params_hash,
                    "expires_at": expires_at,
                },
            )
            row = conn.execute(
                "SELECT * FROM confirmations WHERE confirmation_id = ?",
                (confirmation_id,),
            ).fetchone()
            return dict(row)

    def consume_confirmation(
        self,
        confirmation_id: str,
        params_hash: str,
        device_id: str,
        now_iso: str | None = None,
    ) -> dict[str, Any]:
        now = now_iso or _utc_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                UPDATE confirmations
                SET status = 'consumed', consumed_at = ?, consumed_by_device = ?
                WHERE confirmation_id = ?
                  AND status = 'pending'
                  AND params_hash = ?
                  AND expires_at > ?
                """,
                (now, device_id, confirmation_id, params_hash, now),
            )
            row = conn.execute(
                "SELECT * FROM confirmations WHERE confirmation_id = ?",
                (confirmation_id,),
            ).fetchone()
            if cur.rowcount == 1 and row is not None:
                self._insert_event(
                    conn,
                    row["run_id"],
                    "confirmation_consumed",
                    {
                        "confirmation_id": confirmation_id,
                        "step_id": row["step_id"],
                        "consumed_by_device": device_id,
                    },
                )
                return {
                    "won": True,
                    "reason": "consumed",
                    "confirmation_id": confirmation_id,
                    "run_id": row["run_id"],
                    "step_id": row["step_id"],
                    "consumed_by_device": device_id,
                }

            if row is None:
                return {
                    "won": False,
                    "reason": "not_found",
                    "confirmation_id": confirmation_id,
                    "run_id": None,
                    "step_id": None,
                    "consumed_by_device": None,
                }

            if row["status"] != "pending":
                reason = (
                    "already_consumed"
                    if row["status"] == "consumed"
                    else f"status_{row['status']}"
                )
            elif row["params_hash"] != params_hash:
                reason = "params_mismatch"
            elif row["expires_at"] <= now:
                reason = "expired"
            else:
                reason = "conflict"

            return {
                "won": False,
                "reason": reason,
                "confirmation_id": confirmation_id,
                "run_id": row["run_id"],
                "step_id": row["step_id"],
                "consumed_by_device": row["consumed_by_device"],
            }

    def get_step(self, step_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM run_steps WHERE step_id = ?",
                (step_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def execute_local_note_step_atomic(
        self,
        run_id: str,
        step_id: str,
        action: str,
        user_id: str,
        title: str,
        body: str | None = None,
    ) -> dict[str, Any]:
        """Aplica la operación local y registra recibo + evento en una sola transacción."""
        now = _utc_iso()
        with self._tx() as conn:
            step = conn.execute(
                "SELECT * FROM run_steps WHERE step_id = ? AND run_id = ?",
                (step_id, run_id),
            ).fetchone()
            if step is None:
                raise StorageError(f"Paso no encontrado: {step_id}")

            receipt: dict[str, Any]
            result_text: str

            if action == "upsert":
                note_body = body or ""
                conn.execute(
                    """
                    INSERT INTO notes(user_id, title, body, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id, title)
                    DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at
                    """,
                    (user_id, title, note_body, now),
                )
                saved = conn.execute(
                    "SELECT * FROM notes WHERE user_id = ? AND title = ?",
                    (user_id, title),
                ).fetchone()
                receipt = {
                    "action": "notes.upsert",
                    "note_id": saved["id"],
                    "title": saved["title"],
                    "body": saved["body"],
                    "updated_at": saved["updated_at"],
                }
                result_text = f"Nota '{saved['title']}' guardada."

            elif action == "append":
                existing = conn.execute(
                    "SELECT * FROM notes WHERE user_id = ? AND lower(title) = lower(?)",
                    (user_id, title),
                ).fetchone()
                extra = body or ""
                if existing is None:
                    conn.execute(
                        "INSERT INTO notes(user_id, title, body, updated_at) VALUES (?, ?, ?, ?)",
                        (user_id, title, extra, now),
                    )
                    target_title = title
                else:
                    new_body = f"{existing['body']}\n{extra}".strip() if existing["body"] else extra
                    conn.execute(
                        "UPDATE notes SET body = ?, updated_at = ? WHERE id = ?",
                        (new_body, now, existing["id"]),
                    )
                    target_title = existing["title"]
                saved = conn.execute(
                    "SELECT * FROM notes WHERE user_id = ? AND title = ?",
                    (user_id, target_title),
                ).fetchone()
                receipt = {
                    "action": "notes.append",
                    "note_id": saved["id"],
                    "title": saved["title"],
                    "body": saved["body"],
                    "updated_at": saved["updated_at"],
                }
                result_text = f"Nota '{saved['title']}' actualizada."

            elif action == "delete":
                existing = conn.execute(
                    "SELECT * FROM notes WHERE user_id = ? AND lower(title) = lower(?)",
                    (user_id, title),
                ).fetchone()
                if existing is not None:
                    conn.execute("DELETE FROM notes WHERE id = ?", (existing["id"],))
                    deleted = True
                    deleted_id = existing["id"]
                    deleted_title = existing["title"]
                    result_text = f"Nota '{deleted_title}' eliminada."
                else:
                    deleted = False
                    deleted_id = None
                    deleted_title = title
                    result_text = f"No existía una nota llamada '{title}'."
                receipt = {
                    "action": "notes.delete",
                    "deleted": deleted,
                    "note_id": deleted_id,
                    "title": deleted_title,
                }
            else:
                raise StorageError(f"Acción local desconocida: {action}")

            receipt_str = json.dumps(receipt, ensure_ascii=False)
            conn.execute(
                """
                UPDATE run_steps
                SET state = 'completed',
                    attempt_count = attempt_count + 1,
                    receipt_json = ?,
                    committed_at = ?
                WHERE step_id = ?
                """,
                (receipt_str, now, step_id),
            )
            conn.execute(
                """
                UPDATE runs
                SET state = 'completed', result_text = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (result_text, now, run_id),
            )
            self._insert_event(
                conn,
                run_id,
                "step_completed",
                {"step_id": step_id, "receipt": receipt, "result_text": result_text},
            )
            return receipt

    def complete_read_step(
        self,
        run_id: str,
        step_id: str,
        receipt: dict[str, Any],
        result_text: str,
    ) -> dict[str, Any]:
        now = _utc_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE run_steps
                SET state = 'completed',
                    attempt_count = attempt_count + 1,
                    receipt_json = ?,
                    committed_at = ?
                WHERE step_id = ? AND run_id = ?
                """,
                (json.dumps(receipt, ensure_ascii=False), now, step_id, run_id),
            )
            conn.execute(
                """
                UPDATE runs
                SET state = 'completed', result_text = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (result_text, now, run_id),
            )
            self._insert_event(
                conn,
                run_id,
                "step_completed",
                {"step_id": step_id, "receipt": receipt, "result_text": result_text},
            )
            return receipt

    def mark_external_step_executing(
        self,
        run_id: str,
        step_id: str,
        idempotency_key: str,
    ) -> None:
        now = _utc_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE run_steps
                SET state = 'executing',
                    idempotency_key = ?,
                    attempt_count = attempt_count + 1,
                    started_at = ?
                WHERE step_id = ? AND run_id = ?
                """,
                (idempotency_key, now, step_id, run_id),
            )
            conn.execute(
                "UPDATE runs SET state = 'running', updated_at = ? WHERE run_id = ?",
                (now, run_id),
            )
            self._insert_event(
                conn,
                run_id,
                "step_executing",
                {"step_id": step_id, "idempotency_key": idempotency_key},
            )

    def complete_external_step(
        self,
        run_id: str,
        step_id: str,
        receipt: dict[str, Any],
        result_text: str = "Operación externa verificada.",
    ) -> None:
        now = _utc_iso()
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE run_steps
                SET state = 'completed',
                    receipt_json = ?,
                    committed_at = ?
                WHERE step_id = ? AND run_id = ?
                """,
                (json.dumps(receipt, ensure_ascii=False), now, step_id, run_id),
            )
            conn.execute(
                """
                UPDATE runs
                SET state = 'completed', result_text = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (result_text, now, run_id),
            )
            self._insert_event(
                conn,
                run_id,
                "step_completed",
                {"step_id": step_id, "receipt": receipt, "result_text": result_text},
            )

    def reconcile_interrupted_runs(self) -> list[str]:
        """Reconcilia pasos externos interrumpidos antes de guardar recibo."""
        now = _utc_iso()
        reconciled: list[str] = []
        with self._tx() as conn:
            interrupted = conn.execute(
                """
                SELECT step_id, run_id, skill_name, idempotency_key
                FROM run_steps
                WHERE state = 'executing'
                """
            ).fetchall()
            for row in interrupted:
                cur = conn.execute(
                    """
                    UPDATE run_steps
                    SET state = 'pending_verification'
                    WHERE step_id = ? AND state = 'executing'
                    """,
                    (row["step_id"],),
                )
                if cur.rowcount == 1:
                    conn.execute(
                        """
                        UPDATE runs
                        SET state = 'pending_verification',
                            result_text = 'Acción enviada, pendiente de verificar.',
                            updated_at = ?
                        WHERE run_id = ?
                        """,
                        (now, row["run_id"]),
                    )
                    self._insert_event(
                        conn,
                        row["run_id"],
                        "step_pending_verification",
                        {
                            "step_id": row["step_id"],
                            "skill_name": row["skill_name"],
                            "idempotency_key": row["idempotency_key"],
                        },
                    )
                    reconciled.append(row["run_id"])
        return reconciled

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        now = _utc_iso()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise StorageError(f"Ejecución no encontrada: {run_id}")
            if row["state"] not in {"completed", "failed", "cancelled"}:
                conn.execute(
                    """
                    UPDATE runs
                    SET state = 'cancelled', result_text = 'Cancelado por el usuario.', updated_at = ?
                    WHERE run_id = ?
                    """,
                    (now, run_id),
                )
                conn.execute(
                    """
                    UPDATE run_steps
                    SET state = 'cancelled'
                    WHERE run_id = ? AND state IN ('pending', 'awaiting_confirmation')
                    """,
                    (run_id,),
                )
                conn.execute(
                    """
                    UPDATE confirmations
                    SET status = 'cancelled'
                    WHERE run_id = ? AND status = 'pending'
                    """,
                    (run_id,),
                )
                self._insert_event(
                    conn,
                    run_id,
                    "run_cancelled",
                    {"state": "cancelled"},
                )
        return self.get_run_state(run_id)

    def get_run_state(
        self,
        run_id: str,
        after_event_seq: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            run_row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                raise StorageError(f"Ejecución no encontrada: {run_id}")

            steps_rows = self._conn.execute(
                "SELECT * FROM run_steps WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
            conf_rows = self._conn.execute(
                "SELECT * FROM confirmations WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            events_rows = self._conn.execute(
                """
                SELECT * FROM run_events
                WHERE run_id = ? AND event_seq > ?
                ORDER BY event_seq ASC
                """,
                (run_id, after_event_seq),
            ).fetchall()

            run_dict = dict(run_row)
            if run_dict["context_snapshot_json"]:
                run_dict["context_snapshot"] = json.loads(run_dict["context_snapshot_json"])
            else:
                run_dict["context_snapshot"] = None

            steps: list[dict[str, Any]] = []
            for s in steps_rows:
                sd = dict(s)
                sd["params"] = json.loads(sd["params_json"])
                sd["receipt"] = json.loads(sd["receipt_json"]) if sd["receipt_json"] else None
                steps.append(sd)

            events: list[dict[str, Any]] = []
            for ev in events_rows:
                ed = dict(ev)
                ed["payload"] = json.loads(ed["payload_json"])
                events.append(ed)

            run_dict["steps"] = steps
            run_dict["confirmations"] = [dict(c) for c in conf_rows]
            run_dict["events"] = events
            run_dict["last_event_seq"] = (
                events[-1]["event_seq"] if events else after_event_seq
            )
            return run_dict

    def list_recent_runs(self, user_id: str, limit: int = 25) -> list[dict[str, Any]]:
        """Devuelve los últimos runs del usuario en orden cronológico (antiguo → reciente)."""
        safe_limit = max(1, min(limit, 100))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, input_text, state, result_text, created_at
                FROM runs
                WHERE user_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for r in reversed(rows):
                run_id = str(r["run_id"])
                ev_rows = self._conn.execute(
                    """
                    SELECT event_type, payload_json
                    FROM run_events
                    WHERE run_id = ? AND event_type IN ('step_completed', 'run_completed')
                    ORDER BY event_seq ASC
                    """,
                    (run_id,),
                ).fetchall()
                download_url: str | None = None
                model_used: str | None = None
                browser_live = False
                for ev in ev_rows:
                    payload = json.loads(ev["payload_json"])
                    if ev["event_type"] == "step_completed":
                        receipt = payload.get("receipt") or {}
                        dl = receipt.get("download_url")
                        if dl:
                            download_url = str(dl)
                        if receipt.get("browser_live"):
                            browser_live = True
                    elif ev["event_type"] == "run_completed":
                        if payload.get("model"):
                            model_used = str(payload["model"])
                        if payload.get("download_url"):
                            download_url = str(payload["download_url"])
                        if payload.get("browser_live"):
                            browser_live = True
                items.append(
                    {
                        "run_id": run_id,
                        "input_text": str(r["input_text"]),
                        "state": str(r["state"]),
                        "result_text": str(r["result_text"] or ""),
                        "created_at": str(r["created_at"]),
                        "model": model_used,
                        "download_url": download_url,
                        "browser_live": browser_live,
                    }
                )
            return items

    def get_daily_llm_usage(self) -> dict[str, Any]:
        """Cuenta llamadas y tokens completados hoy (UTC) agrupados por modelo."""
        today = _utc_now().strftime("%Y-%m-%d")
        by_model: dict[str, dict[str, int]] = {}
        total_calls = 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT payload_json
                FROM run_events
                WHERE event_type = 'run_completed' AND substr(created_at, 1, 10) = ?
                """,
                (today,),
            ).fetchall()
        for row in rows:
            payload = json.loads(row["payload_json"])
            model = str(payload.get("model") or "desconocido")
            tokens = int(payload.get("eval_tokens") or 0)
            entry = by_model.setdefault(model, {"calls": 0, "eval_tokens": 0})
            entry["calls"] += 1
            entry["eval_tokens"] += tokens
            total_calls += 1
        return {
            "date_utc": today,
            "total_calls": total_calls,
            "by_model": by_model,
        }

    def add_preference(
        self,
        user_id: str,
        text: str,
        scope: str = "global",
        source: str = "user",
    ) -> dict[str, Any]:
        now = _utc_iso()
        with self._tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO preferences(user_id, scope, text, source, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, scope, text.strip(), source, now),
            )
            pref_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM preferences WHERE id = ?",
                (pref_id,),
            ).fetchone()
            return dict(row)

    def list_preferences(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM preferences WHERE user_id = ? ORDER BY id ASC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_preference(
        self,
        user_id: str,
        pref_id: int,
        checkpoint: bool = True,
    ) -> bool:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM preferences WHERE id = ? AND user_id = ?",
                (pref_id, user_id),
            )
            deleted = cur.rowcount > 0
        if deleted and checkpoint and self.db_path != ":memory:":
            with self._lock:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        return deleted

    def upsert_note(self, user_id: str, title: str, body: str) -> dict[str, Any]:
        now = _utc_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO notes(user_id, title, body, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, title)
                DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at
                """,
                (user_id, title.strip(), body, now),
            )
            row = conn.execute(
                "SELECT * FROM notes WHERE user_id = ? AND title = ?",
                (user_id, title.strip()),
            ).fetchone()
            return dict(row)

    def list_notes(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM notes WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_note(self, user_id: str, title: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notes WHERE user_id = ? AND title = ?",
                (user_id, title.strip()),
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT * FROM notes WHERE user_id = ? AND lower(title) = lower(?)",
                    (user_id, title.strip()),
                ).fetchone()
            return dict(row) if row is not None else None

    def search_memory(
        self,
        user_id: str,
        query: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        fts_query = _build_fts_match_query(query)
        if not fts_query:
            return []

        results: list[dict[str, Any]] = []
        with self._lock:
            pref_rows = self._conn.execute(
                """
                SELECT p.id, p.text, p.scope, p.source, bm25(preferences_fts) AS rank
                FROM preferences_fts
                JOIN preferences p ON p.id = preferences_fts.rowid
                WHERE preferences_fts MATCH ? AND p.user_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, user_id, limit),
            ).fetchall()
            for r in pref_rows:
                results.append(
                    {
                        "kind": "preference",
                        "id": r["id"],
                        "title": f"preferencia:{r['scope']}",
                        "text": r["text"],
                        "source": r["source"],
                        "rank": float(r["rank"]),
                    }
                )

            note_rows = self._conn.execute(
                """
                SELECT n.id, n.title, n.body, n.updated_at, bm25(notes_fts) AS rank
                FROM notes_fts
                JOIN notes n ON n.id = notes_fts.rowid
                WHERE notes_fts MATCH ? AND n.user_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, user_id, limit),
            ).fetchall()
            for r in note_rows:
                results.append(
                    {
                        "kind": "note",
                        "id": r["id"],
                        "title": r["title"],
                        "text": r["body"],
                        "source": "notes",
                        "rank": float(r["rank"]),
                    }
                )

        results.sort(key=lambda item: item["rank"])
        return results[:limit]

    def backup_to(self, dest_path: str | Path) -> Path:
        target = Path(dest_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dst_conn = sqlite3.connect(str(target))
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()
        return target

