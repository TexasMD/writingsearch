"""SQLite schema, migrations, idempotent upsert logic and query helpers.

Design notes
------------
* ``PRAGMA foreign_keys = ON`` + ``journal_mode = WAL`` on every connection.
* Simple ``schema_version`` table based migrations (idempotent ``CREATE ... IF NOT EXISTS``).
* All ingestion goes through :func:`upsert_record`, keyed by deterministic canonical
  ``record_id`` (``{subject_id}:{source}:{stable_hash12}``) so re-runs never duplicate rows.
  ``created_at`` is preserved on conflict; ``updated_at`` always advances.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .models import (
    CaptionTrack,
    Record,
    SourceDiagnostic,
    Subject,
    VerificationLogEntry,
    dumps_json,
    utc_now_iso,
)

SCHEMA_VERSION = 1

RECORD_COLUMNS: tuple[str, ...] = (
    "record_id",
    "subject_id",
    "person",
    "co_participants_json",
    "item_title",
    "item_type",
    "subtype",
    "original_date",
    "publication_date",
    "date_range_covered",
    "editor_interviewer_moderator",
    "publisher_venue_repository",
    "collection_or_series",
    "repository_id_or_call_no",
    "language",
    "original_medium",
    "current_format",
    "transcript_status",
    "completeness",
    "direction_of_correspondence",
    "recipient_or_audience_type",
    "major_topics_json",
    "stylistic_scores_json",
    "access_type",
    "access_restrictions",
    "rights_status",
    "stable_url",
    "backup_url",
    "final_url",
    "isbn_list_json",
    "oclc_list_json",
    "permanent_id",
    "http_status",
    "content_type",
    "verification_source",
    "verification_date",
    "notes",
    "confidence_level",
    "raw_payload_json",
    "created_at",
    "updated_at",
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subjects (
    subject_id          TEXT PRIMARY KEY,
    canonical_name      TEXT NOT NULL,
    tier                TEXT NOT NULL CHECK (tier IN ('primary','secondary','specialist')),
    variants_json       TEXT NOT NULL,
    exclude_terms_json  TEXT NOT NULL,
    completeness_status TEXT NOT NULL DEFAULT 'Preliminary search only'
);

CREATE TABLE IF NOT EXISTS records (
    record_id                   TEXT PRIMARY KEY,
    subject_id                  TEXT NOT NULL REFERENCES subjects(subject_id),
    person                      TEXT NOT NULL,
    co_participants_json        TEXT,
    item_title                  TEXT NOT NULL,
    item_type                   TEXT NOT NULL CHECK (item_type IN (
        'Correspondence collection','Individual letter','Archival correspondence',
        'Interview','Oral history','Debate','Discussion','Panel','Speech','Lecture',
        'Reading','Q&A','Testimony','Podcast','Radio program','Television program',
        'Documentary','Other')),
    subtype                     TEXT,
    original_date               TEXT,
    publication_date            TEXT,
    date_range_covered          TEXT,
    editor_interviewer_moderator TEXT,
    publisher_venue_repository  TEXT,
    collection_or_series        TEXT,
    repository_id_or_call_no    TEXT,
    language                    TEXT,
    original_medium             TEXT,
    current_format              TEXT,
    transcript_status           TEXT NOT NULL DEFAULT 'Unknown' CHECK (transcript_status IN (
        'Full official transcript','Full authorized edited transcript',
        'Full scholarly transcription','Full synchronized transcript',
        'Partial official transcript','Excerpt','Human-generated captions',
        'Automatically generated captions','Transcript published as a book',
        'Manuscript facsimile only','Audio/video only','Summary only',
        'Catalogue record only','Unknown')),
    completeness                TEXT NOT NULL DEFAULT 'Unknown' CHECK (completeness IN (
        'Complete','Substantially complete','Selected','Edited','Abridged',
        'Excerpted','Fragmentary','Unknown')),
    direction_of_correspondence TEXT,
    recipient_or_audience_type  TEXT,
    major_topics_json           TEXT,
    stylistic_scores_json       TEXT,
    access_type                 TEXT NOT NULL DEFAULT 'Unknown' CHECK (access_type IN (
        'Free full text','Free manuscript images','Free transcript','Free audio',
        'Free video','Free with registration','Library borrowing','Subscription',
        'Institutional access','Commercial purchase','Onsite archive access',
        'Permission required','Restricted','Catalogue only','Unavailable','Unknown')),
    access_restrictions         TEXT,
    rights_status               TEXT,
    stable_url                  TEXT,
    backup_url                  TEXT,
    final_url                   TEXT,
    isbn_list_json              TEXT,
    oclc_list_json              TEXT,
    permanent_id                TEXT,
    http_status                 INTEGER,
    content_type                TEXT,
    verification_source         TEXT NOT NULL,
    verification_date           TEXT,
    notes                       TEXT,
    confidence_level            TEXT NOT NULL CHECK (confidence_level IN ('High','Moderate','Low')),
    raw_payload_json            TEXT,
    created_at                  TEXT NOT NULL,
    updated_at                  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_subject ON records(subject_id);
CREATE INDEX IF NOT EXISTS idx_records_permanent_id ON records(permanent_id);
CREATE INDEX IF NOT EXISTS idx_records_stable_url ON records(stable_url);
CREATE INDEX IF NOT EXISTS idx_records_unverified
    ON records(verification_date) WHERE verification_date IS NULL;

CREATE TABLE IF NOT EXISTS verification_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id    TEXT NOT NULL REFERENCES records(record_id),
    checked_url  TEXT NOT NULL,
    http_status  INTEGER,
    final_url    TEXT,
    error_message TEXT,
    checked_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vlog_record ON verification_log(record_id);

CREATE TABLE IF NOT EXISTS source_diagnostics (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    connector   TEXT NOT NULL,
    subject_id  TEXT,
    target_url  TEXT NOT NULL,
    http_status INTEGER,
    issue_type  TEXT NOT NULL CHECK (issue_type IN (
        'rate_limited','captcha','robots_disallowed','sitemap_unreachable',
        'parse_changed','manual_review_required')),
    detail      TEXT,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_diag_connector ON source_diagnostics(connector);

CREATE TABLE IF NOT EXISTS caption_tracks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id    TEXT NOT NULL REFERENCES records(record_id),
    video_id     TEXT NOT NULL,
    language     TEXT NOT NULL,
    track_kind   TEXT NOT NULL CHECK (track_kind IN ('human_subtitle','auto_caption')),
    formats_json TEXT,
    checked_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_caption_record ON caption_tracks(record_id);
CREATE INDEX IF NOT EXISTS idx_caption_video ON caption_tracks(video_id);
"""


# --------------------------------------------------------------------------- #
# Connection management
# --------------------------------------------------------------------------- #
class Database:
    """Thin, explicit wrapper around a SQLite connection for this pipeline."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # -- migrations ---------------------------------------------------------
    def init_schema(self) -> int:
        """Create/upgrade schema. Returns the resulting schema version."""
        cur = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
        )
        exists = cur.fetchone() is not None
        with self.transaction():
            self.conn.executescript(_SCHEMA_SQL)
            if not exists or self.get_schema_version() < SCHEMA_VERSION:
                self.conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now_iso()),
                )
        return SCHEMA_VERSION

    def get_schema_version(self) -> int:
        try:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_version"
            ).fetchone()
            return int(row["v"]) if row else 0
        except sqlite3.OperationalError:
            return 0

    # -- subjects -----------------------------------------------------------
    def upsert_subject(self, subject: Subject) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO subjects (subject_id, canonical_name, tier, variants_json,
                                      exclude_terms_json, completeness_status)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(subject_id) DO UPDATE SET
                    canonical_name      = excluded.canonical_name,
                    tier                = excluded.tier,
                    variants_json       = excluded.variants_json,
                    exclude_terms_json  = excluded.exclude_terms_json,
                    completeness_status = excluded.completeness_status
                """,
                (
                    subject.subject_id,
                    subject.canonical_name,
                    str(subject.tier),
                    dumps_json(subject.variants) or "[]",
                    dumps_json(subject.exclude_terms) or "[]",
                    subject.completeness_status,
                ),
            )

    def load_subjects(self, tier: str | None = None,
                      subject_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM subjects"
        clauses: list[str] = []
        params: list[Any] = []
        if tier:
            clauses.append("tier = ?")
            params.append(tier)
        if subject_ids:
            placeholders = ",".join("?" for _ in subject_ids)
            clauses.append(f"subject_id IN ({placeholders})")
            params.extend(subject_ids)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY CASE tier WHEN 'primary' THEN 0 WHEN 'secondary' THEN 1 ELSE 2 END, canonical_name"
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["variants"] = json.loads(d.pop("variants_json") or "[]")
            d["exclude_terms"] = json.loads(d.pop("exclude_terms_json") or "[]")
            out.append(d)
        return out

    # -- records ------------------------------------------------------------
    def upsert_record(self, record: Record) -> str:
        """Idempotent upsert keyed by canonical ``record_id``.

        On conflict every non-key column is refreshed EXCEPT ``created_at``
        (preserved) — ``updated_at`` always advances to now.
        """
        values = self._record_to_row(record)
        cols = ", ".join(RECORD_COLUMNS)
        placeholders = ", ".join("?" for _ in RECORD_COLUMNS)
        updates = ", ".join(
            f"{c} = excluded.{c}" for c in RECORD_COLUMNS if c not in ("record_id", "created_at")
        )
        sql = (
            f"INSERT INTO records ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT(record_id) DO UPDATE SET {updates}"
        )
        with self.transaction():
            self.conn.execute(sql, [values[c] for c in RECORD_COLUMNS])
        return record.record_id

    def upsert_records(self, records: Iterable[Record]) -> int:
        count = 0
        with self.transaction():
            for rec in records:
                values = self._record_to_row(rec)
                cols = ", ".join(RECORD_COLUMNS)
                placeholders = ", ".join("?" for _ in RECORD_COLUMNS)
                updates = ", ".join(
                    f"{c} = excluded.{c}"
                    for c in RECORD_COLUMNS
                    if c not in ("record_id", "created_at")
                )
                self.conn.execute(
                    f"INSERT INTO records ({cols}) VALUES ({placeholders}) "
                    f"ON CONFLICT(record_id) DO UPDATE SET {updates}",
                    [values[c] for c in RECORD_COLUMNS],
                )
                count += 1
        return count

    @staticmethod
    def _record_to_row(record: Record) -> dict[str, Any]:
        data = record.model_dump(mode="python")
        now = utc_now_iso()
        row: dict[str, Any] = {
            "record_id": record.record_id,
            "subject_id": record.subject_id,
            "person": record.person,
            "co_participants_json": dumps_json(data.get("co_participants")),
            "item_title": record.item_title,
            "item_type": str(record.item_type),
            "subtype": data.get("subtype"),
            "original_date": data.get("original_date"),
            "publication_date": data.get("publication_date"),
            "date_range_covered": data.get("date_range_covered"),
            "editor_interviewer_moderator": data.get("editor_interviewer_moderator"),
            "publisher_venue_repository": data.get("publisher_venue_repository"),
            "collection_or_series": data.get("collection_or_series"),
            "repository_id_or_call_no": data.get("repository_id_or_call_no"),
            "language": data.get("language"),
            "original_medium": data.get("original_medium"),
            "current_format": data.get("current_format"),
            "transcript_status": str(record.transcript_status),
            "completeness": str(record.completeness),
            "direction_of_correspondence": data.get("direction_of_correspondence"),
            "recipient_or_audience_type": data.get("recipient_or_audience_type"),
            "major_topics_json": dumps_json(data.get("major_topics")),
            "stylistic_scores_json": dumps_json(data.get("stylistic_scores")),
            "access_type": str(record.access_type),
            "access_restrictions": data.get("access_restrictions"),
            "rights_status": data.get("rights_status"),
            "stable_url": data.get("stable_url"),
            "backup_url": data.get("backup_url"),
            "final_url": data.get("final_url"),
            "isbn_list_json": dumps_json(data.get("isbn_list")),
            "oclc_list_json": dumps_json(data.get("oclc_list")),
            "permanent_id": data.get("permanent_id"),
            "http_status": data.get("http_status"),
            "content_type": data.get("content_type"),
            "verification_source": record.verification_source,
            "verification_date": data.get("verification_date"),
            "notes": data.get("notes"),
            "confidence_level": str(record.confidence_level),
            "raw_payload_json": dumps_json(data.get("raw_payload")),
            "created_at": record.created_at or now,
            "updated_at": now,
        }
        return row

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM records WHERE record_id = ?", (record_id,)
        ).fetchone()
        return dict(row) if row else None

    def find_records_needing_verification(self, max_age_days: int | None = None) -> list[dict[str, Any]]:
        """Records with NULL verification_date, or older than ``max_age_days``."""
        if max_age_days is None:
            where = "verification_date IS NULL AND stable_url IS NOT NULL"
            params: tuple[Any, ...] = ()
        else:
            where = (
                "(verification_date IS NULL OR verification_date < datetime('now', ?)) "
                "AND stable_url IS NOT NULL"
            )
            params = (f"-{int(max_age_days)} days",)
        rows = self.conn.execute(
            f"SELECT * FROM records WHERE {where} ORDER BY subject_id, record_id", params
        ).fetchall()
        return [dict(r) for r in rows]

    def update_record_verification(
        self,
        record_id: str,
        *,
        http_status: int | None,
        final_url: str | None,
        content_type: str | None,
        verified_at: str,
        confidence_level: str | None = None,
    ) -> None:
        with self.transaction():
            self.conn.execute(
                """
                UPDATE records
                   SET http_status = ?,
                       final_url   = COALESCE(?, final_url),
                       content_type = ?,
                       verification_date = ?,
                       confidence_level = COALESCE(?, confidence_level),
                       updated_at = ?
                 WHERE record_id = ?
                """,
                (
                    http_status,
                    final_url,
                    content_type,
                    verified_at,
                    confidence_level,
                    utc_now_iso(),
                    record_id,
                ),
            )

    def all_records(self, subject_id: str | None = None) -> list[dict[str, Any]]:
        if subject_id:
            rows = self.conn.execute(
                "SELECT * FROM records WHERE subject_id = ? ORDER BY record_id", (subject_id,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM records ORDER BY record_id").fetchall()
        return [dict(r) for r in rows]

    # -- verification log (append-only) -------------------------------------
    def log_verification(self, entry: VerificationLogEntry) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO verification_log
                    (record_id, checked_url, http_status, final_url, error_message, checked_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.record_id,
                    entry.checked_url,
                    entry.http_status,
                    entry.final_url,
                    entry.error_message,
                    entry.checked_at,
                ),
            )

    # -- diagnostics ----------------------------------------------------------
    def add_diagnostic(self, diag: SourceDiagnostic) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO source_diagnostics
                    (connector, subject_id, target_url, http_status, issue_type, detail, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    diag.connector,
                    diag.subject_id,
                    diag.target_url,
                    diag.http_status,
                    str(diag.issue_type),
                    diag.detail,
                    diag.recorded_at,
                ),
            )

    def list_diagnostics(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM source_diagnostics ORDER BY recorded_at DESC, id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # -- caption tracks -------------------------------------------------------
    def replace_caption_tracks(self, tracks: Sequence[CaptionTrack]) -> None:
        """Delete-then-insert per record so repeated checks stay idempotent."""
        record_ids = sorted({t.record_id for t in tracks})
        with self.transaction():
            if record_ids:
                placeholders = ",".join("?" for _ in record_ids)
                self.conn.execute(
                    f"DELETE FROM caption_tracks WHERE record_id IN ({placeholders})",
                    record_ids,
                )
            for t in tracks:
                self.conn.execute(
                    """
                    INSERT INTO caption_tracks
                        (record_id, video_id, language, track_kind, formats_json, checked_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t.record_id,
                        t.video_id,
                        t.language,
                        str(t.track_kind),
                        dumps_json(t.formats),
                        t.checked_at,
                    ),
                )

    def list_caption_tracks(self, record_id: str | None = None) -> list[dict[str, Any]]:
        if record_id:
            rows = self.conn.execute(
                "SELECT * FROM caption_tracks WHERE record_id = ? ORDER BY language, track_kind",
                (record_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM caption_tracks ORDER BY record_id, language, track_kind"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["formats"] = json.loads(d.pop("formats_json") or "[]")
            out.append(d)
        return out

    # -- stats ----------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        def scalar(sql: str, params: Sequence[Any] = ()) -> int:
            return int(self.conn.execute(sql, params).fetchone()[0])

        by_tier = {
            r["tier"]: r["n"]
            for r in self.conn.execute(
                "SELECT tier, COUNT(*) AS n FROM subjects GROUP BY tier"
            )
        }
        by_source = {
            r["verification_source"]: r["n"]
            for r in self.conn.execute(
                "SELECT verification_source, COUNT(*) AS n FROM records GROUP BY verification_source"
            )
        }
        by_access = {
            r["access_type"]: r["n"]
            for r in self.conn.execute(
                "SELECT access_type, COUNT(*) AS n FROM records GROUP BY access_type"
            )
        }
        by_issue = {
            r["issue_type"]: r["n"]
            for r in self.conn.execute(
                "SELECT issue_type, COUNT(*) AS n FROM source_diagnostics GROUP BY issue_type"
            )
        }
        return {
            "schema_version": self.get_schema_version(),
            "subjects": scalar("SELECT COUNT(*) FROM subjects"),
            "subjects_by_tier": by_tier,
            "records": scalar("SELECT COUNT(*) FROM records"),
            "records_by_source": by_source,
            "records_by_access_type": by_access,
            "unverified_records": scalar(
                "SELECT COUNT(*) FROM records WHERE verification_date IS NULL"
            ),
            "broken_urls": scalar(
                "SELECT COUNT(*) FROM records WHERE http_status IS NOT NULL AND http_status >= 400"
            ),
            "verification_events": scalar("SELECT COUNT(*) FROM verification_log"),
            "diagnostics": scalar("SELECT COUNT(*) FROM source_diagnostics"),
            "diagnostics_by_issue": by_issue,
            "caption_tracks": scalar("SELECT COUNT(*) FROM caption_tracks"),
        }


def open_database(path: str | Path, *, create: bool = False) -> Database:
    """Open an existing DB (or create+initialize when ``create=True``)."""
    p = Path(path)
    if not p.exists() and not create:
        raise FileNotFoundError(
            f"database not found at {p}; run `corpus-ingest init --db {p}` first"
        )
    db = Database(p)
    if db.get_schema_version() == 0:
        db.init_schema()
    return db
