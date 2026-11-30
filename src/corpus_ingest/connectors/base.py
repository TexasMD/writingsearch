"""Abstract base connector shared by every source implementation.

A connector yields fully-formed :class:`~corpus_ingest.models.Record` objects; the CLI/orchestrator
is responsible for upserting them so that idempotency lives in exactly one place (``db.py``).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from ..db import Database
from ..disambiguate import evaluate_candidate
from ..http_client import ResilientClient
from ..models import AccessType, ItemType, Record, Subject, TranscriptStatus


@dataclass
class ConnectorContext:
    """Everything a connector needs: HTTP client, DB handle, config, run flags."""

    client: ResilientClient
    db: Database
    subjects: list[Subject] = field(default_factory=list)
    dry_run: bool = False
    max_pages: int = 3
    query_families: tuple[str, ...] = (
        "correspondence",
        "letters",
        "interviews",
        "conversations",
        "speeches",
        "debates",
    )

    def subject_map(self) -> dict[str, Subject]:
        return {s.subject_id: s for s in self.subjects}


class ConnectorAbort(RuntimeError):
    """Raised when a source must be abandoned cleanly (rate limit, CAPTCHA, robots)."""


class BaseConnector(abc.ABC):
    #: slug used in ``record_id`` / ``verification_source`` / diagnostics
    name: str = "base"
    #: default requests-per-second for the primary host of this source
    rate_per_second: float = 1.0
    #: hosts this connector talks to (registered with the shared rate limiter)
    hosts: tuple[str, ...] = ()

    def __init__(self, ctx: ConnectorContext):
        self.ctx = ctx
        self.client = ctx.client
        self.db = ctx.db
        self.stats: dict[str, int] = {"yielded": 0, "skipped_disambiguation": 0, "errors": 0}

    # -- required API -------------------------------------------------------
    @abc.abstractmethod
    def search_subject(self, subject: Subject) -> Iterator[Record]:
        """Yield candidate records for one subject (must respect disambiguation)."""

    # -- shared helpers -----------------------------------------------------
    def run(self, subjects: Iterable[Subject]) -> Iterator[Record]:
        for subject in subjects:
            try:
                yield from self.search_subject(subject)
            except ConnectorAbort:
                raise
            except Exception as exc:  # noqa: BLE001 - connectors must never kill the run
                self.stats["errors"] += 1
                self.record_diagnostic(
                    target_url=f"connector://{self.name}/{subject.subject_id}",
                    issue_type="parse_changed",
                    detail=f"{type(exc).__name__}: {exc}",
                    subject_id=subject.subject_id,
                )

    def evaluate(self, subject: Subject, *, creator: str | None, title: str | None,
                 extra_text: str | None = None):
        verdict = evaluate_candidate(
            subject, creator=creator, title=title, extra_text=extra_text
        )
        if not verdict.matched:
            self.stats["skipped_disambiguation"] += 1
        return verdict

    def record_diagnostic(self, *, target_url: str, issue_type: str, detail: str,
                          subject_id: str | None = None,
                          http_status: int | None = None) -> None:
        from ..models import IssueType, SourceDiagnostic

        self.db.add_diagnostic(
            SourceDiagnostic(
                connector=self.name,
                subject_id=subject_id,
                target_url=target_url,
                http_status=http_status,
                issue_type=IssueType(issue_type),
                detail=detail,
            )
        )

    # -- conservative mapping defaults --------------------------------------
    @staticmethod
    def default_access_for_medium(medium: str | None) -> AccessType:
        m = (medium or "").lower()
        if m in ("texts", "book", "image"):
            return AccessType.FREE_FULL_TEXT
        if m == "audio":
            return AccessType.FREE_AUDIO
        if m in ("movies", "video", "webm"):
            return AccessType.FREE_VIDEO
        return AccessType.UNKNOWN

    @staticmethod
    def guard_transcript_never_overclaim(item_type: ItemType,
                                         transcript: TranscriptStatus) -> TranscriptStatus:
        """Catalogue-only sources may never claim a transcript exists."""
        if item_type is ItemType.ARCHIVAL_CORRESPONDENCE and transcript in (
            TranscriptStatus.UNKNOWN,
        ):
            return TranscriptStatus.CATALOGUE_RECORD_ONLY
        return transcript


__all__ = ["BaseConnector", "ConnectorContext", "ConnectorAbort"]
