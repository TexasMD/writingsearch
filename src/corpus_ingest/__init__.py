"""corpus_ingest — local primary-source discovery, verification and SQLite ingestion pipeline.

Public surface re-exported here so library users can ``import corpus_ingest`` directly.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .models import (
    AccessType,
    CaptionTrack,
    Completeness,
    ConfidenceLevel,
    IssueType,
    ItemType,
    Record,
    SeedsFile,
    SeedUrl,
    SourceDiagnostic,
    Subject,
    SubjectsFile,
    Tier,
    TranscriptStatus,
    TrackKind,
    UrlCheckResult,
    VerificationLogEntry,
    make_record_id,
    slugify,
    stable_hash12,
    utc_now_iso,
)
from .db import Database, open_database
from .http_client import ResilientClient, canonicalize_url

__all__ = [
    "__version__",
    "AccessType", "CaptionTrack", "Completeness", "ConfidenceLevel", "IssueType",
    "ItemType", "Record", "SeedsFile", "SeedUrl", "SourceDiagnostic", "Subject",
    "SubjectsFile", "Tier", "TranscriptStatus", "TrackKind", "UrlCheckResult",
    "VerificationLogEntry", "make_record_id", "slugify", "stable_hash12", "utc_now_iso",
    "Database", "open_database", "ResilientClient", "canonicalize_url",
]
