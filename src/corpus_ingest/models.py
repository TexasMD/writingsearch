"""Pydantic v2 models + controlled-vocabulary StrEnums for the corpus_ingest pipeline.

All enums are strict ``enum.StrEnum`` subclasses so SQLite round-tripping, YAML config,
JSON export and CLI argument parsing share one canonical string vocabulary.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --------------------------------------------------------------------------- #
# Controlled vocabularies
# --------------------------------------------------------------------------- #
class ItemType(StrEnum):
    CORRESPONDENCE_COLLECTION = "Correspondence collection"
    INDIVIDUAL_LETTER = "Individual letter"
    ARCHIVAL_CORRESPONDENCE = "Archival correspondence"
    INTERVIEW = "Interview"
    ORAL_HISTORY = "Oral history"
    DEBATE = "Debate"
    DISCUSSION = "Discussion"
    PANEL = "Panel"
    SPEECH = "Speech"
    LECTURE = "Lecture"
    READING = "Reading"
    QA = "Q&A"
    TESTIMONY = "Testimony"
    PODCAST = "Podcast"
    RADIO_PROGRAM = "Radio program"
    TELEVISION_PROGRAM = "Television program"
    DOCUMENTARY = "Documentary"
    OTHER = "Other"


class TranscriptStatus(StrEnum):
    FULL_OFFICIAL_TRANSCRIPT = "Full official transcript"
    FULL_AUTHORIZED_EDITED_TRANSCRIPT = "Full authorized edited transcript"
    FULL_SCHOLARLY_TRANSCRIPTION = "Full scholarly transcription"
    FULL_SYNCHRONIZED_TRANSCRIPT = "Full synchronized transcript"
    PARTIAL_OFFICIAL_TRANSCRIPT = "Partial official transcript"
    EXCERPT = "Excerpt"
    HUMAN_GENERATED_CAPTIONS = "Human-generated captions"
    AUTOMATICALLY_GENERATED_CAPTIONS = "Automatically generated captions"
    TRANSCRIPT_PUBLISHED_AS_A_BOOK = "Transcript published as a book"
    MANUSCRIPT_FACSIMILE_ONLY = "Manuscript facsimile only"
    AUDIO_VIDEO_ONLY = "Audio/video only"
    SUMMARY_ONLY = "Summary only"
    CATALOGUE_RECORD_ONLY = "Catalogue record only"
    UNKNOWN = "Unknown"


class AccessType(StrEnum):
    FREE_FULL_TEXT = "Free full text"
    FREE_MANUSCRIPT_IMAGES = "Free manuscript images"
    FREE_TRANSCRIPT = "Free transcript"
    FREE_AUDIO = "Free audio"
    FREE_VIDEO = "Free video"
    FREE_WITH_REGISTRATION = "Free with registration"
    LIBRARY_BORROWING = "Library borrowing"
    SUBSCRIPTION = "Subscription"
    INSTITUTIONAL_ACCESS = "Institutional access"
    COMMERCIAL_PURCHASE = "Commercial purchase"
    ONSITE_ARCHIVE_ACCESS = "Onsite archive access"
    PERMISSION_REQUIRED = "Permission required"
    RESTRICTED = "Restricted"
    CATALOGUE_ONLY = "Catalogue only"
    UNAVAILABLE = "Unavailable"
    UNKNOWN = "Unknown"


class Completeness(StrEnum):
    COMPLETE = "Complete"
    SUBSTANTIALLY_COMPLETE = "Substantially complete"
    SELECTED = "Selected"
    EDITED = "Edited"
    ABRIDGED = "Abridged"
    EXCERPTED = "Excerpted"
    FRAGMENTARY = "Fragmentary"
    UNKNOWN = "Unknown"


class ConfidenceLevel(StrEnum):
    HIGH = "High"
    MODERATE = "Moderate"
    LOW = "Low"


class Tier(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    SPECIALIST = "specialist"


class IssueType(StrEnum):
    RATE_LIMITED = "rate_limited"
    CAPTCHA = "captcha"
    ROBOTS_DISALLOWED = "robots_disallowed"
    SITEMAP_UNREACHABLE = "sitemap_unreachable"
    PARSE_CHANGED = "parse_changed"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"


class TrackKind(StrEnum):
    HUMAN_SUBTITLE = "human_subtitle"
    AUTO_CAPTION = "auto_caption"


class DirectionOfCorrespondence(StrEnum):
    OUTGOING = "Outgoing"
    INCOMING = "Incoming"
    BOTH = "Both"
    UNKNOWN = "Unknown"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    """Exact UTC ISO-8601 timestamp (second precision, 'Z' suffix)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "")
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = _SLUG_STRIP_RE.sub("-", ascii_only).strip("-")
    return slug or "unknown"


def stable_hash12(payload: str) -> str:
    """Deterministic 12-hex-char digest used inside canonical record_id keys."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def make_record_id(subject_id: str, source: str, *parts: str) -> str:
    joined = "|".join(p.strip().casefold() for p in parts if p is not None)
    return f"{subject_id}:{source}:{stable_hash12(joined)}"


# --------------------------------------------------------------------------- #
# Configuration models
# --------------------------------------------------------------------------- #
class Subject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_id: str
    canonical_name: str
    tier: Tier
    variants: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    known_exclusions: list[str] = Field(default_factory=list)
    completeness_status: str = "Preliminary search only"

    @field_validator("subject_id")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", v):
            raise ValueError(f"subject_id must be a lowercase slug, got {v!r}")
        return v


class SubjectsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    subjects: list[Subject]

    @field_validator("subjects")
    @classmethod
    def _unique_ids(cls, v: list[Subject]) -> list[Subject]:
        ids = [s.subject_id for s in v]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate subject_id values: {dupes}")
        return v


class SeedUrl(BaseModel):
    model_config = ConfigDict(extra="allow")

    seed_id: str
    subject_id: str | None = None
    url: str
    purpose: str = ""
    expected_item_type: str | None = None


class SeedsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    seeds: list[SeedUrl] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Row / record models
# --------------------------------------------------------------------------- #
class Record(BaseModel):
    """Canonical ingest record; mirrors the ``records`` table column-for-column."""

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    record_id: str
    subject_id: str
    person: str
    co_participants: list[str] | None = None
    item_title: str
    item_type: ItemType
    subtype: str | None = None
    original_date: str | None = None
    publication_date: str | None = None
    date_range_covered: str | None = None
    editor_interviewer_moderator: str | None = None
    publisher_venue_repository: str | None = None
    collection_or_series: str | None = None
    repository_id_or_call_no: str | None = None
    language: str | None = None
    original_medium: str | None = None
    current_format: str | None = None
    transcript_status: TranscriptStatus = TranscriptStatus.UNKNOWN
    completeness: Completeness = Completeness.UNKNOWN
    direction_of_correspondence: str | None = None
    recipient_or_audience_type: str | None = None
    major_topics: list[str] | None = None
    stylistic_scores: dict[str, Any] | None = None  # NEVER auto-populated
    access_type: AccessType = AccessType.UNKNOWN
    access_restrictions: str | None = None
    rights_status: str | None = None
    stable_url: str | None = None
    backup_url: str | None = None
    final_url: str | None = None
    isbn_list: list[str] | None = None
    oclc_list: list[str] | None = None
    permanent_id: str | None = None
    http_status: int | None = None
    content_type: str | None = None
    verification_source: str
    verification_date: str | None = None
    notes: str | None = None
    confidence_level: ConfidenceLevel = ConfidenceLevel.MODERATE
    raw_payload: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("stylistic_scores")
    @classmethod
    def _no_auto_scores(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is not None and not isinstance(v, dict):
            raise ValueError("stylistic_scores must be NULL or a manually-authored dict")
        return v


class VerificationLogEntry(BaseModel):
    record_id: str
    checked_url: str
    http_status: int | None = None
    final_url: str | None = None
    error_message: str | None = None
    checked_at: str = Field(default_factory=utc_now_iso)


class SourceDiagnostic(BaseModel):
    connector: str
    target_url: str
    issue_type: IssueType
    subject_id: str | None = None
    http_status: int | None = None
    detail: str | None = None
    recorded_at: str = Field(default_factory=utc_now_iso)


class CaptionTrack(BaseModel):
    record_id: str
    video_id: str
    language: str
    track_kind: TrackKind
    formats: list[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utc_now_iso)


class UrlCheckResult(BaseModel):
    """Outcome of one live HEAD/GET verification."""

    url: str
    method: Literal["HEAD", "GET"]
    http_status: int | None
    final_url: str | None
    content_type: str | None
    page_title: str | None = None
    paywall_hint: str | None = None
    error_message: str | None = None
    verified_at: str = Field(default_factory=utc_now_iso)
    from_cache: bool = False


def dumps_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def loads_json(raw: str | None) -> Any:
    if raw is None or raw == "":
        return None
    return json.loads(raw)


__all__ = [
    "ItemType",
    "TranscriptStatus",
    "AccessType",
    "Completeness",
    "ConfidenceLevel",
    "Tier",
    "IssueType",
    "TrackKind",
    "DirectionOfCorrespondence",
    "Subject",
    "SubjectsFile",
    "SeedUrl",
    "SeedsFile",
    "Record",
    "VerificationLogEntry",
    "SourceDiagnostic",
    "CaptionTrack",
    "UrlCheckResult",
    "utc_now_iso",
    "slugify",
    "stable_hash12",
    "make_record_id",
    "dumps_json",
    "loads_json",
]
