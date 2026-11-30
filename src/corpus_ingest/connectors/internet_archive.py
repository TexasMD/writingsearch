"""Internet Archive connector: ``advancedsearch.php`` + optional ``/metadata/{id}``.

Hard rules implemented here:
* ``access-restricted-item`` truthy OR lending collections (``inlibrary``/``printdisabled``)
  => NEVER ``Free full text``; mapped to ``Library borrowing`` / ``Restricted`` with an
  explicit ``access_restrictions`` note.
* Paging is capped well under the 10,000-row Lucene window (default page cap = 8 x rows=50).
* 1.0 req/s with exponential backoff on 429/5xx handled by the shared client.
"""

from __future__ import annotations

from typing import Any, Iterator

from ..models import (
    AccessType,
    Completeness,
    ConfidenceLevel,
    ItemType,
    Record,
    Subject,
    TranscriptStatus,
    make_record_id,
)
from ..disambiguate import false_correspondence_reason, looks_like_spoken_interview
from .base import BaseConnector, ConnectorAbort

BASE = "https://archive.org"
FL_FIELDS = (
    "identifier", "title", "creator", "date", "mediatype", "collection", "language",
    "licenseurl", "publisher", "description", "isbn", "oclc-id", "access-restricted-item",
)
LENDING_COLLECTIONS = {"inlibrary", "printdisabled", "lendinglibrary", "acav"}
MAX_PAGE_CAP = 100          # absolute safety ceiling (rows=50 -> 5,000 docs max)
DEFAULT_PAGE_CAP = 8        # conservative default per spec ("well under 10,000")

MEDIA_FAMILIES: dict[str, tuple[str, ...]] = {
    "letters": ("texts",),
    "correspondence": ("texts",),
    "interviews": ("audio", "movies"),
    "conversations": ("audio", "movies"),
    "speeches": ("audio", "movies"),
    "lectures": ("audio", "movies"),
    "debates": ("audio", "movies"),
}


def is_truthy_restriction(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def map_ia_access(doc: dict[str, Any]) -> tuple[AccessType, str | None, TranscriptStatus]:
    """Conservative IA access mapping — never over-claims free full text."""
    restricted = is_truthy_restriction(doc.get("access-restricted-item"))
    collections = {c.lower() for c in as_list(doc.get("collection"))}
    lending = bool(collections & LENDING_COLLECTIONS)
    mediatype = (doc.get("mediatype") or "").lower()

    if restricted or lending:
        access = AccessType.LIBRARY_BORROWING if lending else AccessType.RESTRICTED
        reason = "Internet Archive controlled digital lending / access-restricted-item"
        transcript = (TranscriptStatus.AUDIO_VIDEO_ONLY if mediatype in ("audio", "movies")
                      else TranscriptStatus.CATALOGUE_RECORD_ONLY)
        return access, reason, transcript

    licenseurl = doc.get("licenseurl") or ""
    if mediatype == "texts":
        return AccessType.FREE_FULL_TEXT, None, TranscriptStatus.MANUSCRIPT_FACSIMILE_ONLY \
            if "manuscript" in str(doc.get("description") or "").lower() \
            else TranscriptStatus.UNKNOWN
    if mediatype == "audio":
        return AccessType.FREE_AUDIO, None, TranscriptStatus.AUDIO_VIDEO_ONLY
    if mediatype in ("movies", "web"):
        return AccessType.FREE_VIDEO, None, TranscriptStatus.AUDIO_VIDEO_ONLY
    access = AccessType.FREE_FULL_TEXT if licenseurl else AccessType.CATALOGUE_ONLY
    return access, None, TranscriptStatus.UNKNOWN


class InternetArchiveConnector(BaseConnector):
    name = "internet_archive"
    rate_per_second = 1.0
    hosts = ("archive.org",)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.page_cap = min(DEFAULT_PAGE_CAP, MAX_PAGE_CAP)
        self.fetch_metadata = True

    # ------------------------------------------------------------- searching
    def _lucene_query(self, subject: Subject, family: str, mediatypes: tuple[str, ...]) -> str:
        names = [subject.canonical_name.split("(")[0].strip(), *subject.variants]
        quoted = " OR ".join(f'"{n}"' for n in dict.fromkeys(names) if n)
        terms = {
            "letters": 'title:(letters OR letter OR correspondence)',
            "correspondence": 'title:(correspondence OR letters OR papers)',
            "interviews": 'title:(interview OR interviews OR conversation)',
            "conversations": 'title:(conversation OR conversations OR talks)',
            "speeches": 'title:(speech OR address OR oration)',
            "lectures": 'title:(lecture OR lectures OR tan lecture)',
            "debates": 'title:(debate OR debates OR panel)',
        }[family]
        media = " OR ".join(f"mediatype:{m}" for m in mediatypes)
        return f'({quoted}) AND ({terms}) AND ({media})'

    def _advanced_search(self, query: str, page: int) -> dict[str, Any] | None:
        params = {
            "q": query,
            "fl[]": list(FL_FIELDS),
            "page": page,
            "rows": 50,
            "output": "json",
        }
        try:
            resp = self.client.get(f"{BASE}/advancedsearch.php", params=params)
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(
                target_url=f"{BASE}/advancedsearch.php", issue_type="sitemap_unreachable",
                detail=f"network error: {exc}",
            )
            return None
        if resp.status_code == 429:
            raise ConnectorAbort("Internet Archive HTTP 429 persisted after retries; aborting")
        if resp.status_code >= 400:
            self.record_diagnostic(
                target_url=f"{BASE}/advancedsearch.php",
                issue_type="rate_limited" if resp.status_code >= 500 else "parse_changed",
                http_status=resp.status_code,
                detail=f"advancedsearch.php HTTP {resp.status_code}",
            )
            return None
        try:
            return resp.json()
        except ValueError:
            self.record_diagnostic(
                target_url=f"{BASE}/advancedsearch.php", issue_type="parse_changed",
                http_status=resp.status_code, detail="non-JSON advancedsearch response",
            )
            return None

    def search_subject(self, subject: Subject) -> Iterator[Record]:
        seen: set[str] = set()
        families = [f for f in self.ctx.query_families if f in MEDIA_FAMILIES]
        families += ["lectures"] if "lectures" not in families else []
        for family in families:
            mediatypes = MEDIA_FAMILIES[family]
            query = self._lucene_query(subject, family, mediatypes)
            for page in range(1, self.page_cap + 1):
                payload = self._advanced_search(query, page)
                if payload is None:
                    break
                response = payload.get("response") or {}
                docs = response.get("docs") or []
                if not docs:
                    break
                num_found = int(response.get("numFound") or 0)
                for doc in docs:
                    identifier = str(doc.get("identifier") or "").strip()
                    if not identifier or identifier in seen:
                        continue
                    seen.add(identifier)
                    enriched = self._maybe_metadata(identifier, doc)
                    rec = self.build_record(subject, enriched, family)
                    if rec is not None:
                        self.stats["yielded"] += 1
                        yield rec
                if page * 50 >= num_found:
                    break

    def _maybe_metadata(self, identifier: str, doc: dict[str, Any]) -> dict[str, Any]:
        """Optional deepening via /metadata/{id} — merges metadata when search row is thin."""
        if not self.fetch_metadata or doc.get("access-restricted-item") is not None:
            return doc
        url = f"{BASE}/metadata/{identifier}"
        try:
            resp = self.client.get(url)
            if resp.status_code >= 400:
                return doc
            meta = (resp.json().get("metadata") or {})
            merged = dict(doc)
            for k in ("access-restricted-item", "collection", "creator", "language",
                      "licenseurl", "publisher", "description", "isbn"):
                if k in meta and not merged.get(k):
                    merged[k] = meta[k]
            return merged
        except Exception:  # noqa: BLE001 - metadata enrichment is best-effort
            return doc

    # -------------------------------------------------------------- mapping
    def build_record(self, subject: Subject, doc: dict[str, Any],
                     family: str) -> Record | None:
        title = (as_list(doc.get("title")) or [""])[0].strip()
        if not title:
            return None
        creators = "; ".join(as_list(doc.get("creator")))
        description = " ".join(as_list(doc.get("description")))[:2000]

        verdict = self.evaluate(subject, creator=creators, title=title, extra_text=description)
        if not verdict.matched:
            return None

        access, restrictions, transcript = map_ia_access(doc)
        item_type = verdict.forced_item_type or ItemType.OTHER
        notes = list(verdict.notes)
        flag = false_correspondence_reason(title, subject)
        if flag:
            notes.append(f"excluded from Correspondence collection by rule: {flag}")
        if restrictions:
            notes.append(f"access guard applied: {restrictions}")
        if transcript is TranscriptStatus.AUDIO_VIDEO_ONLY and not looks_like_spoken_interview(title):
            transcript = TranscriptStatus.UNKNOWN

        identifier = str(doc["identifier"])
        collections = as_list(doc.get("collection"))
        languages = as_list(doc.get("language"))
        isbns = as_list(doc.get("isbn"))
        oclcs = as_list(doc.get("oclc-id"))
        mediatype = (doc.get("mediatype") or "").lower()
        date = (as_list(doc.get("date")) or [None])[0]

        completeness = Completeness.UNKNOWN
        tl = title.lower()
        if "complete" in tl:
            completeness = Completeness.COMPLETE
        elif "selected" in tl or "anthology" in tl:
            completeness = Completeness.SELECTED
        elif "excerpt" in tl or "part 1" in tl:
            completeness = Completeness.EXCERPTED

        return Record(
            record_id=make_record_id(subject.subject_id, self.name, f"identifier:{identifier}"),
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=None,
            item_title=title,
            item_type=item_type,
            subtype=mediatype or family,
            original_date=str(date) if date else None,
            publication_date=str(date) if date else None,
            date_range_covered=None,
            editor_interviewer_moderator=None,
            publisher_venue_repository=(as_list(doc.get("publisher")) or [None])[0],
            collection_or_series=collections[0] if collections else None,
            repository_id_or_call_no=None,
            language=(languages[0] if languages else "eng"),
            original_medium=mediatype or "unknown",
            current_format=mediatype or "unknown",
            transcript_status=self.guard_transcript_never_overclaim(item_type, transcript),
            completeness=completeness,
            direction_of_correspondence=("Both" if item_type is ItemType.CORRESPONDENCE_COLLECTION
                                         else None),
            recipient_or_audience_type=None,
            major_topics=[t for t in description.split(".") if t.strip()][:6] or None,
            stylistic_scores=None,
            access_type=access,
            access_restrictions=restrictions,
            rights_status=(as_list(doc.get("licenseurl")) or [None])[0],
            stable_url=f"{BASE}/details/{identifier}",
            backup_url=f"https://archive.org/download/{identifier}" if access in
            (AccessType.FREE_FULL_TEXT, AccessType.FREE_AUDIO, AccessType.FREE_VIDEO) else None,
            final_url=None,
            isbn_list=isbns or None,
            oclc_list=oclcs or None,
            permanent_id=f"ia:{identifier}",
            http_status=None,
            content_type=None,
            verification_source=self.name,
            verification_date=None,
            notes="; ".join(notes) if notes else None,
            confidence_level=ConfidenceLevel.HIGH if restrictions is None
            else ConfidenceLevel.MODERATE,
            raw_payload=doc,
        )


__all__ = ["InternetArchiveConnector", "map_ia_access", "is_truthy_restriction",
           "LENDING_COLLECTIONS", "FL_FIELDS"]
