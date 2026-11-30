"""Open Library connector: ``search.json`` query families plus works/editions lookup.

Rate limits (per spec): 2.5 req/s with a contact email, 0.9 req/s without one.
Access mapping is derived strictly from ``ebook_access`` / ``public_scan_b`` / ``has_fulltext``;
borrowable and print-disabled items are NEVER labelled ``Free full text``.
"""

from __future__ import annotations

import re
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

BASE = "https://openlibrary.org"
SEARCH_FIELDS = (
    "key,title,author_name,first_publish_year,isbn,oclc,lccn,ia,has_fulltext,"
    "ebook_access,public_scan_b,publisher,language,subject"
)
_ISBN10_RE = re.compile(r"^\d{9}[\dXx]$")
_ISBN13_RE = re.compile(r"^97[89]\d{10}$")


def classify_isbns(values: list[Any] | None) -> tuple[list[str], list[str]]:
    """Split raw Open Library ``isbn`` values into (isbn10, isbn13), deduped & sorted."""
    isbn10: set[str] = set()
    isbn13: set[str] = set()
    for v in values or []:
        s = str(v).strip().replace("-", "").replace(" ", "")
        if _ISBN10_RE.match(s):
            isbn10.add(s.upper())
        elif _ISBN13_RE.match(s):
            isbn13.add(s)
    return sorted(isbn10), sorted(isbn13)


def map_ebook_access(doc: dict[str, Any]) -> tuple[AccessType, str | None]:
    """Conservative access mapping per the ingestion spec."""
    ebook_access = (doc.get("ebook_access") or "").lower()
    public_scan = doc.get("public_scan_b")
    has_fulltext = bool(doc.get("has_fulltext"))
    if ebook_access == "public" and public_scan is True:
        return AccessType.FREE_FULL_TEXT, None
    if ebook_access == "borrowable":
        return AccessType.LIBRARY_BORROWING, (
            "Open Library borrowable edition (controlled digital lending)"
        )
    if ebook_access == "printdisabled":
        return AccessType.RESTRICTED, (
            "Open Library print-disabled: accessible only to qualifying patrons"
        )
    if ebook_access in ("restricted", "nonexistent") or not has_fulltext:
        return AccessType.CATALOGUE_ONLY, None
    return AccessType.CATALOGUE_ONLY, None


class OpenLibraryConnector(BaseConnector):
    name = "open_library"
    rate_per_second = 2.5
    hosts = ("openlibrary.org",)

    def effective_rate(self) -> float:
        email = self.client.user_agent
        has_real_contact = "researcher@example.com" not in email
        return 2.5 if has_real_contact else 0.9

    # ---------------------------------------------------------------- search
    def _search(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        merged = {"fields": SEARCH_FIELDS, "limit": 50, **params}
        try:
            resp = self.client.get(f"{BASE}/search.json", params=merged)
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(
                target_url=f"{BASE}/search.json", issue_type="sitemap_unreachable",
                detail=f"network error: {exc}",
            )
            return []
        if resp.status_code == 429:
            raise ConnectorAbort("Open Library returned HTTP 429; aborting connector cleanly")
        if resp.status_code >= 400:
            self.record_diagnostic(
                target_url=f"{BASE}/search.json",
                issue_type="rate_limited" if resp.status_code >= 500 else "parse_changed",
                http_status=resp.status_code,
                detail=f"search.json HTTP {resp.status_code} for params {sorted(params)}",
            )
            return []
        try:
            payload = resp.json()
        except ValueError:
            self.record_diagnostic(
                target_url=f"{BASE}/search.json", issue_type="parse_changed",
                http_status=resp.status_code, detail="non-JSON body from search.json",
            )
            return []
        docs = payload.get("docs") or []
        return [d for d in docs if isinstance(d, dict)]

    def _query_families_for(self, subject: Subject) -> list[dict[str, Any]]:
        families: list[dict[str, Any]] = []
        names = [subject.canonical_name.split("(")[0].strip(), *subject.variants]
        primary = names[0]
        for family in self.ctx.query_families:
            term = {"correspondence": "correspondence", "letters": "letters",
                    "interviews": "interviews", "conversations": "conversations",
                    "speeches": "speeches", "debates": "debates"}[family]
            families.append({"author": primary, "title": term})
            if len(names) > 1:
                alt = names[1]
                families.append({"author": alt, "title": term})
        return families

    def search_subject(self, subject: Subject) -> Iterator[Record]:
        seen_keys: set[str] = set()
        for params in self._query_families_for(subject):
            for doc in self._search(params):
                key = doc.get("key")
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                rec = self.build_record(subject, doc)
                if rec is not None:
                    self.stats["yielded"] += 1
                    yield rec

    # ------------------------------------------------------------- editions
    def lookup_editions(self, work_key: str) -> list[dict[str, Any]]:
        """Optional deepening call: ``/works/{OLID}/editions.json``."""
        url = f"{BASE}{work_key}/editions.json"
        try:
            resp = self.client.get(url, params={"limit": 20})
            if resp.status_code >= 400:
                return []
            data = resp.json()
            return list(data.get("entries") or [])
        except Exception:  # noqa: BLE001
            return []

    # -------------------------------------------------------------- mapping
    def build_record(self, subject: Subject, doc: dict[str, Any]) -> Record | None:
        title = (doc.get("title") or "").strip()
        if not title:
            return None
        authors = [str(a) for a in (doc.get("author_name") or [])]
        creator_blob = "; ".join(authors)

        verdict = self.evaluate(subject, creator=creator_blob, title=title,
                                extra_text=" ".join(str(s) for s in (doc.get("subject") or [])))
        if not verdict.matched:
            return None

        access, restrictions = map_ebook_access(doc)
        item_type = verdict.forced_item_type or ItemType.OTHER
        notes = list(verdict.notes)

        flag = false_correspondence_reason(title, subject)
        if flag:
            notes.append(f"excluded from Correspondence collection by rule: {flag}")

        transcript = TranscriptStatus.UNKNOWN
        if item_type in (ItemType.INTERVIEW, ItemType.DEBATE, ItemType.PANEL,
                         ItemType.SPEECH, ItemType.LECTURE, ItemType.ORAL_HISTORY) \
                or looks_like_spoken_interview(title):
            # A printed book of interviews is a published transcript, never an audio record.
            transcript = TranscriptStatus.TRANSCRIPT_PUBLISHED_AS_A_BOOK
            notes.append("spoken-word candidate sourced from print catalogue: "
                         "transcript published as a book")

        isbn10, isbn13 = classify_isbns(doc.get("isbn"))
        oclcs = sorted({str(o).strip() for o in (doc.get("oclc") or []) if str(o).strip()})
        lccns = [str(x).strip() for x in (doc.get("lccn") or []) if str(x).strip()]
        ia_ids = [str(x).strip() for x in (doc.get("ia") or []) if str(x).strip()]
        publishers = [str(p) for p in (doc.get("publisher") or []) if p]
        languages = [str(l) for l in (doc.get("language") or []) if l]
        subjects_terms = [str(s) for s in (doc.get("subject") or []) if s][:12]

        key = doc["key"]
        record_id = make_record_id(subject.subject_id, self.name, f"key:{key}")
        permanent_bits = [f"ol:{key}"]
        if lccns:
            permanent_bits.append(f"lccn:{lccns[0]}")
        if ia_ids:
            permanent_bits.append(f"ia:{ia_ids[0]}")

        completeness = Completeness.UNKNOWN
        title_l = title.lower()
        if "complete letters" in title_l or "complete correspondence" in title_l:
            completeness = Completeness.COMPLETE
        elif "selected letters" in title_l or "selected correspondence" in title_l:
            completeness = Completeness.SELECTED
        elif "uncollected" in title_l:
            completeness = Completeness.SUBSTANTIALLY_COMPLETE

        return Record(
            record_id=record_id,
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=None,
            item_title=title,
            item_type=item_type,
            subtype="published volume" if item_type is ItemType.CORRESPONDENCE_COLLECTION else None,
            original_date=str(doc["first_publish_year"]) if doc.get("first_publish_year") else None,
            publication_date=str(doc["first_publish_year"]) if doc.get("first_publish_year") else None,
            date_range_covered=None,
            editor_interviewer_moderator=None,
            publisher_venue_repository=publishers[0] if publishers else None,
            collection_or_series=None,
            repository_id_or_call_no=lccns[0] if lccns else None,
            language=languages[0] if languages else "eng",
            original_medium="print",
            current_format=("ebook" if access in (AccessType.FREE_FULL_TEXT,
                                                  AccessType.LIBRARY_BORROWING) else "catalogue"),
            transcript_status=transcript,
            completeness=completeness,
            direction_of_correspondence=("Both" if item_type is ItemType.CORRESPONDENCE_COLLECTION
                                         else None),
            recipient_or_audience_type=None,
            major_topics=subjects_terms or None,
            stylistic_scores=None,
            access_type=access,
            access_restrictions=restrictions,
            rights_status=("Public scanning enabled" if doc.get("public_scan_b") is True else None),
            stable_url=f"{BASE}{key}",
            backup_url=(f"https://archive.org/details/{ia_ids[0]}" if ia_ids else None),
            final_url=None,
            isbn_list=isbn10 + isbn13 or None,
            oclc_list=oclcs or None,
            permanent_id=permanent_bits[0],
            http_status=None,
            content_type=None,
            verification_source=self.name,
            verification_date=None,
            notes="; ".join(notes) if notes else None,
            confidence_level=ConfidenceLevel.HIGH if access is AccessType.FREE_FULL_TEXT
            else ConfidenceLevel.MODERATE,
            raw_payload=doc,
        )


__all__ = ["OpenLibraryConnector", "classify_isbns", "map_ebook_access", "SEARCH_FIELDS"]
