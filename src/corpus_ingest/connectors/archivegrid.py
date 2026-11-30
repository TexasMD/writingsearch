"""ArchiveGrid connector — deliberately defensive.

ArchiveGrid (``researchworks.oclc.org/archivegrid/``) is JS-heavy and frequently blocks
non-browser clients. This connector:

1. checks ``robots.txt`` *before* querying;
2. never fails the run: on 403 / JS-challenge / structure change it logs the exact pre-built
   search URL to ``source_diagnostics`` (``robots_disallowed`` or ``manual_review_required``)
   and returns zero records for that subject;
3. when HTML *is* parseable, extracts collection title, repository, date range, archival/OCLC
   id and finding-aid URL via BeautifulSoup, defaulting every hit to
   ``item_type=Archival correspondence``, ``access_type=Onsite archive access``
   (unless an explicit digitized-content link is confirmed) and
   ``transcript_status=Catalogue record only``. A finding aid is NEVER marked as full text.
"""

from __future__ import annotations

import re
from typing import Iterator
from urllib.parse import quote_plus, urljoin

from bs4 import BeautifulSoup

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
from ..http_client import url_host
from ..disambiguate import false_correspondence_reason
from .base import BaseConnector

BASE_URL = "https://researchworks.oclc.org/archivegrid/"
RATE = 0.5  # req/s

_DATE_RANGE_RE = re.compile(r"(1[6-9]\d{2}|20\d{2})\s*[-–—]\s*(1[6-9]\d{2}|20\d{2}|\d{2})")
_OCLC_RE = re.compile(r"OCo-[Mm][Oo]c(?:lc)?\s*(?:on\s+disk\s+)?(\d{6,12})", re.I)
_ARCHIVEGRID_ID_RE = re.compile(r"/archivegrid/c/(\d+)")


def build_search_url(subject: Subject) -> str:
    """Pre-built ArchiveGrid query URL used both for automated fetch and manual follow-up."""
    names = [subject.canonical_name.split("(")[0].strip(), *subject.variants]
    clauses = " OR ".join(f'"{n}"' for n in dict.fromkeys(x for x in names if x))
    return f"{BASE_URL}?q={quote_plus(clauses)}&searchType=advanced"


def parse_result_html(html: str, base_url: str = BASE_URL) -> list[dict]:
    """Extract result cards from ArchiveGrid HTML; tolerant of structural drift.

    Returns a list of dicts with keys: title, repository, date_range, oclc, archival_id,
    finding_aid_url, has_digitized. Raises ValueError only if there are *no* candidate
    anchors at all (=> caller logs ``parse_changed``).
    """
    soup = BeautifulSoup(html, "lxml")
    cards = soup.select(
        "div.ag-result, div[class*='result'], li[class*='result'], article"
    )
    anchors = [a for a in soup.find_all("a", href=True)
               if _ARCHIVEGRID_ID_RE.search(a["href"])]
    if not cards and not anchors:
        raise ValueError("no recognizable ArchiveGrid result cards or detail anchors in HTML")

    parsed: list[dict] = []
    seen_ids: set[str] = set()
    sources = cards if cards else anchors
    for node in sources:
        anchor = node if node.name == "a" else node.find("a", href=True)
        if anchor is None:
            continue
        href = urljoin(base_url, anchor["href"])
        m = _ARCHIVEGRID_ID_RE.search(href)
        if not m:
            continue
        ag_id = m.group(1)
        if ag_id in seen_ids:
            continue
        seen_ids.add(ag_id)

        text = node.get_text(" ", strip=True)
        title = anchor.get_text(" ", strip=True) or text[:200]
        repo_match = re.search(r"(?:held at|repository)[:\s]+([^.;]{4,120})", text, re.I)
        repository = repo_match.group(1).strip() if repo_match else None
        if not repository:
            # Heuristic: line after title often holds the institution name.
            parts = [p.strip() for p in text.split(title) if p.strip()]
            repository = parts[0][:120] if parts else None

        dm = _DATE_RANGE_RE.search(text)
        date_range = f"{dm.group(1)}-{dm.group(2)}" if dm else None
        om = _OCLC_RE.search(text)
        oclc = om.group(1) if om else None

        has_digitized = bool(
            node.find("a", string=re.compile(r"view online|digital|digitized", re.I))
            or node.find(class_=re.compile(r"digital", re.I))
        )
        parsed.append(
            {
                "title": title,
                "repository": repository,
                "date_range": date_range,
                "oclc": oclc,
                "archival_id": ag_id,
                "finding_aid_url": href,
                "has_digitized": has_digitized,
                "raw_text": text[:1500],
            }
        )
    return parsed


class ArchiveGridConnector(BaseConnector):
    name = "archivegrid"
    rate_per_second = RATE
    hosts = ("researchworks.oclc.org",)

    def __init__(self, ctx, *, enforce_robots: bool = True):
        super().__init__(ctx)
        self.enforce_robots = enforce_robots
        self.host_blocked = False

    def robots_allow(self) -> bool:
        if not self.enforce_robots:
            return True
        if self.client.robots is None:
            return True
        try:
            return self.client.robots.can_fetch(BASE_URL)
        except Exception:  # noqa: BLE001 - unreadable robots => treat as blocked here
            return False

    def search_subject(self, subject: Subject) -> Iterator[Record]:
        search_url = build_search_url(subject)

        if self.host_blocked:
            return

        if not self.robots_allow():
            self.record_diagnostic(
                target_url=search_url,
                issue_type="robots_disallowed",
                detail="robots.txt disallows ArchiveGrid queries; queued for manual review. "
                       f"Open manually: {search_url}",
                subject_id=subject.subject_id,
            )
            self.host_blocked = True
            return

        try:
            resp = self.client.get(BASE_URL, params={"q": _query_terms(subject),
                                                     "searchType": "advanced"},
                                   use_cache=True)
        except PermissionError as exc:
            self.record_diagnostic(
                target_url=search_url, issue_type="robots_disallowed",
                detail=f"client refused by robots policy: {exc}; manual lead: {search_url}",
                subject_id=subject.subject_id,
            )
            self.host_blocked = True
            return
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(
                target_url=search_url, issue_type="sitemap_unreachable",
                detail=f"network error: {exc}", subject_id=subject.subject_id,
            )
            return

        if resp.status_code in (401, 403):
            self.record_diagnostic(
                target_url=search_url, issue_type="manual_review_required",
                http_status=resp.status_code,
                detail=f"HTTP {resp.status_code} (JS challenge / bot block). Manual lead: "
                       f"{search_url}",
                subject_id=subject.subject_id,
            )
            self.host_blocked = True
            return
        if resp.status_code >= 400:
            self.record_diagnostic(
                target_url=search_url, issue_type="parse_changed",
                http_status=resp.status_code,
                detail=f"unexpected HTTP {resp.status_code}; manual lead: {search_url}",
                subject_id=subject.subject_id,
            )
            return

        body = resp.text or ""
        if _looks_like_js_challenge(body):
            self.record_diagnostic(
                target_url=search_url, issue_type="manual_review_required",
                http_status=resp.status_code,
                detail="JavaScript challenge page returned instead of results; "
                       f"manual lead: {search_url}",
                subject_id=subject.subject_id,
            )
            self.host_blocked = True
            return

        try:
            results = parse_result_html(body)
        except ValueError as exc:
            self.record_diagnostic(
                target_url=search_url, issue_type="parse_changed",
                http_status=resp.status_code,
                detail=f"{exc}; page structure may have changed. Manual lead: {search_url}",
                subject_id=subject.subject_id,
            )
            return

        for item in results:
            rec = self.build_record(subject, item)
            if rec is not None:
                self.stats["yielded"] += 1
                yield rec

    # -------------------------------------------------------------- mapping
    def build_record(self, subject: Subject, item: dict) -> Record | None:
        title = (item.get("title") or "").strip()
        if not title:
            return None
        verdict = self.evaluate(subject, creator=item.get("repository"), title=title,
                                extra_text=item.get("raw_text"))
        if not verdict.matched:
            return None

        notes = list(verdict.notes)
        flag = false_correspondence_reason(title, subject)
        if flag:
            notes.append(f"excluded from Correspondence collection by rule: {flag}")

        has_digitized = bool(item.get("has_digitized"))
        access = AccessType.FREE_MANUSCRIPT_IMAGES if has_digitized \
            else AccessType.ONSITE_ARCHIVE_ACCESS
        if not has_digitized:
            notes.append("no confirmed digitized content link: defaulted to onsite archive access")
        else:
            notes.append("explicit digitized-content link found on result card")

        ag_id = str(item.get("archival_id"))
        oclc = item.get("oclc")
        permanent = f"archivegrid:{ag_id}" + (f"|oclc:{oclc}" if oclc else "")

        return Record(
            record_id=make_record_id(subject.subject_id, self.name, permanent),
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=None,
            item_title=title,
            item_type=ItemType.ARCHIVAL_CORRESPONDENCE,
            subtype="union catalogue record",
            original_date=None,
            publication_date=None,
            date_range_covered=item.get("date_range"),
            editor_interviewer_moderator=None,
            publisher_venue_repository=item.get("repository"),
            collection_or_series="ArchiveGrid union catalogue",
            repository_id_or_call_no=(f"OCoLC{oclc}" if oclc else f"AG{ag_id}"),
            language="eng",
            original_medium="manuscript",
            current_format="finding aid" if not has_digitized else "digitized surrogate",
            transcript_status=TranscriptStatus.CATALOGUE_RECORD_ONLY,
            completeness=Completeness.UNKNOWN,
            direction_of_correspondence="Both",
            recipient_or_audience_type=None,
            major_topics=None,
            stylistic_scores=None,
            access_type=access,
            access_restrictions=None if has_digitized else
            "Onsite consultation only; finding aid does not imply digitized full text",
            rights_status=None,
            stable_url=item.get("finding_aid_url"),
            backup_url=f"https://www.worldcat.org/oclc/{oclc}" if oclc else None,
            final_url=None,
            isbn_list=None,
            oclc_list=[oclc] if oclc else None,
            permanent_id=permanent,
            http_status=None,
            content_type=None,
            verification_source=self.name,
            verification_date=None,
            notes="; ".join(notes) if notes else None,
            confidence_level=ConfidenceLevel.LOW if not has_digitized else ConfidenceLevel.MODERATE,
            raw_payload=item,
        )


def _query_terms(subject: Subject) -> str:
    names = [subject.canonical_name.split("(")[0].strip(), *subject.variants]
    return " OR ".join(f'"{n}"' for n in dict.fromkeys(x for x in names if x))


def _looks_like_js_challenge(html: str) -> bool:
    head = html[:4000].lower()
    markers = ("enable javascript", "js-challenge", "cf-browser-verification",
               "captcha", "request unsuccessful", "access denied")
    return any(m in head for m in markers)


__all__ = ["ArchiveGridConnector", "build_search_url", "parse_result_html", "BASE_URL"]
