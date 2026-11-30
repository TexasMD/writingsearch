"""Library of Congress connector (``loc.gov`` JSON API).

STRICT pacing: <= 15 req/min, enforced with a 4.0s minimum inter-request interval per request
(safely below LoC's published 20 req/min / 1-hour-block ceiling). Detects HTTP 429 and
CAPTCHA-style HTML responses; on trigger logs to ``source_diagnostics`` and aborts the
connector cleanly instead of hammering the endpoint.

Distinguishes digitized online items (``online_format`` present) from finding aids
(``indexing_``/``partOf`` only): finding aids are NEVER marked as digitized full text.
"""

from __future__ import annotations

import time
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
from ..disambiguate import false_correspondence_reason
from .base import BaseConnector, ConnectorAbort

BASE = "https://www.loc.gov"
MIN_INTERVAL_SECONDS = 4.0     # 15 req/min hard ceiling
REQUESTS_PER_PAGE = 50


class LocRateGuard:
    """Enforces a minimum wall-clock interval between successive LoC requests."""

    def __init__(self, min_interval: float = MIN_INTERVAL_SECONDS,
                 sleep: Any = time.sleep, clock: Any = time.monotonic):
        self.min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None:
            elapsed = now - self._last
            if elapsed < self.min_interval:
                self._sleep(self.min_interval - elapsed)
        self._last = self._clock()


def looks_like_captcha(content_type: str, body_head: str) -> bool:
    ct = (content_type or "").lower()
    head = (body_head or "")[:4096].lower()
    if "json" in ct:
        return False
    markers = ("captcha", "are you a robot", "access denied", "unusual traffic",
               "blocked your ip")
    return "text/html" in ct and any(m in head for m in markers)


class LoCConnector(BaseConnector):
    name = "loc"
    rate_per_second = 1.0 / MIN_INTERVAL_SECONDS
    hosts = ("www.loc.gov",)

    def __init__(self, ctx, *, guard: LocRateGuard | None = None):
        super().__init__(ctx)
        self.guard = guard or LocRateGuard()
        self.aborted = False

    # ------------------------------------------------------------ transport
    def _fetch_page(self, url: str) -> dict[str, Any] | None:
        if self.aborted:
            return None
        self.guard.wait()
        try:
            resp = self.client.get(
                url, params={"fo": "json", "at": "results,pagination", "c": REQUESTS_PER_PAGE,
                             "sp": "1"},
                use_cache=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(target_url=url, issue_type="sitemap_unreachable",
                                   detail=f"network error: {exc}")
            self.aborted = True
            return None

        if resp.status_code == 429:
            self.record_diagnostic(target_url=url, issue_type="rate_limited",
                                   http_status=429,
                                   detail="LoC returned HTTP 429; aborting connector to respect "
                                          "20 req/min 1-hour block limit")
            self.aborted = True
            raise ConnectorAbort("LoC HTTP 429 — clean abort")

        if looks_like_captcha(resp.headers.get("content-type", ""), resp.text[:4096]):
            self.record_diagnostic(target_url=url, issue_type="captcha",
                                   http_status=resp.status_code,
                                   detail="LoC served HTML/CAPTCHA instead of JSON; aborting")
            self.aborted = True
            raise ConnectorAbort("LoC CAPTCHA challenge — clean abort")

        if resp.status_code >= 400:
            self.record_diagnostic(target_url=url, issue_type="parse_changed",
                                   http_status=resp.status_code,
                                   detail=f"LoC HTTP {resp.status_code}")
            return None
        try:
            return resp.json()
        except ValueError:
            self.record_diagnostic(target_url=url, issue_type="parse_changed",
                                   http_status=resp.status_code,
                                   detail="non-JSON payload from loc.gov")
            return None

    # -------------------------------------------------------------- search
    def _search_urls(self, subject: Subject) -> list[str]:
        names = [subject.canonical_name.split("(")[0].strip(), *subject.variants]
        urls: list[str] = []
        seen_q: set[str] = set()
        for name in dict.fromkeys(n for n in names if n):
            for family in ("papers correspondence", "papers letters", "interview",
                           "speeches", "manuscript"):
                q = f"{name} {family}"
                if q in seen_q:
                    continue
                seen_q.add(q)
                urls.append(f"{BASE}/search/")
        # We keep one URL per distinct query but pass q via params at call-time; store queries.
        self._queries = list(seen_q)[: max(1, self.ctx.max_pages * 3)]
        return [BASE + "/search/"] * len(self._queries)

    def search_subject(self, subject: Subject) -> Iterator[Record]:
        self._search_urls(subject)
        seen_ids: set[str] = set()
        for query in getattr(self, "_queries", []):
            url = f"{BASE}/search/"
            payload = self._fetch_page_with_q(url, query)
            if payload is None:
                continue
            results = payload.get("results") or []
            pagination = payload.get("pagination") or {}
            for item in results:
                rec = self.build_record(subject, item, query)
                if rec is None or rec.permanent_id in seen_ids:
                    continue
                seen_ids.add(rec.permanent_id or rec.record_id)
                self.stats["yielded"] += 1
                yield rec
            next_page = (pagination.get("next_page") or {})
            next_url = next_page.get("url") if isinstance(next_page, dict) else None
            pages_done = 1
            while next_url and pages_done < self.ctx.max_pages and not self.aborted:
                payload = self._fetch_page_raw(next_url)
                if payload is None:
                    break
                for item in payload.get("results") or []:
                    rec = self.build_record(subject, item, query)
                    if rec is None or rec.permanent_id in seen_ids:
                        continue
                    seen_ids.add(rec.permanent_id or rec.record_id)
                    self.stats["yielded"] += 1
                    yield rec
                pg = (payload.get("pagination") or {}).get("next_page") or {}
                next_url = pg.get("url") if isinstance(pg, dict) else None
                pages_done += 1

    def _fetch_page_with_q(self, url: str, query: str) -> dict[str, Any] | None:
        if self.aborted:
            return None
        self.guard.wait()
        try:
            resp = self.client.get(
                url,
                params={"fo": "json", "at": "results,pagination", "c": REQUESTS_PER_PAGE,
                        "sp": "1", "q": query},
                use_cache=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(target_url=url, issue_type="sitemap_unreachable",
                                   detail=f"network error: {exc}")
            self.aborted = True
            return None
        return self._handle(resp, url)

    def _fetch_page_raw(self, url: str) -> dict[str, Any] | None:
        if self.aborted:
            return None
        self.guard.wait()
        try:
            sep = "&" if "?" in url else "?"
            resp = self.client.get(f"{url}{sep}fo=json&c={REQUESTS_PER_PAGE}", use_cache=True)
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(target_url=url, issue_type="sitemap_unreachable",
                                   detail=f"network error: {exc}")
            self.aborted = True
            return None
        return self._handle(resp, url)

    def _handle(self, resp, url: str) -> dict[str, Any] | None:
        if resp.status_code == 429:
            self.record_diagnostic(
                target_url=url, issue_type="rate_limited", http_status=429,
                detail="LoC HTTP 429; aborting connector to stay under 20 req/min block limit",
            )
            self.aborted = True
            raise ConnectorAbort("LoC HTTP 429 — clean abort")
        if looks_like_captcha(resp.headers.get("content-type", ""), resp.text[:4096]):
            self.record_diagnostic(
                target_url=url, issue_type="captcha", http_status=resp.status_code,
                detail="LoC served HTML/CAPTCHA instead of JSON; aborting",
            )
            self.aborted = True
            raise ConnectorAbort("LoC CAPTCHA challenge — clean abort")
        if resp.status_code >= 400:
            self.record_diagnostic(target_url=url, issue_type="parse_changed",
                                   http_status=resp.status_code,
                                   detail=f"LoC HTTP {resp.status_code}")
            return None
        try:
            return resp.json()
        except ValueError:
            self.record_diagnostic(target_url=url, issue_type="parse_changed",
                                   http_status=resp.status_code, detail="non-JSON payload")
            return None

    # ------------------------------------------------------------- mapping
    def build_record(self, subject: Subject, item: dict[str, Any],
                     query: str) -> Record | None:
        title = (item.get("title") or "").strip()
        if not title:
            return None
        creator_blob = "; ".join(
            str(c.get("name")) if isinstance(c, dict) else str(c)
            for c in (item.get("contributor") or item.get("creator") or [])
        )
        verdict = self.evaluate(subject, creator=creator_blob, title=title,
                                extra_text=str(item.get("description") or ""))
        if not verdict.matched:
            return None

        online_formats = item.get("online_format") or []
        digital_content = bool(online_formats)
        is_finding_aid = (not digital_content) and any(
            marker in str(item.get("type") or "").lower() + title.lower() + query.lower()
            for marker in ("finding aid", "guide to", "papers", "collection")
        )
        item_type = verdict.forced_item_type or ItemType.OTHER
        notes = list(verdict.notes)
        flag = false_correspondence_reason(title, subject)
        if flag:
            notes.append(f"excluded from Correspondence collection by rule: {flag}")

        if digital_content:
            access = AccessType.FREE_MANUSCRIPT_IMAGES if "image" in str(online_formats).lower() \
                else AccessType.FREE_FULL_TEXT
            transcript = TranscriptStatus.MANUSCRIPT_FACSIMILE_ONLY if is_finding_aid or \
                "manuscript" in str(item).lower() else TranscriptStatus.UNKNOWN
            notes.append("digitized online item (online_format present)")
        else:
            # Finding aid / catalogue record — NEVER digitized full text.
            access = AccessType.ONSITE_ARCHIVE_ACCESS if is_finding_aid else AccessType.CATALOGUE_ONLY
            transcript = TranscriptStatus.CATALOGUE_RECORD_ONLY
            notes.append("finding aid / catalogue record only: no digitized content asserted")

        id_url = item.get("id") or item.get("url") or ""
        lccn = str(item.get("id_relevant_lccn") or "").strip() or None
        date = (item.get("date") or "").strip() or None
        item_date_range = None
        dates = item.get("dates") or []
        if dates:
            first = dates[0] if isinstance(dates[0], dict) else {"start_year": str(dates[0])}
            last = dates[-1] if isinstance(dates[-1], dict) else {"end_year": str(dates[-1])}
            sy = first.get("start_year") or first.get("year")
            ey = last.get("end_year") or last.get("year")
            if sy or ey:
                item_date_range = f"{sy or '?'}-{ey or '?'}"

        permanent = f"lccn:{lccn}" if lccn else (f"url:{id_url}" if id_url else
                                                f"title:{title.casefold()}")
        return Record(
            record_id=make_record_id(subject.subject_id, self.name, permanent),
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=None,
            item_title=title,
            item_type=item_type,
            subtype="finding aid" if is_finding_aid else ("digitized item" if digital_content
                                                          else "catalogue record"),
            original_date=item_date_range,
            publication_date=date,
            date_range_covered=item_date_range,
            editor_interviewer_moderator=None,
            publisher_venue_repository="Library of Congress",
            collection_or_series=(str((item.get("partOf") or [None])[0])
                                  if item.get("partOf") else None),
            repository_id_or_call_no=lccn,
            language=((item.get("language") or [{}])[0].get("code")
                      if isinstance((item.get("language") or [None])[0], dict) else "eng"),
            original_medium="manuscript" if is_finding_aid else "mixed",
            current_format="digital surrogate" if digital_content else "catalogue",
            transcript_status=self.guard_transcript_never_overclaim(item_type, transcript),
            completeness=Completeness.UNKNOWN,
            direction_of_correspondence=("Both" if item_type is ItemType.CORRESPONDENCE_COLLECTION
                                         else None),
            recipient_or_audience_type=None,
            major_topics=[str(t) for t in (item.get("subject") or [])][:10] or None,
            stylistic_scores=None,
            access_type=access,
            access_restrictions=None if digital_content else
            "Onsite consultation; finding aid does not imply digitized full text",
            rights_status=str(item.get("rights_advisory") or "") or None,
            stable_url=id_url or None,
            backup_url=None,
            final_url=None,
            isbn_list=None,
            oclc_list=[str(o) for o in (item.get("id_relevant_oclc") or [])] or None,
            permanent_id=permanent,
            http_status=None,
            content_type=None,
            verification_source=self.name,
            verification_date=None,
            notes="; ".join(notes) if notes else None,
            confidence_level=ConfidenceLevel.MODERATE,
            raw_payload=item,
        )


__all__ = ["LoCConnector", "LocRateGuard", "looks_like_captcha", "MIN_INTERVAL_SECONDS"]
