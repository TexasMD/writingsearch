"""Dynamic robots.txt -> XML/gz sitemap discovery for The Paris Review and C-SPAN.

Flow per host:
1. ``GET /robots.txt`` (bypassing the robots gate itself) and collect every ``Sitemap:`` line.
2. Fetch each listed sitemap; support nested ``<sitemapindex>``, flat ``<urlset>`` and
   ``.xml.gz`` via streaming ``lxml.etree.iterparse``.
3. On 403/404/invalid XML record ``source_diagnostics(sitemap_unreachable)`` and continue —
   never crash the run (C-SPAN's ``c-spanSiteMap.xml`` is a known offender).
4. Filter discovered URLs against subject slugs/variants + host-specific path patterns,
   canonicalize (tracking params stripped, preview host normalized) and dedupe before insert.
"""

from __future__ import annotations

import io
import re
import zlib
from pathlib import PurePosixPath
from typing import Any, Iterator
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

from lxml import etree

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
from ..http_client import canonicalize_url, decompress_if_gzip
from .base import BaseConnector

TARGETS: dict[str, dict[str, Any]] = {
    "theparisreview": {
        "origin": "https://www.theparisreview.org",
        "path_markers": ("/interviews/", "/daily/", "/reviews/", "/articles/"),
        "item_type_map": {
            "/interviews/": ItemType.INTERVIEW,
            "/daily/": ItemType.DISCUSSION,
            "/reviews/": ItemType.OTHER,
            "/articles/": ItemType.OTHER,
        },
        "connector_name": "sitemap_paris_review",
    },
    "cspan": {
        "origin": "https://www.c-span.org",
        "path_markers": ("/video/", "/person/", "/series/", "/events/"),
        "item_type_map": {
            "/video/": ItemType.TELEVISION_PROGRAM,
            "/person/": ItemType.TELEVISION_PROGRAM,
            "/series/": ItemType.TELEVISION_PROGRAM,
            "/events/": ItemType.PANEL,
        },
        "connector_name": "sitemap_cspan",
    },
}

_SITEMAP_LINE_RE = re.compile(r"^\s*sitemap\s*:\s*(\S+)", re.IGNORECASE | re.MULTILINE)
_XML_NS_RE = re.compile(r"^\{.*\}")


def parse_sitemap_directives(robots_text: str) -> list[str]:
    return _SITEMAP_LINE_RE.findall(robots_text or [])


def _strip_ns(tag: str) -> str:
    return _XML_NS_RE.sub("", tag)


def iter_sitemap_urls(content: bytes, url: str) -> tuple[list[str], list[str]]:
    """Stream-parse a sitemap payload. Returns ``(urlset_locs, child_sitemap_locs)``."""
    data = decompress_if_gzip(content, hint_url=url)
    urls: list[str] = []
    children: list[str] = []
    if not data.strip():
        raise ValueError("empty sitemap body")
    try:
        context = etree.iterparse(io.BytesIO(data), events=("end",), tag=("*loc", "loc"))
    except etree.XMLSyntaxError as exc:
        raise ValueError(f"invalid XML: {exc}") from exc
    try:
        for _, elem in context:
            text = (elem.text or "").strip()
            if not text:
                elem.clear()
                continue
            parent_tag = _strip_ns(elem.getparent().tag) if elem.getparent() is not None else ""
            if parent_tag == "sitemap":
                children.append(text)
            else:
                urls.append(text)
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
    except etree.XMLSyntaxError as exc:
        # Fall back to a strict one-shot parse for small malformed-but-recoverable docs.
        try:
            root = etree.fromstring(data)
        except etree.XMLSyntaxError as inner:
            raise ValueError(f"invalid XML: {inner}") from inner
        for loc in root.iter():
            if _strip_ns(loc.tag) == "loc" and (loc.text or "").strip():
                target = children if (
                    loc.getparent() is not None and _strip_ns(loc.getparent().tag) == "sitemap"
                ) else urls
                target.append(loc.text.strip())
    return urls, children


def matches_subject(url: str, subject: Subject) -> bool:
    """Does this URL plausibly concern ``subject``? Match on slug or any name variant."""
    p = urlsplit(url)
    blob = f"{p.path} {p.query}".lower().replace("-", " ").replace("_", " ")
    slug_tokens = subject.subject_id.replace(".", " ").split()
    if all(tok in blob for tok in slug_tokens):
        return True
    from ..disambiguate import normalize

    nblob = normalize(blob)
    for variant in [subject.canonical_name, *subject.variants]:
        core = re.sub(r"\(.*?\)", "", normalize(variant)).strip()
        parts = core.split()
        if len(parts) >= 2 and all(pt in nblob for pt in parts):
            return True
        if len(parts) == 1 and len(parts[0]) > 5 and parts[0] in nblob:
            return True
    return False


class SitemapConnector(BaseConnector):
    name = "sitemaps"
    rate_per_second = 1.0
    hosts = ("www.theparisreview.org", "www.c-span.org")

    def __init__(self, ctx, *, targets: dict[str, dict[str, Any]] | None = None):
        super().__init__(ctx)
        self.targets = targets or TARGETS
        self.max_child_sitemaps = 12
        self.max_urls_per_sitemap = 5000

    # ------------------------------------------------------------- discovery
    def discover_sitemaps(self, origin: str, connector_label: str) -> list[str]:
        robots_url = urljoin(origin, "/robots.txt")
        try:
            resp = self.client.get(robots_url, allow_robots=True, use_cache=True)
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(target_url=robots_url, issue_type="sitemap_unreachable",
                                   detail=f"robots.txt fetch failed: {exc}")
            return []
        if resp.status_code >= 400:
            self.record_diagnostic(target_url=robots_url, issue_type="sitemap_unreachable",
                                   http_status=resp.status_code,
                                   detail=f"robots.txt HTTP {resp.status_code}")
            # Fall back to conventional locations so a broken robots.txt doesn't blind us.
            return [urljoin(origin, p) for p in ("/sitemap.xml", "/sitemap_index.xml")]
        sitemaps = parse_sitemap_directives(resp.text)
        if not sitemaps:
            self.record_diagnostic(target_url=robots_url, issue_type="parse_changed",
                                   detail="robots.txt contained no Sitemap: directives")
            return [urljoin(origin, p) for p in ("/sitemap.xml",)]
        return sitemaps

    def crawl_host(self, key: str, subject: Subject) -> Iterator[tuple[str, str]]:
        """Yield ``(canonical_url, path_marker)`` pairs relevant to ``subject`` for one host."""
        cfg = self.targets[key]
        origin: str = cfg["origin"]
        label: str = cfg["connector_name"]
        seen: set[str] = set()

        queue = self.discover_sitemaps(origin, label)
        processed = 0
        while queue and processed < self.max_child_sitemaps:
            sm_url = queue.pop(0)
            processed += 1
            try:
                resp = self.client.get(sm_url, allow_robots=False, use_cache=True)
            except PermissionError:
                self.record_diagnostic(target_url=sm_url, issue_type="robots_disallowed",
                                       detail="sitemap disallowed by robots.txt",
                                       subject_id=subject.subject_id)
                continue
            except Exception as exc:  # noqa: BLE001
                self.record_diagnostic(target_url=sm_url, issue_type="sitemap_unreachable",
                                       detail=f"network error: {exc}",
                                       subject_id=subject.subject_id)
                continue
            if resp.status_code >= 400:
                self.record_diagnostic(
                    target_url=sm_url, issue_type="sitemap_unreachable",
                    http_status=resp.status_code,
                    detail=f"sitemap HTTP {resp.status_code} (e.g. C-SPAN c-spanSiteMap.xml 403); "
                           "continuing without it",
                    subject_id=subject.subject_id,
                )
                continue
            try:
                urls, children = iter_sitemap_urls(resp.content, sm_url)
            except ValueError as exc:
                self.record_diagnostic(target_url=sm_url, issue_type="sitemap_unreachable",
                                       http_status=resp.status_code,
                                       detail=f"unparseable sitemap: {exc}",
                                       subject_id=subject.subject_id)
                continue
            for child in children[: self.max_child_sitemaps - processed]:
                queue.append(urljoin(origin, child))
            for raw in urls[: self.max_urls_per_sitemap]:
                canon = canonicalize_url(raw)
                if not canon or canon in seen:
                    continue
                marker = next((m for m in cfg["path_markers"] if m in canon.lower()), None)
                if marker is None:
                    continue
                if not matches_subject(canon, subject):
                    continue
                seen.add(canon)
                yield canon, marker

    # ------------------------------------------------------------ ingestion
    def search_subject(self, subject: Subject) -> Iterator[Record]:
        for key in self.targets:
            for canon_url, marker in self.crawl_host(key, subject):
                rec = self.build_record(subject, canon_url, marker, key)
                if rec is not None:
                    self.stats["yielded"] += 1
                    yield rec

    def build_record(self, subject: Subject, url: str, marker: str, host_key: str) -> Record | None:
        cfg = self.targets[host_key]
        item_type = cfg["item_type_map"].get(marker, ItemType.OTHER)
        slug = PurePosixPath(urlsplit(url).path).stem or url
        title = re.sub(r"[-_]+", " ", slug).strip().title() or url
        if not title or title.isdigit():
            # C-SPAN uses numeric ids in query strings; derive a readable fallback title.
            tail = urlsplit(url).query or slug
            title = f"{subject.canonical_name} — {re.sub(r'[-_]+', ' ', tail).strip()} broadcast".strip()

        notes = [f"discovered via {cfg['origin']} sitemap path marker {marker!r}",
                 "URL canonicalized: tracking parameters removed"]
        verdict = self.evaluate(subject, creator=None, title=title, extra_text=url)
        # Sitemap hits are weak evidence: require at least a name match somewhere in the URL.
        if not matches_subject(url, subject):
            return None
        if verdict.forced_item_type and item_type is ItemType.OTHER:
            item_type = verdict.forced_item_type

        return Record(
            record_id=make_record_id(subject.subject_id, cfg["connector_name"], url),
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=None,
            item_title=title,
            item_type=item_type,
            subtype="web page",
            original_date=None,
            publication_date=None,
            date_range_covered=None,
            editor_interviewer_moderator=None,
            publisher_venue_repository=cfg["origin"],
            collection_or_series=None,
            repository_id_or_call_no=None,
            language="eng",
            original_medium="web",
            current_format="html",
            transcript_status=TranscriptStatus.UNKNOWN,
            completeness=Completeness.UNKNOWN,
            direction_of_correspondence=None,
            recipient_or_audience_type=None,
            major_topics=[subject.canonical_name],
            stylistic_scores=None,
            access_type=AccessType.FREE_FULL_TEXT if host_key == "theparisreview"
            else AccessType.FREE_VIDEO,
            access_restrictions=None,
            rights_status=None,
            stable_url=url,
            backup_url=None,
            final_url=None,
            isbn_list=None,
            oclc_list=None,
            permanent_id=f"sitemap:{canonicalize_url(url)}",
            http_status=None,
            content_type=None,
            verification_source=cfg["connector_name"],
            verification_date=None,
            notes="; ".join(notes),
            confidence_level=ConfidenceLevel.LOW,
            raw_payload={"url": url, "marker": marker, "host": cfg["origin"]},
        )


__all__ = ["SitemapConnector", "parse_sitemap_directives", "iter_sitemap_urls",
           "matches_subject", "TARGETS"]
