"""Live HTTP URL verifier.

* Verifies ``config/seed_urls.yaml`` entries and any ``records`` rows whose
  ``verification_date`` is NULL or older than ``max_age_days``.
* Sends ``HEAD`` first; falls back to a streaming ``GET`` (max 64 KB read) on
  405/403/501 to capture final status, redirect target, ``<title>`` and lightweight
  paywall/login heuristics — without storing copyrighted body text.
* Updates ``http_status``, ``final_url``, ``content_type``, ``verification_date``
  (UTC ISO-8601), ``confidence_level`` and appends an append-only ``verification_log`` row.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from .db import Database
from .http_client import ResilientClient, canonicalize_url
from .models import (
    ConfidenceLevel,
    SeedUrl,
    SeedsFile,
    UrlCheckResult,
    VerificationLogEntry,
    utc_now_iso,
)

HEAD_FALLBACK_STATUSES = frozenset({405, 403, 501})
MAX_STREAM_BYTES = 64 * 1024

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)

#: Lightweight access-restriction heuristics (phrase -> label). Never stores page bodies.
PAYWALL_HINTS: tuple[tuple[str, str], ...] = (
    ("subscribe to continue", "subscription paywall"),
    ("subscription required", "subscription paywall"),
    ("sign in to borrow", "controlled digital lending login"),
    ("borrow this book", "controlled digital lending login"),
    ("institutional login", "institutional access gate"),
    ("sign in with your library", "institutional access gate"),
    ("buy this item", "commercial purchase"),
    ("add to cart", "commercial purchase"),
    ("request access", "permission required"),
    ("access restricted", "access-restricted item"),
    ("this item is restricted", "access-restricted item"),
    ("registration required", "free with registration"),
    ("create a free account", "free with registration"),
)


def extract_paywall_hint(html_head: str) -> str | None:
    blob = (html_head or "").lower()
    for needle, label in PAYWALL_HINTS:
        if needle in blob:
            return label
    return None


def extract_title(html_head: str) -> str | None:
    m = _TITLE_RE.search(html_head or "")
    if not m:
        return None
    title = re.sub(r"\s+", " ", m.group(1)).strip()
    return title[:300] if title else None


def load_seeds(path: str | Path) -> list[SeedUrl]:
    p = Path(path)
    if not p.exists():
        return []
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return SeedsFile.model_validate(raw).seeds


class UrlVerifier:
    def __init__(self, client: ResilientClient, db: Database):
        self.client = client
        self.db = db
        self.results: list[UrlCheckResult] = []

    # ------------------------------------------------------------- one URL
    def check(self, url: str) -> UrlCheckResult:
        canon = canonicalize_url(url)
        result = UrlCheckResult(url=canon, method="HEAD", http_status=None,
                                final_url=None, content_type=None)
        method_used = "HEAD"
        try:
            resp = self.client.head(canon)
            status = resp.status_code
            if status in HEAD_FALLBACK_STATUSES or status >= 500:
                # Many sites reject HEAD; confirm with a bounded streaming GET.
                method_used = "GET"
                resp = self.client.get(canon, stream=True, max_stream_bytes=MAX_STREAM_BYTES)
                status = resp.status_code
            result.method = method_used
            result.http_status = status
            result.final_url = str(resp.url) if resp.url else canon
            result.content_type = resp.headers.get("content-type")
            if method_used == "GET":
                head_text = resp.text[:MAX_STREAM_BYTES]
                result.page_title = extract_title(head_text)
                result.paywall_hint = extract_paywall_hint(head_text)
        except Exception as exc:  # noqa: BLE001 - verification must never crash the run
            result.method = method_used
            result.error_message = f"{type(exc).__name__}: {exc}"
        result.verified_at = utc_now_iso()
        self.results.append(result)
        return result

    # ------------------------------------------------------------ records
    @staticmethod
    def confidence_for(status: int | None, paywall_hint: str | None) -> str:
        if status is None:
            return ConfidenceLevel.LOW.value
        if 200 <= status < 400:
            return ConfidenceLevel.HIGH.value if not paywall_hint else ConfidenceLevel.MODERATE.value
        if status in (401, 403):
            return ConfidenceLevel.MODERATE.value  # live but gated
        return ConfidenceLevel.LOW.value

    def verify_record(self, record: dict[str, Any]) -> UrlCheckResult | None:
        target = record.get("stable_url")
        if not target:
            return None
        res = self.check(target)
        self.db.update_record_verification(
            record["record_id"],
            http_status=res.http_status,
            final_url=res.final_url,
            content_type=res.content_type,
            verified_at=res.verified_at,
            confidence_level=self.confidence_for(res.http_status, res.paywall_hint),
        )
        self.db.log_verification(
            VerificationLogEntry(
                record_id=record["record_id"],
                checked_url=res.url,
                http_status=res.http_status,
                final_url=res.final_url,
                error_message=res.error_message or res.paywall_hint,
                checked_at=res.verified_at,
            )
        )
        return res

    def verify_pending_records(self, max_age_days: int | None = None) -> list[UrlCheckResult]:
        out: list[UrlCheckResult] = []
        for rec in self.db.find_records_needing_verification(max_age_days):
            res = self.verify_record(rec)
            if res is not None:
                out.append(res)
        return out

    # -------------------------------------------------------------- seeds
    def verify_seeds(self, seeds: Sequence[SeedUrl]) -> list[UrlCheckResult]:
        """Verify seed URLs. If a seed matches an existing record's stable_url, update it."""
        out: list[UrlCheckResult] = []
        for seed in seeds:
            res = self.check(seed.url)
            match = self.db.conn.execute(
                "SELECT record_id FROM records WHERE stable_url = ? OR backup_url = ?",
                (canonicalize_url(seed.url), canonicalize_url(seed.url)),
            ).fetchone()
            if match:
                self.db.update_record_verification(
                    match["record_id"],
                    http_status=res.http_status,
                    final_url=res.final_url,
                    content_type=res.content_type,
                    verified_at=res.verified_at,
                    confidence_level=self.confidence_for(res.http_status, res.paywall_hint),
                )
                self.db.log_verification(
                    VerificationLogEntry(
                        record_id=match["record_id"],
                        checked_url=res.url,
                        http_status=res.http_status,
                        final_url=res.final_url,
                        error_message=res.error_message or res.paywall_hint,
                        checked_at=res.verified_at,
                    )
                )
            else:
                # Still keep a durable audit trail for seeds that aren't records yet.
                self._log_seed_only(res, seed)
            out.append(res)
        return out

    def _log_seed_only(self, res: UrlCheckResult, seed: SeedUrl) -> None:
        from .models import IssueType, SourceDiagnostic

        if res.http_status is None or res.http_status >= 400:
            self.db.add_diagnostic(
                SourceDiagnostic(
                    connector="verifier",
                    subject_id=seed.subject_id,
                    target_url=res.url,
                    http_status=res.http_status,
                    issue_type=(IssueType.MANUAL_REVIEW_REQUIRED
                                if res.http_status and res.http_status >= 400
                                else IssueType.SITEMAP_UNREACHABLE),
                    detail=f"seed {seed.seed_id}: {res.error_message or ('HTTP ' + str(res.http_status))}",
                )
            )


def verify_all(
    client: ResilientClient,
    db: Database,
    *,
    include_seeds: bool = False,
    seeds_path: str | Path | None = None,
    max_age_days: int | None = None,
) -> list[UrlCheckResult]:
    verifier = UrlVerifier(client, db)
    results: list[UrlCheckResult] = []
    if include_seeds and seeds_path:
        results.extend(verifier.verify_seeds(load_seeds(seeds_path)))
    results.extend(verifier.verify_pending_records(max_age_days=max_age_days))
    return results


__all__ = ["UrlVerifier", "verify_all", "load_seeds", "extract_paywall_hint",
           "extract_title", "PAYWALL_HINTS", "HEAD_FALLBACK_STATUSES"]
