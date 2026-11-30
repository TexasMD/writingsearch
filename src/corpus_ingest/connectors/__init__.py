"""Connector registry used by the CLI."""

from __future__ import annotations

from .archivegrid import ArchiveGridConnector
from .base import BaseConnector, ConnectorAbort, ConnectorContext
from .internet_archive import InternetArchiveConnector
from .loc import LoCConnector
from .open_library import OpenLibraryConnector
from .sitemaps import SitemapConnector
from .youtube_captions import YouTubeCaptionsConnector

REGISTRY: dict[str, type[BaseConnector]] = {
    "open_library": OpenLibraryConnector,
    "internet_archive": InternetArchiveConnector,
    "loc": LoCConnector,
    "archivegrid": ArchiveGridConnector,
    "sitemaps": SitemapConnector,
    "youtube_captions": YouTubeCaptionsConnector,
}

INGEST_DEFAULT_SOURCES = ("open_library", "internet_archive", "loc", "archivegrid", "sitemaps")


def resolve_sources(csv: str | None) -> list[str]:
    if not csv:
        return list(INGEST_DEFAULT_SOURCES)
    names = [s.strip() for s in csv.split(",") if s.strip()]
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise ValueError(
            f"unknown source(s): {', '.join(unknown)}; valid: {', '.join(sorted(REGISTRY))}"
        )
    return names


__all__ = [
    "REGISTRY",
    "INGEST_DEFAULT_SOURCES",
    "resolve_sources",
    "BaseConnector",
    "ConnectorContext",
    "ConnectorAbort",
    "OpenLibraryConnector",
    "InternetArchiveConnector",
    "LoCConnector",
    "ArchiveGridConnector",
    "SitemapConnector",
    "YouTubeCaptionsConnector",
]
