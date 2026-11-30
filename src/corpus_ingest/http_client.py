"""Shared httpx client: per-host token-bucket rate limiter, retries with exponential
backoff, robots.txt enforcement, on-disk response cache (ETag/Last-Modified aware),
and a deterministic URL canonicalizer.

No module-level network calls happen at import time; everything is lazy so tests can run
fully offline (respx mocks or injected ``transport=httpx.MockTransport``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
import threading
import urllib.robotparser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode, quote

import httpx

DEFAULT_USER_AGENT = "CorpusResearchBot/1.0 (mailto:researcher@example.com)"
DEFAULT_CONTACT_EMAIL = "researcher@example.com"

#: Query parameters that are pure tracking noise and must be stripped when canonicalizing.
TRACKING_PARAM_RE = re.compile(
    r"^(utm_[a-z0-9_]+|mc_cid|mc_eid|fbclid|gclid|dclid|msclkid|igshid|ref|irclickid|epik|trk_contact|trk_msg|trk_module|trk_sid)$",
    re.IGNORECASE,
)

#: Host rewrite table applied during canonicalization (preview/staging hosts -> www).
HOST_REWRITES: dict[str, str] = {
    "preview.theparisreview.org": "www.theparisreview.org",
    "www.preview.theparisreview.org": "www.theparisreview.org",
    "theparisreview.org": "www.theparisreview.org",
    "c-span.org": "www.c-span.org",
    "m.c-span.org": "www.c-span.org",
    "openlibrary.org": "openlibrary.org",  # keep bare OL host (canonical for /search.json)
}


# --------------------------------------------------------------------------- #
# URL canonicalization
# --------------------------------------------------------------------------- #
def _rebuild_query(raw_query: str) -> str:
    """Re-serialize a query string, dropping tracking params but preserving C-SPAN's
    valueless-query style (``/video/?401225-1/name``, ``/person/?normmacdonald``).

    Operates on raw ``&``-separated tokens so structural valueless tokens survive even when
    neighbouring tracked params are removed.
    """
    if not raw_query:
        return ""
    tokens = [t for t in raw_query.split("&") if t != ""]
    kept_tokens: list[str] = []
    dropped_any = False
    for token in tokens:
        key = token.split("=", 1)[0]
        if TRACKING_PARAM_RE.match(key.strip()):
            dropped_any = True
            continue
        kept_tokens.append(token)
    if not dropped_any:
        # Nothing removed: preserve original serialization exactly.
        return raw_query
    # Sort key=value pairs deterministically; keep valueless (structural) tokens in place first.
    valueless = [t for t in kept_tokens if "=" not in t]
    valued = sorted((t for t in kept_tokens if "=" in t), key=lambda t: t.lower())
    return "&".join(valueless + valued)


def canonicalize_url(url: str, *, strip_trailing_slash: bool = False) -> str:
    """Deterministically normalize a URL for dedup + verification.

    * lowercases scheme + host, drops default ports and fragments
    * strips tracking params (``utm_*``, ``mc_cid``, ``mc_eid``, ``fbclid``, ...)
    * normalizes preview hosts (``preview.theparisreview.org`` -> ``www.theparisreview.org``)
    * percent-encodes unsafe path characters consistently, preserves ``+`` in query values
    """
    if not url or not url.strip():
        return ""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = parts.hostname or ""
    host = host.lower().rstrip(".")
    port = parts.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = HOST_REWRITES.get(host, host)
    if port:
        netloc = f"{netloc}:{port}"

    path = parts.path or "/"
    # Normalize duplicate slashes but keep meaningful trailing slash semantics.
    path = re.sub(r"/{2,}", "/", path)
    path = quote(path, safe="/%:@&=+$,-_.!~*'()")
    if strip_trailing_slash and len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    pairs = _rebuild_query(parts.query)
    return urlunsplit((scheme, netloc, path, pairs, ""))


def url_host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def same_resource(a: str, b: str) -> bool:
    return canonicalize_url(a) == canonicalize_url(b)


# --------------------------------------------------------------------------- #
# Token bucket (per-host)
# --------------------------------------------------------------------------- #
class TokenBucket:
    """Simple thread-safe token bucket enforcing ``rate`` requests/second."""

    def __init__(self, rate_per_second: float, burst: int | None = None):
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be > 0")
        self.rate = float(rate_per_second)
        self.capacity = float(burst if burst is not None else max(1.0, rate_per_second))
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, timeout: float | None = None) -> float:
        """Block until a token is available; returns seconds waited."""
        deadline = None if timeout is None else time.monotonic() + timeout
        waited_total = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return waited_total
                need = (1.0 - self._tokens) / self.rate
            if deadline is not None and time.monotonic() + need > deadline:
                raise TimeoutError(f"rate limit wait exceeded {timeout}s")
            time.sleep(need)
            waited_total += need


# --------------------------------------------------------------------------- #
# Response cache (ETag / Last-Modified aware)
# --------------------------------------------------------------------------- #
@dataclass
class CachedResponse:
    status_code: int
    headers: dict[str, str]
    content: bytes
    etag: str | None = None
    last_modified: str | None = None


class ResponseCache:
    """Filesystem JSON+blob cache keyed by canonical URL; honors ETag revalidation."""

    def __init__(self, directory: str | Path | None):
        self.dir = Path(directory) if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(canonicalize_url(url).encode("utf-8")).hexdigest()[:32]

    def _paths(self, url: str) -> tuple[Path, Path]:
        assert self.dir is not None
        k = self._key(url)
        return self.dir / f"{k}.json", self.dir / f"{k}.bin"

    def get(self, url: str) -> CachedResponse | None:
        if self.dir is None:
            return None
        meta_p, body_p = self._paths(url)
        if not meta_p.exists() or not body_p.exists():
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            body = body_p.read_bytes()
            return CachedResponse(
                status_code=int(meta["status_code"]),
                headers=dict(meta.get("headers", {})),
                content=body,
                etag=meta.get("etag"),
                last_modified=meta.get("last_modified"),
            )
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            return None

    def put(self, url: str, resp: httpx.Response) -> None:
        if self.dir is None:
            return
        meta_p, body_p = self._paths(url)
        meta = {
            "url": canonicalize_url(url),
            "status_code": resp.status_code,
            "headers": {
                k: v
                for k, v in resp.headers.items()
                if k.lower() in ("content-type", "etag", "last-modified", "x-ratelimit-remaining")
            },
            "etag": resp.headers.get("etag"),
            "last_modified": resp.headers.get("last-modified"),
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        body_p.write_bytes(resp.content)


# --------------------------------------------------------------------------- #
# Robots policy
# --------------------------------------------------------------------------- #
class RobotsPolicy:
    """Per-host robots.txt parser with short negative caching for unreachable files."""

    def __init__(self, client: "ResilientClient", user_agent: str | None = None):
        self._client = client
        self._ua = user_agent or client.user_agent
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._disallow_all_hosts: set[str] = set()

    def fetch(self, base_url: str) -> str:
        p = urlsplit(base_url)
        return f"{p.scheme}://{p.netloc}/robots.txt"

    def _parser(self, base_url: str) -> urllib.robotparser.RobotFileParser | None:
        origin = self.fetch(base_url)
        if origin in self._parsers:
            return self._parsers[origin]
        rp: urllib.robotparser.RobotFileParser | None = None
        try:
            resp = self._client.get(origin, allow_robots=True)
            if resp.status_code < 400:
                text = resp.text
                rp = urllib.robotparser.RobotFileParser()
                rp.parse(text.splitlines())
            else:
                rp = None  # unreadable robots => permissive, but record it
        except Exception:
            rp = None
        self._parsers[origin] = rp
        return rp

    def can_fetch(self, url: str) -> bool:
        rp = self._parser(url)
        if rp is None:
            return True
        try:
            return rp.can_fetch(self._ua, url)
        except Exception:
            return True

    def note_blocked(self, host: str) -> None:
        self._disallow_all_hosts.add(host.lower())

    def is_globally_blocked(self, host: str) -> bool:
        return host.lower() in self._disallow_all_hosts


# --------------------------------------------------------------------------- #
# Resilient client
# --------------------------------------------------------------------------- #
class RateLimitHit(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ClientStats:
    requests: int = 0
    cache_hits: int = 0
    revalidations_304: int = 0
    retries: int = 0
    rate_limited: int = 0
    errors: int = 0


class ResilientClient:
    """httpx wrapper: per-host token buckets, retry/backoff, robots check, cache.

    Parameters
    ----------
    rates: mapping of hostname (or "*") -> requests per second.
    contact_email: appended to the User-Agent so operators can identify the bot.
    """

    RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        rates: dict[str, float] | None = None,
        contact_email: str | None = None,
        user_agent: str | None = None,
        cache_dir: str | Path | None = None,
        max_retries: int = 3,
        backoff_base: float = 1.5,
        backoff_cap: float = 30.0,
        timeout: float = 20.0,
        respect_robots: bool = True,
        sleep: Any = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ):
        env_ua = os.environ.get("USER_AGENT")
        if user_agent:
            self.user_agent = user_agent
        elif env_ua:
            self.user_agent = env_ua
        else:
            email = contact_email or os.environ.get("CORPUS_CONTACT_EMAIL") or DEFAULT_CONTACT_EMAIL
            self.user_agent = f"CorpusResearchBot/1.0 (mailto:{email})"

        self.rates: dict[str, float] = dict(rates or {})
        self.default_rate = self.rates.pop("*", 1.0)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.timeout = timeout
        self.respect_robots = respect_robots
        self._sleep = sleep
        self.cache = ResponseCache(cache_dir)
        self.stats = ClientStats()
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()
        self._robots: RobotsPolicy | None = None

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, text/html;q=0.8, */*;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "From": contact_email or os.environ.get("CORPUS_CONTACT_EMAIL") or DEFAULT_CONTACT_EMAIL,
        }
        self._client = httpx.Client(
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            transport=transport,
        )
        if respect_robots:
            self._robots = RobotsPolicy(self)

    # -- plumbing -----------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ResilientClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _bucket(self, host: str) -> TokenBucket:
        with self._lock:
            b = self._buckets.get(host)
            if b is None:
                rate = self.rates.get(host, self.default_rate)
                b = TokenBucket(rate)
                self._buckets[host] = b
            return b

    @property
    def robots(self) -> RobotsPolicy | None:
        return self._robots

    # -- core request -------------------------------------------------------
    def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_robots: bool = False,
        use_cache: bool = True,
        stream: bool = False,
        max_stream_bytes: int | None = None,
    ) -> httpx.Response:
        full = self._build_url(url, params)
        host = url_host(full) or "unknown"

        if self.respect_robots and not allow_robots and self._robots is not None:
            if not self._robots.can_fetch(full):
                raise PermissionError(f"robots.txt disallows fetching {full}")

        cached = self.cache.get(full) if (use_cache and method.upper() == "GET") else None
        req_headers = dict(headers or {})
        if cached is not None:
            if cached.etag:
                req_headers.setdefault("If-None-Match", cached.etag)
            elif cached.last_modified:
                req_headers.setdefault("If-Modified-Since", cached.last_modified)

        attempt = 0
        last_exc: Exception | None = None
        while True:
            self._bucket(host).acquire()
            try:
                if stream:
                    resp = self._stream_request(method, full, req_headers, max_stream_bytes)
                else:
                    resp = self._client.request(method, full, headers=req_headers)
                self.stats.requests += 1
            except httpx.HTTPError as exc:  # network-level error -> maybe retry
                self.stats.errors += 1
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                delay = min(self.backoff_cap, self.backoff_base * (2**attempt))
                self.stats.retries += 1
                attempt += 1
                self._sleep(delay)
                continue

            if resp.status_code == 304 and cached is not None:
                self.stats.revalidations_304 += 1
                return httpx.Response(
                    cached.status_code,
                    headers=cached.headers,
                    content=cached.content,
                    request=httpx.Request(method, full),
                )

            if resp.status_code == 429:
                self.stats.rate_limited += 1
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                if attempt >= self.max_retries:
                    raise RateLimitHit(
                        f"HTTP 429 from {host} after {attempt + 1} attempts", status_code=429
                    )
                delay = retry_after if retry_after else min(
                    self.backoff_cap, self.backoff_base * (2**attempt) * 2
                )
                self.stats.retries += 1
                attempt += 1
                self._sleep(delay)
                continue

            if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                self.stats.retries += 1
                attempt += 1
                self._sleep(min(self.backoff_cap, self.backoff_base * (2**attempt)))
                continue

            if use_cache and method.upper() == "GET" and resp.status_code < 400 and not stream:
                self.cache.put(full, resp)
            return resp

    def _stream_request(
        self, method: str, url: str, headers: dict[str, str], max_bytes: int | None
    ) -> httpx.Response:
        """Streaming GET that reads at most ``max_bytes`` of the body into memory."""
        limit = max_bytes or 65536
        with self._client.stream(method, url, headers=headers) as raw:
            chunks: list[bytes] = []
            total = 0
            for chunk in raw.iter_bytes():
                chunks.append(chunk)
                total += len(chunk)
                if total >= limit:
                    break
            body = b"".join(chunks)[:limit]
            resp = httpx.Response(
                raw.status_code,
                headers=dict(raw.headers),
                content=body,
                request=raw.request,
            )
            resp.headers["x-corpus-truncated"] = "true" if total >= limit else "false"
            return resp

    def get(self, url: str, **kw: Any) -> httpx.Response:
        return self.request("GET", url, **kw)

    def head(self, url: str, **kw: Any) -> httpx.Response:
        return self.request("HEAD", url, **kw)

    def get_json(self, url: str, **kw: Any) -> Any:
        resp = self.get(url, **kw)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _build_url(url: str, params: dict[str, Any] | None) -> str:
        if not params:
            return url
        p = urlsplit(url)
        existing = parse_qsl(p.query, keep_blank_values=True)
        merged = dict(existing)
        for k, v in params.items():
            merged[k] = v
        new_query = urlencode(merged, doseq=True, quote_via=quote)
        return urlunsplit((p.scheme, p.netloc, p.path, new_query, ""))


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d+(\.\d+)?", value):
        return float(value)
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(value)
        if dt is not None:
            delta = dt.timestamp() - time.time()
            return max(0.0, delta)
    except (TypeError, ValueError):
        return None
    return None


def decompress_if_gzip(content: bytes, *, hint_url: str = "", content_encoding: str = "") -> bytes:
    """Handle both ``Content-Encoding: gzip`` and ``.xml.gz`` served uncompressed."""
    if content_encoding.lower().strip() == "gzip":
        return gzip.decompress(content)
    if hint_url.lower().endswith(".gz") or content[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(content)
        except OSError:
            return content
    return content


def iter_lines(content: bytes) -> Iterable[str]:
    for line in content.decode("utf-8", errors="replace").splitlines():
        yield line.strip()


__all__ = [
    "canonicalize_url",
    "same_resource",
    "url_host",
    "TokenBucket",
    "ResponseCache",
    "CachedResponse",
    "RobotsPolicy",
    "ResilientClient",
    "RateLimitHit",
    "ClientStats",
    "decompress_if_gzip",
    "DEFAULT_USER_AGENT",
    "DEFAULT_CONTACT_EMAIL",
    "TRACKING_PARAM_RE",
    "HOST_REWRITES",
]
