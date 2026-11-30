"""YouTube / video caption-track inspector built on yt-dlp.

Compliance: metadata + caption *track listings* only. ``skip_download=True`` always;
media/subtitle files are never fetched unless the operator explicitly passes ``--save-vtt``.

Classification rules (hard):
* non-empty ``subtitles`` in a target language  -> ``Human-generated captions``
* empty ``subtitles`` + non-empty ``automatic_captions`` -> ``Automatically generated captions``
* both empty -> ``Audio/video only``
``automatic_captions`` is NEVER labelled human-generated or as a full official transcript.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Sequence

from ..models import (
    AccessType,
    CaptionTrack,
    Completeness,
    ConfidenceLevel,
    ItemType,
    Record,
    Subject,
    TranscriptStatus,
    TrackKind,
    make_record_id,
    utc_now_iso,
)
from .base import BaseConnector

YOUTUBE_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:youtube\.com/(?:watch\?v=|shorts/|live/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})"
)


def extract_video_id(url: str) -> str | None:
    m = YOUTUBE_URL_RE.search(url or "")
    return m.group(1) if m else (url.strip() if re.fullmatch(r"[A-Za-z0-9_-]{11}", url or "") else None)


@dataclass
class CaptionInspection:
    video_id: str
    url: str
    title: str | None
    uploader: str | None
    upload_date: str | None
    description: str
    duration: float | None
    human_tracks: list[CaptionTrack]
    auto_tracks: list[CaptionTrack]
    transcript_status: TranscriptStatus
    checked_at: str


def pick_language_keys(track_map: dict[str, Any], target_prefixes: Sequence[str]) -> list[str]:
    """Return track-language keys matching any target prefix (e.g. ``en*`` -> en, en-US)."""
    keys: list[str] = []
    for key in track_map:
        k = str(key).lower()
        for pref in target_prefixes:
            p = pref.lower().rstrip("*")
            if k == pref.lower() or (p and k.startswith(p)):
                keys.append(str(key))
                break
    return sorted(set(keys))


def classify_captions(subtitles: dict[str, Any] | None,
                      automatic_captions: dict[str, Any] | None,
                      target_prefixes: Sequence[str] = ("en*",)) -> tuple[
        TranscriptStatus, list[tuple[str, TrackKind, list[str]]]]:
    """Pure classifier: returns (transcript_status, [(lang, kind, formats...), ...])."""
    subs = subtitles or {}
    autos = automatic_captions or {}
    sub_keys = pick_language_keys(subs, target_prefixes) or sorted(subs.keys())
    auto_keys = pick_language_keys(autos, target_prefixes) or sorted(autos.keys())

    def formats_for(track_map: dict[str, Any], key: str) -> list[str]:
        out = []
        for t in track_map.get(key) or []:
            if isinstance(t, dict):
                out.append(str(t.get("ext") or t.get("format") or "vtt"))
        return sorted(set(out))

    tracks: list[tuple[str, TrackKind, list[str]]] = []
    for k in sub_keys:
        tracks.append((k, TrackKind.HUMAN_SUBTITLE, formats_for(subs, k)))
    for k in auto_keys:
        tracks.append((k, TrackKind.AUTO_CAPTION, formats_for(autos, k)))

    if sub_keys:
        status = TranscriptStatus.HUMAN_GENERATED_CAPTIONS
    elif auto_keys:
        status = TranscriptStatus.AUTOMATICALLY_GENERATED_CAPTIONS
    else:
        status = TranscriptStatus.AUDIO_VIDEO_ONLY
    return status, tracks


def build_info_extractor(*, save_vtt: bool = False,
                         logger: Any = None) -> Any:
    """Create a yt-dlp YoutubeDL instance configured for metadata-only inspection."""
    from yt_dlp import YoutubeDL  # imported lazily so tests can monkeypatch

    opts: dict[str, Any] = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "writesubtitles": False,
        "writeautomaticsub": False,
        "noprogress": True,
    }
    if save_vtt:
        opts.update({"writesubtitles": True, "writeautomaticsub": True,
                     "subtitleslangs": ["en"], "subtitlesformat": "vtt",
                     "outtmpl": "%(id)s.%(ext)s"})
    if logger is not None:
        opts["logger"] = logger
    return YoutubeDL(opts)


class YouTubeCaptionsConnector(BaseConnector):
    name = "youtube_captions"
    rate_per_second = 1.0 / 3.0
    hosts = ("www.youtube.com",)

    def __init__(self, ctx, *, sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None, ydl_factory: Callable[..., Any] | None = None,
                 target_languages: Sequence[str] = ("en*",), save_vtt: bool = False):
        super().__init__(ctx)
        self._sleep = sleep
        self._rng = rng or random.Random(20261130)
        self._ydl_factory = ydl_factory or (lambda: build_info_extractor(save_vtt=save_vtt))
        self.target_languages = tuple(target_languages)
        self.save_vtt = save_vtt

    # ------------------------------------------------------------- pacing
    def polite_sleep(self) -> None:
        self._sleep(self._rng.uniform(2.0, 3.5))

    # ------------------------------------------------------------- fetching
    def inspect_url(self, url: str, *, first: bool = False) -> CaptionInspection | None:
        video_id = extract_video_id(url)
        if not video_id:
            self.record_diagnostic(target_url=url, issue_type="manual_review_required",
                                   detail="not a recognizable YouTube watch/shorts/live URL")
            return None
        if not first:
            self.polite_sleep()
        ydl = self._ydl_factory()
        try:
            info: dict[str, Any] = ydl.extract_info(url, download=False)
        except Exception as exc:  # noqa: BLE001 - unavailable/private videos must not kill run
            self.record_diagnostic(target_url=url, issue_type="parse_changed",
                                   detail=f"yt-dlp extraction failed: {exc}")
            return None
        finally:
            closer = getattr(ydl, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass

        if info is None:
            return None
        # ``extract_flat="in_playlist"`` may return an entry stub; require caption dicts.
        subtitles = info.get("subtitles") or {}
        automatic = info.get("automatic_captions") or {}
        status, track_rows = classify_captions(subtitles, automatic, self.target_languages)
        now = utc_now_iso()
        human = [
            CaptionTrack(record_id="", video_id=video_id, language=lang,
                         track_kind=kind, formats=fmts, checked_at=now)
            for (lang, kind, fmts) in track_rows if kind is TrackKind.HUMAN_SUBTITLE
        ]
        auto = [
            CaptionTrack(record_id="", video_id=video_id, language=lang,
                         track_kind=kind, formats=fmts, checked_at=now)
            for (lang, kind, fmts) in track_rows if kind is TrackKind.AUTO_CAPTION
        ]
        return CaptionInspection(
            video_id=video_id,
            url=url,
            title=info.get("title"),
            uploader=info.get("uploader") or info.get("channel"),
            upload_date=info.get("upload_date"),
            description=str(info.get("description") or ""),
            duration=info.get("duration"),
            human_tracks=human,
            auto_tracks=auto,
            transcript_status=status,
            checked_at=now,
        )

    # ---------------------------------------------------------- discovery
    def discover(self, subject: Subject, limit: int = 5) -> list[str]:
        """Optional ``ytsearch{N}:"<name>" interview OR debate OR lecture`` discovery."""
        name = subject.canonical_name.split("(")[0].strip()
        query = f'ytsearch{limit}:"{name}" interview OR debate OR lecture'
        ydl = self._ydl_factory()
        try:
            info = ydl.extract_info(query, download=False) or {}
        except Exception as exc:  # noqa: BLE001
            self.record_diagnostic(target_url=query, issue_type="parse_changed",
                                   detail=f"ytsearch discovery failed: {exc}",
                                   subject_id=subject.subject_id)
            return []
        finally:
            closer = getattr(ydl, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass
        entries = info.get("entries") or []
        urls: list[str] = []
        for e in entries:
            if not e:
                continue
            u = e.get("url") or e.get("webpage_url")
            if u:
                urls.append(str(u))
        return urls

    def search_subject(self, subject: Subject) -> Iterator[Record]:
        for url in self.discover(subject):
            insp = self.inspect_url(url)
            rec = self.record_from_inspection(subject, insp) if insp else None
            if rec is not None:
                self.persist_caption_tracks(rec.record_id, insp)
                self.stats["yielded"] += 1
                yield rec

    # ------------------------------------------------------------ mapping
    def record_from_inspection(self, subject: Subject,
                               insp: CaptionInspection) -> Record | None:
        title = (insp.title or "").strip()
        if not title:
            return None
        verdict = self.evaluate(subject, creator=insp.uploader, title=title,
                                extra_text=insp.description[:1500])
        if not verdict.matched:
            return None
        item_type = verdict.forced_item_type or ItemType.INTERVIEW
        notes = list(verdict.notes)
        if insp.transcript_status is TranscriptStatus.AUTOMATICALLY_GENERATED_CAPTIONS:
            notes.append("captions are YouTube auto-generated ASR; NOT human-generated and NOT "
                         "a full official transcript")
        elif insp.transcript_status is TranscriptStatus.HUMAN_GENERATED_CAPTIONS:
            notes.append("creator-uploaded subtitle track present (human-authored)")
        else:
            notes.append("no caption tracks found; audio/video only")

        date = insp.upload_date
        iso_date = f"{date[:4]}-{date[4:6]}-{date[6:8]}" if date and len(date) == 8 else date

        return Record(
            record_id=make_record_id(subject.subject_id, self.name, f"video:{insp.video_id}"),
            subject_id=subject.subject_id,
            person=subject.canonical_name,
            co_participants=[insp.uploader] if insp.uploader and insp.uploader != subject.canonical_name else None,
            item_title=title,
            item_type=item_type,
            subtype="youtube video",
            original_date=iso_date,
            publication_date=iso_date,
            date_range_covered=None,
            editor_interviewer_moderator=insp.uploader,
            publisher_venue_repository="YouTube",
            collection_or_series=None,
            repository_id_or_call_no=None,
            language="eng",
            original_medium="video",
            current_format="streaming video",
            transcript_status=insp.transcript_status,
            completeness=Completeness.UNKNOWN,
            direction_of_correspondence=None,
            recipient_or_audience_type="public broadcast audience",
            major_topics=[subject.canonical_name],
            stylistic_scores=None,
            access_type=AccessType.FREE_VIDEO,
            access_restrictions=None,
            rights_status="Platform-hosted; no media downloaded by this pipeline",
            stable_url=insp.url,
            backup_url=f"https://www.youtube.com/watch?v={insp.video_id}",
            final_url=None,
            isbn_list=None,
            oclc_list=None,
            permanent_id=f"yt:{insp.video_id}",
            http_status=None,
            content_type=None,
            verification_source=self.name,
            verification_date=None,
            notes="; ".join(notes) if notes else None,
            confidence_level=ConfidenceLevel.MODERATE,
            raw_payload={"video_id": insp.video_id, "title": insp.title,
                         "duration": insp.duration, "uploader": insp.uploader},
        )

    def persist_caption_tracks(self, record_id: str, insp: CaptionInspection) -> None:
        tracks = []
        for t in insp.human_tracks + insp.auto_tracks:
            tracks.append(CaptionTrack(record_id=record_id, video_id=t.video_id,
                                       language=t.language, track_kind=t.track_kind,
                                       formats=t.formats, checked_at=insp.checked_at))
        if tracks:
            self.db.replace_caption_tracks(tracks)


__all__ = ["YouTubeCaptionsConnector", "extract_video_id", "classify_captions",
           "pick_language_keys", "build_info_extractor", "CaptionInspection"]
