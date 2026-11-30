"""Disambiguation: name-variant matching, exclusion filtering, and the
false-correspondence / false-transcript guard.

All functions are pure (no I/O) so they can be unit-tested offline and reused by every
connector before a record is built.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .models import ItemType, Subject

# --------------------------------------------------------------------------- #
# Global false-correspondence / non-spontaneous-speech registry
# --------------------------------------------------------------------------- #
#: Titles that look like letters/interviews but are NOT spontaneous correspondence or
#: unedited spoken transcripts. They must never be classified as
#: ``Correspondence collection`` nor as raw spoken-transcript items.
FALSE_CORRESPONDENCE_TITLES: dict[str, str] = {
    "letters to a young contrarian": (
        "Open-letter essay series commissioned by publisher; not spontaneous correspondence"
    ),
    "the salmon of doubt": (
        "Posthumous essay/column miscellany; not correspondence"
    ),
    "strong opinions": (
        "Curated written Q&A interviews edited for publication; not an unedited spoken transcript"
    ),
    "a man without a country": (
        "Essays/memoir; sometimes mis-shelved under 'letters'"
    ),
    "arguably": ("Essay collection; not correspondence"),
    "the war against cliché": ("Criticism essays; not correspondence"),
    "interviews with xxx": ("Placeholder pattern, never auto-match"),
    "camari writer's interviews": ("Published literary interviews, edited"),
    "the paris review interviews": ("Published, heavily edited literary interviews"),
}

#: Additional per-subject overrides merged with ``Subject.known_exclusions`` at runtime.
SUBJECT_FALSE_CORRESPONDENCE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "christopher-hitchens": ("Letters to a Young Contrarian", "Arguably"),
    "kurt-vonnegut": ("The Salmon of Doubt", "A Man Without a Country"),
    "douglas-adams": ("The Salmon of Doubt",),
    "martin-amis": ("The War Against Cliché",),
}


@dataclass
class DisambiguationVerdict:
    """Outcome of evaluating one candidate against one subject."""

    matched: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    excluded_reason: str | None = None
    forced_item_type: ItemType | None = None
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Normalization helpers
# --------------------------------------------------------------------------- #
_PUNCT_RE = re.compile(r"[^0-9a-z\u00e0-\u00ff ]+")
_WS_RE = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """Casefold, strip diacritics conservatively, unify curly quotes, remove punctuation."""
    if not text:
        return ""
    t = text.replace("\u2019", "'").replace("\u2018", "'")  # curly apostrophes
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.casefold()
    t = t.replace("'", "")  # O'Connor == O Connor == oconnor for matching purposes
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def tokenize(text: str) -> set[str]:
    return {tok for tok in normalize(text).split() if len(tok) > 1}


_STOPWORDS = {
    "the", "and", "of", "to", "a", "an", "on", "in", "for", "with", "by", "at", "from",
    "as", "is", "was", "it", "this", "that", "book", "books", "vol", "volume",
}


def significant_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS}


# --------------------------------------------------------------------------- #
# Name matching
# --------------------------------------------------------------------------- #
def matches_name_variant(candidate: str | None, subject: Subject) -> bool:
    """True when any configured variant of ``subject`` appears in ``candidate``."""
    norm_cand = normalize(candidate)
    if not norm_cand:
        return False
    for variant in [subject.canonical_name, *subject.variants]:
        nv = normalize(variant)
        if not nv:
            continue
        # Drop parenthetical qualifiers such as "(comedian/actor)".
        nv_core = re.sub(r"\(.*?\)", "", nv).strip()
        if nv_core and nv_core in norm_cand:
            return True
    return False


def hits_exclude_terms(*fields: str | None, subject: Subject) -> str | None:
    """Return the first exclude term found across the given fields, else ``None``."""
    haystack = normalize(" ".join(f for f in fields if f))
    for term in subject.exclude_terms:
        nt = normalize(term)
        if nt and nt in haystack:
            return term
    return None


# --------------------------------------------------------------------------- #
# False-correspondence guard
# --------------------------------------------------------------------------- #
def false_correspondence_reason(title: str | None, subject: Subject | None = None) -> str | None:
    """Return a human-readable reason why ``title`` is NOT genuine correspondence."""
    nt = normalize(title)
    if not nt:
        return None
    for pattern, reason in FALSE_CORRESPONDENCE_TITLES.items():
        np = normalize(pattern)
        if np and np in nt:
            return f"{pattern}: {reason}"
    if subject is not None:
        extra: Iterable[str] = list(subject.known_exclusions) + list(
            SUBJECT_FALSE_CORRESPONDENCE_OVERRIDES.get(subject.subject_id, ())
        )
        for title_ex in extra:
            ne = normalize(title_ex)
            if ne and ne in nt:
                return f"Configured known-exclusion for {subject.subject_id}: {title_ex}"
    return None


def looks_like_correspondence(text: str | None) -> bool:
    nt = normalize(text)
    keywords = (
        "letters", "letter", "correspondence", "papers", "diaries", "dispatches",
        "selected letters", "chat", "talking",
    )
    return any(k in nt for k in keywords)


def looks_like_spoken_interview(text: str | None) -> bool:
    nt = normalize(text)
    keywords = (
        "interview", "conversations", "conversation", "talks", "talking",
        "q&a", "debate", "lecture", "speech", "reading", "oral history",
        "testimony", "panel", "podcast",
    )
    return any(k in nt for k in keywords)


# --------------------------------------------------------------------------- #
# Item-type inference (conservative: catalogue metadata only)
# --------------------------------------------------------------------------- #
_TYPE_RULES: Sequence[tuple[tuple[str, ...], ItemType]] = (
    (("selected letters", "the letters", "letters of", "correspondence of", "letterbook"),
     ItemType.CORRESPONDENCE_COLLECTION),
    (("autograph letter", "signed letter", "tls", "als", "l.s."), ItemType.INDIVIDUAL_LETTER),
    (("papers", "finding aid", "manuscript collection", "archive of", "records of"),
     ItemType.ARCHIVAL_CORRESPONDENCE),
    (("oral history",), ItemType.ORAL_HISTORY),
    (("interview",), ItemType.INTERVIEW),
    (("debate",), ItemType.DEBATE),
    (("panel", "roundtable", "symposium"), ItemType.PANEL),
    (("lecture", "tan lecture", "massey"), ItemType.LECTURE),
    (("speech", "address", "keynote"), ItemType.SPEECH),
    (("reading", "reads from"), ItemType.READING),
    (("testimony", "hearing before"), ItemType.TESTIMONY),
    (("podcast",), ItemType.PODCAST),
    (("radio", "npr", "bbc radio", "wbaipacifica"), ItemType.RADIO_PROGRAM),
    (("television", "tv", "c-span", "chat show", "late show"), ItemType.TELEVISION_PROGRAM),
    (("documentary",), ItemType.DOCUMENTARY),
    (("q&a", "questions and comments", "questions & answers"), ItemType.QA),
    (("conversations with", "talks with", "discusses"), ItemType.DISCUSSION),
)


def infer_item_type(title: str | None, extra_text: str | None = None,
                    subject: Subject | None = None) -> tuple[ItemType, list[str]]:
    """Map free-text metadata onto the controlled ``ItemType`` vocabulary.

    Enforces the false-correspondence guard: a title flagged there can never come back as
    ``Correspondence collection`` / ``Individual letter`` / ``Archival correspondence`` —
    it is demoted to ``Other`` with an explanatory note.
    """
    blob = f"{title or ''} {extra_text or ''}"
    notes: list[str] = []
    chosen: ItemType | None = None
    for keywords, itype in _TYPE_RULES:
        for kw in keywords:
            if normalize(kw) in normalize(blob):
                chosen = itype
                notes.append(f"item_type inferred from keyword {kw!r}")
                break
        if chosen:
            break

    if chosen is None:
        if looks_like_spoken_interview(blob):
            chosen = ItemType.INTERVIEW
            notes.append("item_type defaulted to Interview from spoken-word cues")
        elif looks_like_correspondence(blob):
            chosen = ItemType.CORRESPONDENCE_COLLECTION
            notes.append("item_type defaulted to Correspondence collection from letter cues")
        else:
            chosen = ItemType.OTHER

    reason = false_correspondence_reason(title, subject)
    if reason and chosen in (
        ItemType.CORRESPONDENCE_COLLECTION,
        ItemType.INDIVIDUAL_LETTER,
        ItemType.ARCHIVAL_CORRESPONDENCE,
    ):
        notes.append(f"False-correspondence guard: {reason}; demoted to Other")
        chosen = ItemType.OTHER
    if reason and chosen in (ItemType.INTERVIEW, ItemType.QA, ItemType.DISCUSSION):
        notes.append(
            f"Non-spontaneous-speech flag: {reason}; transcript_status must not claim "
            "unedited spoken transcript"
        )
    return chosen, notes


# --------------------------------------------------------------------------- #
# Full candidate evaluation
# --------------------------------------------------------------------------- #
def evaluate_candidate(
    subject: Subject,
    *,
    creator: str | None = None,
    title: str | None = None,
    extra_text: str | None = None,
    require_name_match: bool = True,
) -> DisambiguationVerdict:
    """Decide whether a source item belongs to ``subject`` and how to classify it."""
    verdict = DisambiguationVerdict(matched=False, score=0.0)
    blob = " ".join(filter(None, [creator, title, extra_text]))

    name_hit = matches_name_variant(creator, subject) or matches_name_variant(title, subject)
    if name_hit:
        verdict.score += 0.6
        verdict.reasons.append("name variant matched")
    elif require_name_match:
        verdict.excluded_reason = "no configured name variant present in creator/title"
        return verdict

    excl = hits_exclude_terms(creator, title, extra_text, subject=subject)
    if excl:
        verdict.matched = False
        verdict.excluded_reason = f"exclude term matched: {excl!r}"
        verdict.reasons.append("disambiguation filter applied")
        return verdict

    subj_tokens = significant_tokens(" ".join([subject.canonical_name, *subject.variants]))
    cand_tokens = significant_tokens(blob)
    overlap = len(subj_tokens & cand_tokens) / max(1, len(subj_tokens))
    verdict.score += 0.3 * overlap

    itype, notes = infer_item_type(title, f"{creator} {extra_text}", subject)
    verdict.forced_item_type = itype
    verdict.notes.extend(notes)

    reason = false_correspondence_reason(title, subject)
    if reason:
        verdict.notes.append(f"flagged non-correspondence: {reason}")

    verdict.matched = verdict.score >= 0.5 if require_name_match else bool(name_hit)
    if not verdict.matched and not verdict.excluded_reason:
        verdict.excluded_reason = f"confidence {verdict.score:.2f} below threshold 0.50"
    return verdict


def dedupe_key(source: str, *parts: str | None) -> str:
    """Stable join used to build canonical record ids from heterogeneous identifiers."""
    cleaned = [normalize(p) for p in parts if p and normalize(p)]
    return "|".join(cleaned) or source


__all__ = [
    "FALSE_CORRESPONDENCE_TITLES",
    "SUBJECT_FALSE_CORRESPONDENCE_OVERRIDES",
    "DisambiguationVerdict",
    "normalize",
    "tokenize",
    "significant_tokens",
    "matches_name_variant",
    "hits_exclude_terms",
    "false_correspondence_reason",
    "looks_like_correspondence",
    "looks_like_spoken_interview",
    "infer_item_type",
    "evaluate_candidate",
    "dedupe_key",
]
