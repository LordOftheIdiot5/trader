"""What a strategy is, and what it is allowed to see.

A strategy is a pure-ish function: given prices, positions and cash, return a
list of OrderIntents. It does not place orders, it does not know which venue
is real, and it cannot see a credential. Everything it returns still has to
survive the risk gate, so a strategy bug costs at most one capped order.

Keeping it this narrow is deliberate. The moment a strategy can call a venue
directly there are two paths to a live order, and only one of them has the
caps on it.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

from .adapters.base import Position
from .risk import OrderIntent


@dataclass(frozen=True)
class Context:
    """Everything a strategy gets to look at on one tick."""

    now: datetime
    prices: dict[str, float]
    positions: dict[str, Position]
    cash: float
    venue: str
    history: "PriceHistory"

    def held(self, symbol: str) -> float:
        position = self.positions.get(symbol)
        return position.quantity if position else 0.0


class PriceHistory:
    """A bounded ring of recent prices per symbol.

    Bounded on purpose: a long-running process that accumulates every tick
    forever eventually dies of memory, and no indicator here needs more than
    the last few hundred points. Old points fall off silently.
    """

    def __init__(self, maxlen: int = 500) -> None:
        self.maxlen = maxlen
        self._series: dict[str, deque[float]] = {}

    def record(self, symbol: str, price: float) -> None:
        if price <= 0:
            # A dead feed reporting zero would drag every average down and
            # look like a crash. Drop it rather than poison the series.
            return
        series = self._series.setdefault(symbol, deque(maxlen=self.maxlen))
        series.append(float(price))

    def series(self, symbol: str) -> list[float]:
        return list(self._series.get(symbol, ()))

    def mean(self, symbol: str, window: int) -> float | None:
        """Mean of the last `window` points, or None if there are not enough.

        None rather than a partial average: an indicator computed over three
        points when it wants thirty is not a weaker signal, it is a different
        and meaningless one.
        """
        if window <= 0:
            raise ValueError("window must be positive")
        series = self._series.get(symbol)
        if series is None or len(series) < window:
            return None
        recent = list(series)[-window:]
        return sum(recent) / window

    def __len__(self) -> int:
        return len(self._series)

    # -- persistence ---------------------------------------------------------
    #
    # History has to outlive the process. The desk's technical seat is told to
    # stay silent below ~20 observations, and at a five minute tick that is
    # over an hour of collecting. Without this, every deploy or restart blinds
    # it for the rest of the morning - and restarts are the one thing that is
    # certain to happen.

    def to_dict(self) -> dict:
        return {symbol: list(series) for symbol, series in self._series.items()}

    def save(self, path) -> None:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename, so a crash mid-write leaves the previous file
        # intact rather than a truncated one that fails to parse on boot.
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path, maxlen: int = 500) -> "PriceHistory":
        from pathlib import Path

        history = cls(maxlen=maxlen)
        path = Path(path)
        if not path.exists():
            return history
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            # A corrupt history file must not stop the engine starting. An
            # empty history costs an hour of silence; a crash loop costs more.
            return history
        for symbol, series in (stored or {}).items():
            for price in series:
                try:
                    history.record(symbol, float(price))
                except (TypeError, ValueError):
                    continue
        return history


@runtime_checkable
class Strategy(Protocol):
    name: str

    def decide(self, context: Context) -> list[OrderIntent]:
        """Return the orders this strategy wants placed on this tick.

        An empty list is the normal, expected answer most of the time. A
        strategy that always wants to trade is usually a strategy that has
        confused activity with edge.
        """


def _research_utc(value):
    from datetime import timedelta

    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected a timestamp")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC")
    return stamp


def _research_public(record):
    # Mirror Stockwatch's independent review flags. No positive identity tag
    # can override a separate restriction in the source document or row.
    blocked = ("reviewRequired requiresReview reviewOnly candidate private privateOnly restricted "
               "pendingReview needsReview blocked privateLead pending unverified reviewCandidate "
               "requiresApproval rejected duplicate routine").split()
    return (isinstance(record, dict)
            and all(record.get(k, False) is False for k in blocked)
            and not record.get("duplicateOf")
            and all(record.get(k, True) is True for k in ("public", "publishable", "approved", "reviewed"))
            and record.get("visibility", "public") == "public"
            and (record.get("review", True) is True or record.get("review") in ("approved", "verified", "reviewed"))
            and all(record.get(k, "public") in ("approved", "verified", "reviewed", "public", "published")
                    for k in ("status", "reviewStatus", "publicationStatus", "reviewState")))


def _research_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Ambiguous evidence")
    return fields


def _issuer_counts(directory, feed, sources, captured, cutoff, signals):
    import hashlib
    import re
    from datetime import timedelta
    from urllib.parse import urlsplit

    seen = _research_utc(captured)
    start = cutoff.date() - timedelta(days=6)
    if (seen > cutoff or seen.date() != cutoff.date()
            or not _research_public(feed) or not _research_public(directory)
            or feed["schema"] != 1 or feed["truncated"] is not False
            or not isinstance(feed["items"], list) or feed["eligible"] != len(feed["items"])
            or feed["throughDate"] != cutoff.date().isoformat() or feed["fromDate"] != start.isoformat()
            or type(feed["generation"]) is not int or type(directory["generation"]) is not int
            or feed["generation"] != directory["generation"]
            or not re.fullmatch("[0-9a-f]{64}", feed["payloadHash"])
            or feed["payloadHash"] != directory["payloadHash"]):
        return {}

    issuers, companies = {}, set()
    for company in directory["companies"]:
        key, listings = company["id"], company["listingIds"]
        if (not isinstance(key, str) or not key or key in companies or not isinstance(listings, list)
                or company["kind"] not in ("listed", "unlisted")
                or (company["kind"] == "listed") != bool(listings)
                or (listings and (key not in listings or key.startswith("unlisted:")))):
            return {}
        companies.add(key)
        for listing in listings:
            if not isinstance(listing, str) or not listing or listing in issuers:
                return {}
            issuers[listing] = key if _research_public(company) else None

    counts, documents, ids = {}, {}, set()
    for entry in feed["items"]:
        uid = entry["id"]
        if uid in ids:
            return {}
        ids.add(uid)
        if entry["kind"] != "issuer_disclosure" or not _research_public(entry):
            continue
        rel, idx = entry["file"], entry["row"]
        if not re.fullmatch(r"news-(store|universe)/[0-9]{4}-[0-9]{2}\.json", rel):
            continue
        if rel not in documents:
            meta, raw = feed["inputs"][rel], sources.get(rel)
            if (meta["status"] != "available" or not isinstance(raw, bytes)
                    or not _research_public({k: v for k, v in meta.items() if k != "status"})
                    or hashlib.sha256(raw).hexdigest() != meta["sha256"]):
                continue
            doc = json.loads(raw, object_pairs_hook=_research_fields)
            if not _research_public(doc) or not isinstance(doc["items"], list):
                continue
            documents[rel] = doc["items"]
        rows = documents[rel]
        if type(idx) is not int or not 0 <= idx < len(rows):
            continue
        row = rows[idx]
        if (not _research_public(row) or row.get("identityTier") != "issuer_verified"
                or row.get("type") != "disclosure"):
            continue
        listing = row["ticker"]
        issuer = issuers.get(listing)
        if not issuer or listing not in signals or issuer != entry["companyId"]:
            continue
        published = _research_utc(entry["published"])
        if (published != _research_utc(row["published"]) or published > seen
                or published.date() < start):
            continue
        link = urlsplit(row["url"])
        if link.scheme != "https" or not link.hostname or link.netloc.lower() != link.hostname:
            continue
        canonical = link._replace(netloc=link.hostname, fragment="").geturl()
        key = json.dumps((issuer, canonical), separators=(",", ":")).encode()
        if hashlib.sha256(key).hexdigest()[:32] == uid:
            counts[listing] = counts.get(listing, 0) + 1
    return counts


def compare_issuer_evidence(control, directory, feed, sources, captured_at):
    """Offline paired entry filter. Never generates orders or predicts direction.

    Provide a trusted Stockwatch directory and immutable public snapshot, original
    source bytes by file and the UTC time the complete snapshot first arrived.
    Never substitute publication time for capture time. Missing evidence leaves
    entries unpaired. This comparison does not simulate a second portfolio.
    """
    if not isinstance(control, dict) or control.get("mode") != "paper":
        raise ValueError("Expected paper control")
    cutoff = _research_utc(control.get("decisionAt"))
    signals = control.get("signals")
    if not isinstance(signals, dict) or any(
            not isinstance(k, str) or not k.strip() or v not in ("buy", "sell", "hold")
            for k, v in signals.items()):
        raise ValueError("Invalid control signals")
    try:
        counts = _issuer_counts(directory, feed, sources, captured_at, cutoff, signals)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        counts = {}
    result = []
    for key, signal in sorted(signals.items()):
        events = counts.get(key, 0)
        if signal == "buy":
            action = "include" if events else "insufficient_evidence"
        else:
            action = "keep_exit" if signal == "sell" else "hold"
        result.append(dict(listingId=key, priceOnly=signal, research=action, events=events))
    return dict(mode="research_only", decisionAt=cutoff.isoformat(), comparison=result)
