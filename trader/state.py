"""Deciding when a published snapshot is worth redeploying the site for.

Small, but it lives here rather than in the runner so it can be tested. The
cost of getting it wrong is not subtle: on a five-minute loop, treating every
tick as a change means 288 commits and 288 Pages deploys a day, for a
dashboard that mostly said the same thing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone

# Fields that move on every tick regardless of whether anything happened.
VOLATILE_FIELDS = ("generated_at",)


def material_fingerprint(snapshot: dict) -> str:
    """Hash of the parts of a snapshot that represent actual state.

    Everything except the volatile fields: risk counters, venue balances,
    positions, and the recent journal entries. Any of those changing is a
    real event worth showing; the clock ticking is not.
    """
    material = {
        key: value
        for key, value in snapshot.items()
        if key not in VOLATILE_FIELDS
    }
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, default=str).encode()
    ).hexdigest()


def _utc(value):
    """Parse offset-aware journal timestamps, never assume the machine's zone."""
    try:
        if isinstance(value, str) and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", value
        ):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if isinstance(value, datetime) and value.utcoffset() is not None:
            return value.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    return None


def _freshness(value, now):
    stamp = _utc(value)
    if stamp is None:
        return "missing" if value is None else "invalid"
    if stamp > now:
        return "future"
    # Same interval as the publisher's hourly heartbeat in scripts/run.py.
    return "fresh" if now - stamp <= timedelta(hours=1) else "stale"


def _risk_day(value, now):
    if value is None:
        return "missing"
    if not isinstance(value, str):
        return "invalid"
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return "invalid"
    if day.isoformat() != value:
        return "invalid"
    if day > now.date():
        return "future"
    return "current" if day == now.date() else "stale"


def _paper_fill(row, order_counts):
    """Check a reported paper fill, without claiming a full ledger reconciliation."""
    order = row.get("order_id")
    symbol = row.get("symbol")
    if (row.get("venue") != "paper" or not isinstance(order, str)
            or not re.fullmatch(r"paper-[1-9][0-9]*", order) or order_counts[order] != 1
            or not isinstance(symbol, str) or not symbol.strip()
            or row.get("side") not in ("buy", "sell")):
        return False
    for field in ("price", "quantity", "fee"):
        value = row.get(field)
        try:
            if type(value) not in (float, int) or not math.isfinite(value):
                return False
        except OverflowError:
            return False
        if value < 0 or (field != "fee" and value == 0):
            return False
    return True


def _journal_outcome(row, order_counts):
    """Emit only fixed labels. Neither a risk approval nor a summary is a fill."""
    kind = row.get("kind")
    if kind == "fill":
        return ("fill" if _paper_fill(row, order_counts) else "unverified_fill"), False
    if kind == "rejected":
        return "rejected", False
    message = row.get("message")
    if kind != "note" or not isinstance(message, str):
        return "other", False
    if message.startswith("desk did not reach a decision: every analyst seat failed"):
        return "analyst_failure", False
    if message.startswith(("desk did not reach a decision:", "desk unavailable:")):
        return "desk_error", False
    if message == "desk: No analyst had a view this run.":
        return "no_views", False
    match = re.fullmatch(
        r"desk: (analysts_partial \[[^\]\r\n]+\] )?"
        r"(no_views|chair_no_trade|risk_approved|risk_veto)", message
    )
    if match:
        return match[2], bool(match[1])
    return ("desk_summary" if message.startswith("desk: ") else "other"), False


def paper_diagnostics(snapshot, *, as_of, heartbeat_at=None):
    """Summarize saved evidence without reading the network or changing state.

    Pass a separately observed runner heartbeat, never the page build time.
    Counts describe the last 50 valid entries in the snapshot, even if stale.
    """
    now = _utc(as_of)
    if now is None:
        raise ValueError("An offset-aware as_of timestamp is required")
    state = snapshot if isinstance(snapshot, dict) else {}
    generated = state.get("generated_at")
    cutoff = _utc(generated)
    heartbeat = _freshness(heartbeat_at, now)
    risk = state.get("risk")
    recent = state.get("recent")
    observations = []
    if isinstance(recent, list) and cutoff is not None and cutoff <= now:
        for row in recent:
            if not isinstance(row, dict):
                continue
            at = _utc(row.get("at"))
            if at is not None and at <= cutoff:
                observations.append((at, row))
    observations.sort(key=lambda item: item[0])
    counts = Counter()
    last = "unknown"
    partial = 0
    order_counts = Counter(row["order_id"] for _, row in observations
                           if row.get("kind") == "fill" and isinstance(row.get("order_id"), str))
    for _, row in observations[-50:]:
        last, degraded = _journal_outcome(row, order_counts)
        counts[last] += 1
        partial += int(degraded)
    return {
        "snapshot": _freshness(generated, now),
        "heartbeat": heartbeat,
        "runner": "heartbeat_observed" if heartbeat == "fresh" else "unknown",
        "risk_day": _risk_day(risk.get("day"), now) if isinstance(risk, dict)
                    else ("missing" if risk is None else "invalid"),
        "counts": dict(counts),
        "last_outcome": last,
        "partial_rounds": partial,
    }


# A display threshold for forward observations, separate from indicator warm-up.
# It is not a claim of statistical significance.
_MIN_PAPER_SESSIONS = 30
_PAPER_BOOKS = {"stocks": "NOK", "crypto": "USD"}
_COUNTS = ("sessions", "pending", "fills")
_METRICS = ("net_return_pct", "basket_return_pct", "cost_pct", "max_drawdown_pct")


def _paper_review(book, row, now):
    """Only accept reviewed summaries. Never attempt to redact a ledger."""
    if row is None:
        return {"status": "missing"}
    fields = {"book", "currency", "mode", "approved_for_public", "session",
              "observed_at", "expires_at", *_COUNTS, *_METRICS}
    if (type(row) is not dict or set(row) != fields
            or row["approved_for_public"] is not True or row["mode"] != "paper"
            or row["book"] != book or row["currency"] != _PAPER_BOOKS[book]):
        return {"status": "unverified"}
    observed, expires = (_utc(row[k]) for k in ("observed_at", "expires_at"))
    # A reviewer supplies expiry for the next expected update, including
    # exchange closures. A long-dated approval cannot imply permanent freshness.
    max_age = timedelta(days=7 if book == "stocks" else 2)
    if (observed is None or expires is None or not observed <= now
            or not timedelta(0) < expires - observed <= max_age
            or _risk_day(row["session"], observed) not in ("current", "stale")):
        return {"status": "unverified"}
    session = date.fromisoformat(row["session"])
    age = (observed.date() - session).days
    if ((book == "stocks" and (session.weekday() > 4 or age > 7))
            or (book == "crypto" and age != 1)):
        return {"status": "unverified"}
    if now >= expires or now.date() - session > max_age:
        return {"status": "stale", "session": row["session"]}
    if any(type(row[k]) is not int or not 0 <= row[k] <= 1_000_000 for k in _COUNTS):
        return {"status": "unverified"}
    result = {"book": book, "currency": _PAPER_BOOKS[book],
              "session": row["session"], "observed_at": observed.isoformat(),
              "expires_at": expires.isoformat(), **{k: row[k] for k in _COUNTS}}
    if row["sessions"] < _MIN_PAPER_SESSIONS:
        return {"status": "insufficient", **result}
    for key in _METRICS:
        floor = -100 if key.endswith("return_pct") else 0
        ceiling = 100 if key == "max_drawdown_pct" else 1_000_000
        if type(row[key]) not in (int, float) or not floor <= row[key] <= ceiling:
            return {"status": "unverified"}
    return {"status": "reviewed", **result, **{k: row[k] for k in _METRICS}}


def paper_comparison(reviews, *, as_of):
    """Project separately authorized, aggregate-only book reports for offline review.

    Percentages are in percentage points of each book's own starting value.
    Drawdown is the positive magnitude from peak. Cash earns zero. Each input
    covers a complete forward window after warm-up, with pending at the cutoff
    and fills cumulative. No connection to the runner or publisher.
    """
    now = _utc(as_of)
    if now is None:
        raise ValueError("An offset-aware as_of timestamp is required")
    if type(reviews) is not dict or not reviews.keys() <= _PAPER_BOOKS.keys():
        return {book: {"status": "unverified"} for book in _PAPER_BOOKS}
    return {book: _paper_review(book, reviews.get(book), now) for book in _PAPER_BOOKS}
