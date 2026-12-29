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


# Internal service projection only. Never pass a book to a public renderer.
# D1 reads are individually atomic. A bad ledger must not hide the other trial.
_OWNER_SQL = {
    "crypto": "SELECT json_array(seed,ledger,paused) AS envelope FROM paper_trial WHERE id=1",
    "stocks": "SELECT envelope FROM stock_trial WHERE id=1",
}


def _check(ok):
    if not ok:
        raise ValueError("Invalid private trial")


def _amount(value):
    _check(type(value) in (float, int) and math.isfinite(value) and value >= 0)
    return value


def _max_drawdown(history):
    peak, drawdown = 100000, 0.
    for point in history:
        equity = _amount(point["equity"])
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) * 100 / peak)
        for key in ("basket", "smallBasket"):
            if point[key] is not None:
                _amount(point[key])
    return drawdown


def _book(currency, row, at, history, pending, fills, holdings, signals, costs, readiness,
          *, next_session=None, rejected=()):
    status = "halted" if row["halted"] else "active" if history else "warming"
    return dict(currency=currency, status=status, start=100000,
                session=row["session"] if currency == "NOK" else row["day"],
                observedAt=at.isoformat(), sessions=len(history),
                equity=_amount(row["equity"]), cash=_amount(row["cash"]),
                fees=sum(_amount(f["fee"]) for f in fills), costs=_amount(costs),
                drawdownPct=_max_drawdown(history), history=history, pending=pending,
                fills=fills, holdings=[dict(symbol=k, quantity=_amount(q))
                                       for k, q in sorted(holdings.items())],
                signals=[dict(symbol=k, action=v) for k, v in sorted(signals.items())],
                readiness=readiness, nextSession=next_session if pending else None,
                riskRejected=list(rejected))


def _crypto_book(raw, now):
    from .benchmark import _open_ledger, _trial_transition, _TrialPause, _TRIAL

    _check(len(raw) <= 1_600_000)
    seed, ledger, paused = json.loads(raw)
    _check(type(paused) is int and paused in (0, 1))
    warm, days = _open_ledger(seed, ledger)
    # Force a duplicate step so the writer reproduces every saved decision
    # from the stored observations. No network access or appended decisions.
    cutoff = date.fromisoformat(days[-1][0])
    current, entry = _trial_transition(warm, days, {}, cutoff, now, _TrialPause())
    _check(entry is None and (not current["halted"] or paused))
    if paused and not current["halted"]:
        return dict(status="paused", currency="USD")
    if cutoff < now.date() - timedelta(days=1) and not current["halted"]:
        return dict(status="stale", currency="USD")
    history, fills, costs = [], [], 0.
    for day, _, values, encoded in days:
        row, marks = json.loads(encoded), json.loads(values)
        _check(not row["halted"] or day == str(cutoff))
        # The passive portfolios are funded on the first *executable* close.
        history.append(dict(day=row["day"], equity=row["equity"],
                            basket=row["basket"] if history else None,
                            smallBasket=row["smallBasket"] if history else None))
        for f in row["fills"]:
            costs += f["fee"] + abs(f["price"] - marks[f["symbol"]]) * f["quantity"]
            fills.append(dict(day=row["day"], symbol=f["symbol"], side=f["side"],
                              quantity=_amount(f["quantity"]), fee=f["fee"]))
    pending, signals = [], {s+"/USD": "hold" for s in _TRIAL.values()}
    for symbol, side, qty in current["pending"]:
        pending.append(dict(day=str(cutoff), symbol=symbol, side=side, quantity=_amount(qty),
                            decisionAt=_utc(current["savedUTC"]).isoformat()))
        signals[symbol] = side
    return _book("USD", current, _utc(current["savedUTC"]), history, pending, fills,
                 current["holdings"], {} if current["halted"] else signals, costs, [],
                 next_session=str(cutoff + timedelta(days=1)), rejected=current["rejected"])


def _stock_book(raw, now):
    from .strategies.crossover import _digest, _unique, _sessions, _oslo_day, _OSLO, _date
    from .strategies.crossover import _utc as stamp

    _check(len(raw) <= 850_000)
    data = json.loads(raw, object_pairs_hook=_unique)
    if data == {}:
        return dict(status="waiting", currency="NOK")
    state, log = data["state"], data["log"]
    _check(type(data["version"]) is int and data["version"] == 1
           and isinstance(log, list) and log and data["digest"] == _digest([state, log]))
    _check(_digest(log[-1]) == _digest({k: v for k, v in state.items()
                                       if k not in ("calendar", "proofs")}))
    basis = state["basis"]
    _check(basis in ("unadjusted_last_trade", "official_close"))
    calendar, ids = state["calendar"], set(_OSLO)
    if basis == "official_close":
        _check(calendar["id"] == "xosl-winter-2026-close" and calendar["from"] == "2026-11-13"
               and calendar["through"] == "2027-01-31")
    as_of = _oslo_day(now)
    if as_of > _date(calendar["through"]):
        return dict(status="stale", currency="NOK")
    window = _sessions(calendar, as_of)
    _check(set(state["proofs"]) == ids)
    expected = _sessions(calendar, _oslo_day(stamp(state["decisionAt"])))
    for key, proofs in state["proofs"].items():
        count = state["readiness"][key]
        _check(isinstance(proofs, dict) and len(proofs) == count
               and (not count or sorted(proofs) == expected[-count:])
               and all(re.fullmatch("[0-9a-f]{64}", v) for v in proofs.values()))

    def symbol(key):
        _check(key in ids)
        return key.split(":")[-1]

    def order(key, obj):
        _check(obj["side"] in ("buy", "sell") and type(obj["quantity"]) is int
               and obj["quantity"] > 0)
        return dict(symbol=symbol(key), side=obj["side"], quantity=obj["quantity"])

    history, fills, held, outstanding = [], [], {}, {}
    prev, dated, costs, peak = None, {}, 0., 100000
    cash, passive = 100000., None
    for row in log:
        at, day = stamp(row["decisionAt"]), row["session"]
        _check(row["mode"] == "paper" and row["currency"] == "NOK"
               and row["basis"] == basis and row["cashBenchmark"] == 100000
               and at <= now and _date(day) < _oslo_day(at) and day in calendar["sessions"])
        pos = calendar["sessions"].index(day)
        _check(not prev or (pos > 0 and prev["session"] == calendar["sessions"][pos-1]
                            and stamp(prev["decisionAt"]) < at and not prev["halted"]))
        _check(pos+1 == len(calendar["sessions"]) or
               str(_oslo_day(at)) <= calendar["sessions"][pos+1])
        dated[row["decisionAt"]] = day
        counts = row["readiness"]
        _check(set(counts) == ids and all(type(n) is int and 0 <= n <= min(pos+1, 30)
                                        for n in counts.values()))
        ready = min(counts.values()) == 30
        if basis == "official_close":
            _check(ready and re.fullmatch("[a-f0-9]{64}", row["closeReceipt"])
                   and "2026-12-29" <= str(_oslo_day(at)) <= calendar["through"])
        else:
            _check("closeReceipt" not in row)
        _check(ready or not history)
        _check(not prev or all(counts[k] >= prev["readiness"][k] for k in ids))
        _amount(row["cash"])
        peak = max(peak, _amount(row["equity"]))
        _check(row["halted"] is (row["equity"] <= peak * .95))
        _check(type(row["holdings"]) is dict and set(row["holdings"]) <= ids)
        _check(type(row["fills"]) is list and type(row["pending"]) is dict)
        for f in row["fills"]:
            k, decision = f["listingId"], f["decisionAt"]
            _check(k in outstanding)
            prior = outstanding.pop(k)
            if basis == "official_close":
                _check(f["tradeAt"] == day + "T15:30:00Z"
                       and stamp(decision) < stamp(day + "T13:00:00Z"))
            _check(all(prior[a] == f[a] for a in ("side", "quantity", "decisionAt"))
                   and stamp(decision) < stamp(f["tradeAt"]) <= at
                   and str(_oslo_day(stamp(f["tradeAt"]))) == day)
            if f["side"] == "buy":
                _check(k not in held)
                held[k] = f["quantity"]
            else:
                _check(held.pop(k) == f["quantity"])
            # Reconcile cash from recorded simulated charges (0.1% per side).
            fee, slip = _amount(f["fee"]), _amount(f["slippage"])
            gross = slip * (1001 if f["side"] == "buy" else 999)
            _check(slip > 0 and math.isclose(gross * .001, fee))
            cash += (-gross if f["side"] == "buy" else gross) - fee
            costs += fee + slip
            fills.append(dict(day=day, fee=f["fee"], **order(k, f)))
        _check(math.isclose(cash, row["cash"], abs_tol=1e-8)
               and (row["equity"] > row["cash"] if held else row["equity"] == row["cash"])
               and _digest(held) == _digest(row["holdings"])
               and math.isclose(costs, _amount(row["costs"]), abs_tol=1e-8))
        if row["halted"]:
            _check(not row["pending"])
        else:
            _check(all(row["pending"][k] == v for k, v in outstanding.items()))
        actions = {}
        for k, o in row["pending"].items():
            order(k, o)
            if k not in outstanding:
                _check(o["decisionAt"] == row["decisionAt"])
                _check((o["side"] == "buy" and k not in held)
                       or (o["side"] == "sell" and held[k] == o["quantity"]))
                actions[k] = o["side"]
        outstanding = row["pending"].copy()
        signals = {k: actions.get(k, "hold") for k in ids} if ready and not row["halted"] else {}
        _check(signals == row["signals"])
        if ready:
            basket = row["benchmark"]
            _check(row["peak"] == peak)
            if basket is None:
                _check(not passive and not held and not fills)
            else:
                _check(history and set(basket["holdings"]) == ids
                       and all(type(q) is int and q >= 0 for q in basket["holdings"].values())
                       and _amount(basket["cash"]) <= 100000)
                terms = basket["holdings"], basket["cash"]
                _check(passive is None or terms == passive)
                passive = terms
            history.append(dict(day=day, equity=row["equity"], smallBasket=None,
                                basket=None if basket is None else _amount(basket["equity"])))
        else:
            _check(row["cash"] == row["equity"] == 100000 and not outstanding
                   and row["benchmark"] is None)
        prev = row
    if not state["halted"] and state["session"] != window[-1]:
        return dict(status="stale", currency="NOK")
    # A late Oslo order can carry over. Keep its original time even after a new decision.
    pending = [dict(day=dated[o["decisionAt"]], decisionAt=stamp(o["decisionAt"]).isoformat(),
                    **order(k, o)) for k, o in outstanding.items()]
    sessions = calendar["sessions"]
    book = _book("NOK", state, at, history, pending, fills, {symbol(k): v for k, v in held.items()},
                 {symbol(k): v for k, v in signals.items()}, state["costs"],
                 [dict(symbol=symbol(k), sessions=n) for k, n in sorted(counts.items())],
                 next_session=sessions[pos+1] if pos+1 < len(sessions) else None)
    book["basis"] = basis
    return book


async def owner_report(env, now):
    """Private service binding only. No HTTP handler, provider calls, writes or logs."""
    now = _utc(now)
    result = {}
    for book, currency in _PAPER_BOOKS.items():
        status = "unavailable"
        try:
            if book == "stocks" and getattr(env, "STOCK_ENABLED", None) != "1":
                result[book] = dict(status="inactive", currency=currency)
                continue
            db = env.STOCK_DB if book == "stocks" else env.TRIAL_DB
            raw = await db.prepare(_OWNER_SQL[book]).first("envelope")
            if raw is None:
                result[book] = dict(status="waiting", currency=currency)
                continue
            status = "invalid"
            report = (_stock_book if book == "stocks" else _crypto_book)(raw, now)
            if book == "stocks" and getattr(env, "STOCK_BASIS", None) == "official_close":
                _check(report.get("basis", "official_close") == "official_close")
                report["basis"] = "official_close"
            json.dumps(report, allow_nan=False)
            await _attach_research(env, book, report, now)
            result[book] = report
        except KeyError:
            result[book] = dict(status="incomplete", currency=currency)
        except Exception:
            result[book] = dict(status=status, currency=currency)
    return result


# The daily Worker can write derived observations. The report service reads
# only the row pinned to the verified ledger session. Both use separate SQL.
_RESEARCH_WRITE = ("INSERT INTO paper_research(book,session,report) VALUES(?,?,?) "
                   "ON CONFLICT(book,session) DO NOTHING")
_RESEARCH_READ = "SELECT report FROM paper_research WHERE book=? AND session=?"


async def _input(env, path, limit):
    response = await env.INPUTS.fetch("https://inputs.internal/" + path, redirect="error")
    _check(response.status == 200 and not getattr(response, "redirected", False))
    text = await response.text()
    _check(isinstance(text, str) and 0 < len(text) <= limit)
    return text


async def capture_disclosures(env):
    """Capture the complete allowlisted public snapshot before a stock decision."""
    if getattr(env, "STOCK_ENABLED", None) != "1":
        return None
    import asyncio
    from .strategy import _research_fields

    async def read():
        from .desk.research import _pin
        docs = []
        for target in ("directory", "intelligence"):
            raw = await _input(env, f"data/company-{target}-v1.json", 1_000_000)
            docs.append(json.loads(raw, object_pairs_hook=_research_fields))
        directory, feed = docs
        day = datetime.now(timezone.utc).date()
        _check(feed["throughDate"] == day.isoformat() and feed["truncated"] is False)
        months = {day.strftime("%Y-%m"), (day-timedelta(days=6)).strftime("%Y-%m")}
        sources = {}
        if "issuerDailySha256" in feed:
            name = "company-issuer-daily-v1.json"
            content = (await _input(env, "data/"+name, 950000)).encode()
            _check(hashlib.sha256(content).hexdigest() == feed["issuerDailySha256"])
            sources[name] = content
            months.clear()
        for month in sorted(months, reverse=True):
            for folder in ("news-universe", "news-store"):
                name = f"{folder}/{month}.json"
                content = (await _input(env, "data/"+name, 6_000_000)).encode()
                _check(hashlib.sha256(content).hexdigest() == feed["inputs"][name]["sha256"])
                sources[name] = content
                _check(sum(map(len, sources.values())) <= 8_000_000)
        stamp = datetime.now(timezone.utc).isoformat()
        return directory, feed, sources, stamp, _pin([stamp, directory, feed])

    try:
        return await asyncio.wait_for(read(), timeout=12)
    except Exception:
        return None


def _issuer_snapshot(snapshot, stock):
    if snapshot and stock:
        from .desk.research import IssuerReceipt, _pin
        directory, feed, sources, stamp, digest = snapshot
        decision = json.loads(stock)["log"][-1]
        receipt = IssuerReceipt(_pin(decision), stamp, digest)
        return dict(directory=directory, feed=feed, sources=sources, receipt=receipt)


async def record_research(env, now, snapshot=None):
    """Read only committed decisions. Analysis errors never retry a fill."""
    import asyncio
    from .strategy import private_research_pass
    raw = {}
    for market in _PAPER_BOOKS:
        if market == "stocks" and getattr(env, "STOCK_ENABLED", None) != "1":
            continue
        try:
            db = env.TRIAL_DB if market == "crypto" else env.STOCK_DB
            raw[market] = await db.prepare(_OWNER_SQL[market]).first("envelope")
        except Exception:
            continue
    try:
        history = json.loads(await asyncio.wait_for(_input(env, "history", 1_200_000), timeout=10))
        _check(isinstance(history, list) and len(history) <= 1720)
    except Exception:
        history = []
    try:
        snapshot = _issuer_snapshot(snapshot, raw.get("stocks"))
    except Exception:
        snapshot = None
    try:
        result = private_research_pass(as_of=now, crypto_rows=history,
                                       crypto_envelope=raw.get("crypto"),
                                       stock_envelope=raw.get("stocks"), issuer_snapshot=snapshot)
        _check(result["mode"] == "research_only")
    except Exception:
        raise RuntimeError("Private research unavailable") from None
    failed = False
    for book in raw:
        try:
            analysis = result[book]
            if analysis["status"] not in ("active", "warming", "halted"):
                continue
            if book == "crypto" and analysis["status"] == "halted":
                continue
            if book == "crypto" and (not history or not analysis.get("trends")):
                failed = True
                continue
            session = analysis["session"]
            _check(date.fromisoformat(session).isoformat() == session)
            payload = json.dumps({"at": now.isoformat(), "book": book, "data": analysis},
                                 allow_nan=False, separators=(",", ":"))
            _check(len(payload) < 24000)
            await env.TRIAL_DB.prepare(_RESEARCH_WRITE).bind(book, session, payload).run()
        except Exception:
            failed = True
    if failed:
        raise RuntimeError("Private research incomplete") from None


async def _attach_research(env, book, report, now):
    if not report.get("session") or getattr(env, "PAPER_RESEARCH", None) != "1":
        return
    try:
        raw = await env.TRIAL_DB.prepare(_RESEARCH_READ).bind(book, report["session"]).first("report")
        _check(isinstance(raw, str) and len(raw) < 24000)
        entry = json.loads(raw)
        data = entry["data"]
        _check(entry["book"] == book and data["session"] == report["session"]
               and data["status"] == report["status"]
               and _utc(report["observedAt"]) <= _utc(entry["at"]) <= now)
        json.dumps(data, allow_nan=False)
        report["research"] = data
    except Exception:
        return
