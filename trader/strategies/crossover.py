"""A moving-average crossover, included as a worked example of the interface.

READ THIS BEFORE RUNNING IT WITH MONEY.

This is not a recommendation and it is not expected to make money. Moving
average crossover is the textbook example of a mechanical rule - it is here
because it is easy to read, easy to test, and exercises every part of the
plumbing (history, entry, exit, sizing, the risk gate). It is a wiring
diagram, not a trading edge.

Its known weaknesses, none of which are subtle:

  - It buys strength and sells weakness, so in a sideways market it buys every
    top and sells every bottom, paying the spread each time.
  - It has no stop and no target. The only exit is the opposite crossover.
  - It is fitted to nothing, which is honest, but it also means nobody has
    checked it works on the symbols you point it at.

Write your own. This one shows you where the pieces go.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from ..risk import OrderIntent
from ..strategy import Context


class Crossover:
    def __init__(
        self,
        symbols: tuple[str, ...],
        fast: int = 10,
        slow: int = 30,
        allocation: float = 0.02,
    ) -> None:
        if fast >= slow:
            raise ValueError(
                f"fast window ({fast}) must be shorter than slow ({slow}), "
                "or the two averages never cross meaningfully"
            )
        if not 0 < allocation <= 1:
            raise ValueError("allocation must be a fraction between 0 and 1")
        self.name = f"crossover-{fast}-{slow}"
        self.symbols = symbols
        self.fast = fast
        self.slow = slow
        self.allocation = allocation

    def decide(self, context: Context) -> list[OrderIntent]:
        intents: list[OrderIntent] = []

        for symbol in self.symbols:
            price = context.prices.get(symbol)
            if not price or price <= 0:
                # No price this tick means no opinion this tick. Acting on a
                # stale or missing quote is how a feed outage becomes a trade.
                continue

            fast = context.history.mean(symbol, self.fast)
            slow = context.history.mean(symbol, self.slow)
            if fast is None or slow is None:
                # Still filling the window. Silence until there is enough data
                # for the indicator to mean what it claims to mean.
                continue

            held = context.held(symbol)

            if fast > slow and held == 0:
                # Size from cash, not from conviction: a fixed fraction means
                # a losing streak shrinks the next bet automatically.
                budget = context.cash * self.allocation
                quantity = budget / price
                if quantity <= 0:
                    continue
                intents.append(
                    OrderIntent(
                        symbol=symbol,
                        side="buy",
                        quantity=round(quantity, 8),
                        reference_price=price,
                        venue=context.venue,
                        strategy=self.name,
                    )
                )

            elif fast < slow and held > 0:
                # Close the whole position. Partial exits need a reason to be
                # partial, and this strategy does not have one.
                intents.append(
                    OrderIntent(
                        symbol=symbol,
                        side="sell",
                        quantity=held,
                        reference_price=price,
                        venue=context.venue,
                        strategy=self.name,
                    )
                )

        return intents


# Private Oslo research. These are last eligible trades, not official or
# adjusted closes. No FX, dividend income, brokerage or public export path.
# There is no fallback to public quotes or to the crypto account.
_OSLO = {
    "ref:XOSL:EQNR": "NO0010096985",
    "ref:XOSL:DNB": "NO0010161896",
    "ref:XOSL:MOWI": "NO0003054108",
    "ref:XOSL:TEL": "NO0010063308",
    "ref:XOSL:ORK": "NO0003733800",
}
_INITIAL_NOK = 100_000
_STOCK_SOURCE = "https://stock.internal/v1/xosl/paper"
_KNOWN_CALENDAR = "cash-dec2026-jan2027-v3"
# Euronext cash Oslo, https://www.euronext.com/en/trading/trading-hours-holidays
_CLOSE_END = date(2027, 12, 31)
_CLOSED = {"2026-12-24", "2026-12-25", "2026-12-31", "2027-01-01",
           "2027-03-25", "2027-03-26", "2027-03-29", "2027-05-06",
           "2027-05-17", "2027-12-24", "2027-12-31"}
_FEED = {
    "schemaVersion": 1, "source": "Euronext", "mic": "XOSL", "currency": "NOK",
    "sourceWindow": "PREVIOUS_TRADING_DAY", "officialClose": False,
    "classification": "observed_central_order_book_last_trade_not_official_close",
    "publicPublicationAllowed": False, "commercialExportAllowed": False,
}


def _require(ok):
    if not ok:
        raise ValueError("Stock paper preflight refused")


def _unique(pairs):
    _require(len(pairs) == len(dict(pairs)))
    return dict(pairs)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _date(value):
    parsed = date.fromisoformat(value)
    _require(parsed.isoformat() == value)
    return parsed


def _utc(value):
    _require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                          r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)", value))
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _oslo_time(utc):
    # Europe/Oslo, current EU rule. Avoid a timezone database dependency
    # in the isolated runtime. Exchange holidays come from the reviewed feed.
    def change(month):
        end = datetime(utc.year, month, 31, 1, tzinfo=timezone.utc)
        return end - timedelta(days=(end.weekday() + 1) % 7)
    return utc + timedelta(hours=2 if change(3) <= utc < change(10) else 1)


def _oslo_day(utc):
    return _oslo_time(utc).date()


def _sessions(calendar, today):
    _require(set(calendar) == {"id", "from", "through", "sessions"})
    start, end = _date(calendar["from"]), _date(calendar["through"])
    _require(start < today <= end and (end-start).days <= 730)
    _require(re.fullmatch("[a-z0-9-]{1,64}", calendar["id"]))
    if calendar["id"] == _KNOWN_CALENDAR:
        _require(str(start) == "2026-12-01" and str(end) == "2027-01-31")
    # The private service alone supplies separately reviewed extensions.
    days = calendar["sessions"]
    _require(type(days) is list and days == sorted(set(days)))
    for day in days:
        d = _date(day)
        _require(start <= d <= end and d.weekday() < 5)
    published = set(days)
    for i in range((end-start).days + 1):
        d = start + timedelta(days=i)
        if "2026-12-01" <= str(d) <= "2027-01-31":
            _require((str(d) in published) == (d.weekday() < 5 and str(d) not in _CLOSED))
    previous = [d for d in days if d < str(today)][-30:]
    _require(previous and (today-_date(previous[-1])).days <= 7)
    return previous


def _read_projection(doc, now):
    _require(set(doc) == set(_FEED) | {"grant", "asOf", "calendar", "listings"})
    _require(all(type(doc[k]) is type(v) and doc[k] == v for k, v in _FEED.items()))
    today = _oslo_day(now)
    grant = doc["grant"]
    _require(set(grant) == {"id", "validFrom", "validUntil", "privatePaper", "derivedRetention"})
    _require(grant["id"] == "xosl-private-paper-v1" and grant["privatePaper"] is True
             and grant["derivedRetention"] is True
             and _date(grant["validFrom"]) <= today <= _date(grant["validUntil"]))
    # A service stamp follows invocation. Never grant that latency allowance
    # to the trade or its first verified acquisition.
    as_of = _utc(doc["asOf"])
    _require(now - timedelta(minutes=5) <= as_of <= now + timedelta(seconds=60)
             and _oslo_day(as_of) == today)
    window = _sessions(doc["calendar"], today)
    histories, proofs = {}, {}
    _require(type(doc["listings"]) is list and len(doc["listings"]) == len(_OSLO))
    for item in doc["listings"]:
        _require(set(item) == {"listingId", "isin", "observations"})
        key, rows = item["listingId"], item["observations"]
        _require(key in _OSLO and _OSLO[key] == item["isin"] and key not in histories)
        _require(type(rows) is list and len(rows) <= len(window))
        _require(not rows or [r["date"] for r in rows] == window[-len(rows):])
        histories[key] = rows
        for row in rows:
            _require(set(row) == {"date", "lastTradePrice", "lastTradeAt", "observedAt",
                                  "sourceSha256", "observedEligibleTrades"})
            day, price, source = row["date"], row["lastTradePrice"], row["sourceSha256"]
            _require(re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", price) and Decimal(price) > 0)
            _require(type(row["observedEligibleTrades"]) is int and row["observedEligibleTrades"] > 0)
            _require(re.fullmatch(r"[0-9a-f]{64}", source))
            trade, seen = _utc(row["lastTradeAt"]), _utc(row["observedAt"])
            clock = _oslo_time(trade).time()
            # Regular XOSL cash session, including the closing auction.
            _require((9, 0, 0, 0) <= (clock.hour, clock.minute, clock.second, clock.microsecond)
                     <= (16, 30, 0, 0))
            idx = window.index(day)
            next_day = _date(window[idx+1]) if idx+1 < len(window) else today
            _require(day == str(_oslo_day(trade)) and trade <= seen <= min(now, as_of)
                     and _date(day) < _oslo_day(seen) <= next_day)
            _require(proofs.setdefault(day, (source, seen)) == (source, seen))
    _require(proofs and len({k for k, _ in proofs.values()}) == len(proofs))
    return window, histories, doc["calendar"], max(now, as_of)


def _paper_day(prior, histories, window, calendar, now, *, basis="unadjusted_last_trade"):
    official = basis == "official_close"
    _require(official or basis == "unadjusted_last_trade")
    _require(not prior or prior["basis"] == basis)
    price_key = "close" if official else "lastTradePrice"

    def eligible(key, when):
        if official:
            return when < _close_times(window[-1])[0]
        return _utc(histories[key][-1]["lastTradeAt"]) > when

    session = window[-1]
    counts = {s: len(rows) for s, rows in histories.items()}
    # Store fingerprints rather than retaining 30 copies of the observations.
    fingerprints = {s: {r["date"]: _digest(r) for r in rows} for s, rows in histories.items()}
    if prior:
        before = prior["calendar"]
        start = max(before["from"], calendar["from"])
        end = min(before["through"], calendar["through"])
        _require(start <= prior["session"] <= end)
        _require([d for d in before["sessions"] if start <= d <= end] ==
                 [d for d in calendar["sessions"] if start <= d <= end])
        last = prior["session"]
        _require(now >= _utc(prior["decisionAt"]))
        if last < session:
            following = next(d for d in calendar["sessions"] if d > last)
            if following < session:
                from ..benchmark import PaperGap
                raise PaperGap(_date(following))
        _require(last in window[-2:])
        if session == last:
            _require(prior["proofs"] == fingerprints)
            return None
        for s, old in prior["proofs"].items():
            _require(len(fingerprints[s]) >= len(old))
            for day, digest in old.items():
                if day >= window[0]:
                    _require(fingerprints[s].get(day) == digest)
    current = dict(mode="paper", currency="NOK", basis=basis,
                   session=session, decisionAt=now.isoformat(), readiness=counts,
                   calendar=calendar, proofs=fingerprints, signals={}, fills=[], pending={},
                   cash=_INITIAL_NOK, cashBenchmark=_INITIAL_NOK, equity=_INITIAL_NOK,
                   holdings={}, benchmark=None, halted=False, costs=0)
    # No corporate-action feed. Quarantine large unexplained jumps instead
    # of treating a possible split as profit or an entry/exit signal.
    for rows in histories.values():
        values = [Decimal(r[price_key]) for r in rows]
        _require(all(abs(b-a) < a * Decimal(".25") for a, b in zip(values, values[1:])))

    if min(counts.values()) < 30:
        return current
    prices = {s: Decimal(rows[-1][price_key]) for s, rows in histories.items()}
    pending = prior.get("pending", {})
    holdings = dict(prior.get("holdings", {}))
    cash = Decimal(str(prior.get("cash", _INITIAL_NOK)))
    costs = Decimal(str(prior.get("costs", 0)))
    benchmark = prior.get("benchmark")
    current["basketDecisionAt"] = current["decisionAt"]
    ready_before = bool(prior.get("signals"))
    if ready_before:
        # Settlement cannot use an already-observed or same-session trade.
        # A late first decision holds over to the next eligible mark.
        current["basketDecisionAt"] = prior["basketDecisionAt"]
        when = _utc(current["basketDecisionAt"])
        if not benchmark and all(eligible(s, when) for s in _OSLO):
            benchmark = _benchmark_start(prices)
        for s, order in pending.items():
            if not benchmark or not eligible(s, _utc(order["decisionAt"])):
                current["pending"][s] = order
                continue
            qty = order["quantity"]
            buying = order["side"] == "buy"
            raw = prices[s] * qty
            slip = raw * Decimal(".001")
            gross = raw + slip if buying else raw - slip
            fee = gross * Decimal(".001")
            if buying:
                _require(s not in holdings and gross + fee <= min(cash, Decimal(10_000)))
                holdings[s] = qty
                cash -= gross + fee
            else:
                _require(holdings.pop(s) == qty)
                cash += gross - fee
            costs += slip + fee
            current["fills"].append(dict(listingId=s,
                                         tradeAt=(_close_times(session)[1] if official else histories[s][-1]["lastTradeAt"]),
                                         price=float(gross / qty),
                                         fee=float(fee), slippage=float(slip), **order))

    equity = cash + sum(q * prices[s] for s, q in holdings.items())
    if benchmark:
        benchmark["equity"] = float(Decimal(str(benchmark["cash"])) + sum(
            q * prices[s] for s, q in benchmark["holdings"].items()))
    current.update(cash=float(cash), equity=float(equity), costs=float(costs),
                   holdings=holdings, benchmark=benchmark)
    peak = max(prior.get("peak", _INITIAL_NOK), current["equity"])
    current["peak"] = peak
    # Loss stop on the simulated account, including unrealised losses.
    current["halted"] = current["equity"] <= peak * .95
    current["reasons"] = {}
    if current["halted"]:
        current["pending"].clear()
    else:
        for s in _OSLO:
            if s in current["pending"]:
                current["signals"][s] = "hold"
                current["reasons"][s] = "awaiting_eligible_mark"
                continue
            values = [Decimal(r[price_key]) for r in histories[s]]
            fast = sum(values[-10:]) * 3
            slow = sum(values)
            held = holdings.get(s, 0)
            qty = held if held else int(cash * Decimal(".02") / prices[s])
            action = "hold"
            if qty and fast > slow and not held:
                action = "buy"
            elif fast < slow and held:
                action = "sell"
            current["signals"][s] = action
            current["reasons"][s] = (
                "fast_above_flat" if action == "buy" else
                "fast_below_held" if action == "sell" else
                "averages_equal" if fast == slow else
                "already_held" if held else
                "below_one_share" if fast > slow else "already_flat")
            if action != "hold":
                current["pending"][s] = {"side": action, "quantity": qty,
                                         "decisionAt": current["decisionAt"]}
    return current


def _benchmark_start(prices):
    # Equal NOK allocations, whole shares and identical adverse costs.
    cash = Decimal(_INITIAL_NOK)
    unit = {s: p * Decimal("1.001") ** 2 for s, p in prices.items()}
    holdings = {s: int(cash / len(prices) / p) for s, p in unit.items()}
    cash -= sum(holdings[s] * unit[s] for s in prices)
    return {"cash": float(cash), "holdings": holdings}


def _close_calendar(*, legacy=False):
    start = date(2026, 11, 13)
    end = date(2027, 1, 31) if legacy else _CLOSE_END
    days = (start + timedelta(days=i) for i in range((end-start).days+1))
    return {"from": str(start), "through": str(end),
            "id": "xosl-winter-2026-close" if legacy else "xosl-cash-2027-close",
            "sessions": [str(d) for d in days if d.weekday() < 5 and str(d) not in _CLOSED]}


def _close_times(day):
    # Model timestamps, not exchange prints. Keep the original 14:00 local
    # order cutoff. On the 13:10 CET half-day require orders before noon.
    d = _date(day)
    _require(date(2026, 11, 13) <= d <= _CLOSE_END and d.weekday() < 5 and day not in _CLOSED)
    noon = _utc(day + "T12:00:00Z")
    offset = _oslo_time(noon) - noon
    early = day == "2027-03-24"
    cutoff = noon - offset + timedelta(hours=0 if early else 2)
    mark = noon - offset + timedelta(minutes=70 if early else 270)
    return cutoff, mark.strftime("%Y-%m-%dT%H:%M:%SZ")


def _close_projection(body, calendar, now):
    receipt = json.loads(body, object_pairs_hook=_unique)
    _require(set(receipt) == {"raw", "receipt_sha256"})
    grant = dict(id="xosl-official-close-history-v1", validFrom=calendar["from"],
                 validUntil=calendar["through"], privatePaper=True, derivedRetention=True,
                 calendarSha256=_digest(calendar), instruments=_OSLO)
    checked = validate_oslo_history(**receipt, calendar=calendar, grant=grant, now=now)
    _require(checked["status"] == "ready")
    batch = json.loads(receipt["raw"], object_pairs_hook=_unique)
    for item in batch["listings"]:
        stamp = _utc(item["retrievedAt"])
        _require(_oslo_day(now) == _oslo_day(stamp) and timedelta(0) <= now-stamp <= timedelta(minutes=5))
    # Only the session and price are immutable across repeated downloads.
    rows = {s: [{"date": day, "close": str(Decimal(str(prices[s])).normalize())}
                for day, prices in checked["warmup"]] for s in _OSLO}
    return rows, checked["receiptSha256"]


async def _advance_official(db, now, fetch, prior, clock):
    calendar = _close_calendar()
    today = _oslo_day(now)
    _require(date(2026, 12, 29) <= today <= _CLOSE_END)
    window = _sessions(calendar, today)
    if prior:
        _require(prior["calendar"] in (calendar, _close_calendar(legacy=True))
                 and set(prior["proofs"]) == set(_OSLO))
        _require(_utc(prior["decisionAt"]) <= now and prior["session"] <= window[-1])
        if prior["session"] == window[-1]:
            return None
        if prior["session"] != window[-2]:
            from ..benchmark import PaperGap
            raise PaperGap(_date(next(d for d in calendar["sessions"] if d > prior["session"])))
    # Claim before network I/O. A timeout never causes a second provider batch.
    claim = await db.prepare("INSERT OR IGNORE INTO stock_attempt(day) VALUES(?)").bind(str(today)).run()
    _require(claim.meta.changes == 1)
    from ..benchmark import read_paper_feed
    body = await read_paper_feed(fetch, "https://stock.internal/v1/xosl/closes", 160_000, stock=True)
    decision = clock()
    _require(decision.tzinfo == timezone.utc and now <= decision <= now + timedelta(minutes=5)
             and _oslo_day(decision) == today)
    histories, receipt = _close_projection(body, calendar, decision)
    state = _paper_day(prior, histories, window, calendar, decision, basis="official_close")
    state["closeReceipt"] = receipt
    return state


async def advance_stock_trial(db, now, fetch, *, official=False, clock=lambda: datetime.now(timezone.utc)):
    """One private D1 CAS. Provision stock_trial(id=1, envelope='{}') separately.

    The caller must supply the dedicated STOCK_SOURCE service and STOCK_DB.
    Receipts remain private. Only a status string leaves this function.
    """
    from ..benchmark import PaperGap, TemporaryPaperSource, read_paper_feed

    try:
        _require(now.tzinfo == timezone.utc and db is not None and callable(fetch))
        raw = await db.prepare("SELECT envelope FROM stock_trial WHERE id=1").first("envelope")
        _require(isinstance(raw, str) and len(raw) <= 850_000)
        data = json.loads(raw, object_pairs_hook=_unique)
        if raw == "{}":
            prior, log = {}, []
        else:
            prior, log = data["state"], data["log"]
            _require(data["version"] == 1 and _digest([prior, log]) == data["digest"]
                     and log and log[-1]["session"] == prior["session"])
            if prior["halted"]:
                return "halted"

        _require(type(official) is bool)
        basis = "official_close" if official else "unadjusted_last_trade"
        _require(not prior or (prior["basis"] == basis and all(r["basis"] == basis for r in log)))
        if official:
            state = await _advance_official(db, now, fetch, prior, clock)
        else:
            body = await read_paper_feed(fetch, _STOCK_SOURCE, 120_000, stock=True)
            window, histories, calendar, decision = _read_projection(json.loads(body, object_pairs_hook=_unique), now)
            state = _paper_day(prior, histories, window, calendar, decision)
        if state is None:
            return "duplicate"
        log.append({k: v for k, v in state.items() if k not in ("proofs", "calendar")})
        saved = _json(dict(version=1, state=state, log=log, digest=_digest([state, log])))
        _require(len(saved) <= 850_000)
        result = await db.prepare(
            "UPDATE stock_trial SET envelope=? WHERE id=1 AND envelope=?"
        ).bind(saved, raw).run()
        _require(result.meta.changes == 1)
        return "halted" if state["halted"] else "recorded"
    except (TemporaryPaperSource, PaperGap):
        raise
    except Exception:
        raise ValueError("Stock paper trial unavailable") from None


def official_close_history(snapshots, *, calendar, grant, now):
    """Offline warm-up candidate from separately approved Stockwatch close files.

    The caller supplies trusted policy and reviewed calendar independently of
    the files. Only a contiguous suffix ending on the previous Oslo session
    can seed indicators. Never translate closes into trades or fill orders.
    """
    _require(isinstance(now, datetime) and now.utcoffset() == timedelta(0))
    today = _oslo_day(now)
    if grant is None:
        return {"status": "rights_required"}
    _require(type(grant) is dict and set(grant) == {
        "id", "validFrom", "validUntil", "privatePaper", "derivedRetention",
        "calendarSha256", "instruments"})
    _require(grant["id"] == "xosl-official-close-history-v1"
             and grant["privatePaper"] is True and grant["derivedRetention"] is True
             and grant["calendarSha256"] == _digest(calendar)
             and grant["instruments"] == _OSLO)
    first = _date(grant["validFrom"])
    _require(first <= today <= _date(grant["validUntil"]))
    window = _sessions(calendar, today)
    allowed = [d for d in calendar["sessions"] if str(first) <= d < str(today)][-120:]
    _require(type(snapshots) is list and len(snapshots) <= 120)
    collected = {k: {} for k in _OSLO}
    seen = set()
    for raw in snapshots:
        _require(type(raw) is str and len(raw) <= 1000000)
        doc = json.loads(raw, object_pairs_hook=_unique)
        _require(type(doc) is dict and type(doc.get("schemaVersion")) is int
                 and doc["schemaVersion"] == 1 and doc.get("source") == "Euronext"
                 and doc.get("sourceUrl") == "https://live.euronext.com/"
                 and type(doc.get("rows")) is list and len(doc["rows"]) <= 2000)
        session = doc["session"]
        generated = _utc(doc["generated"])
        _require(session in allowed and session not in seen and generated <= now
                 and _oslo_day(generated) >= _date(session) and _oslo_day(generated) >= first)
        # Conservative same-day cutoff, including early-close sessions.
        _require(_oslo_day(generated) > _date(session) or _oslo_time(generated).hour >= 17)
        seen.add(session)
        listed = set()
        for row in doc["rows"]:
            _require(type(row) is dict)
            key = row.get("listingId")
            if key not in _OSLO:
                _require(row.get("isin") not in _OSLO.values() or row.get("mic") != "XOSL")
                continue
            _require(key not in listed)
            listed.add(key)
            isin = _OSLO[key]
            _require(row["isin"] == isin and row["mic"] == "XOSL" and row["currency"] == "NOK"
                     and row["sourceUrl"] == f"https://live.euronext.com/en/product/equities/{isin}-XOSL"
                     and not ({"lastTradeAt", "lastTradePrice", "officialClose", "sourceWindow"} & set(row))
                     and row.get("priceStatus", "fresh") in ("fresh", "retained"))
            # Older retained observations and embedded 'previous' values never fill a gap.
            if row["date"] != session:
                _require(row.get("priceStatus") == "retained" and _date(row["date"]) < _date(session))
                continue
            value = row["close"]
            _require(type(value) in (int, float) and 0 < value < 1e12)
            collected[key][session] = value
    counts = {}
    for k, history in collected.items():
        counts[k] = 0
        for day in reversed(allowed):
            if day not in history:
                break
            counts[k] += 1
    n = min(counts.values())
    result = dict(status="ready" if n >= 30 else "warming" if n else "incomplete",
                  basis="official_close", expected=window[-1], consecutive=counts)
    if n >= 30:
        result["warmup"] = [(d, {k: collected[k][d] for k in _OSLO}) for d in window]
    return result


def validate_oslo_history(raw, *, receipt_sha256, calendar, grant, now):
    """Private indicator warm-up only. Supply the receipt digest independently
    from a trusted collector. A file cannot attest to its own provenance.
    """
    if grant is None:
        return {"status": "rights_required"}
    try:
        _require(type(now) is datetime and now.utcoffset() == timedelta(0))
        today = _oslo_day(now)
        _require(date(2026, 12, 29) <= today <= _CLOSE_END)
        days = _sessions(calendar, today)
        # The original calendar check only covers Dec/Jan. Check November too.
        expected = []
        day = date(2026, 11, 13)
        while day < today:
            if day.weekday() < 5 and str(day) not in _CLOSED:
                expected.append(str(day))
            day += timedelta(days=1)
        _require(len(days) == 30 and days == expected[-30:])
        _require(type(raw) is str and 0 < len(raw) <= 131072
                 and hashlib.sha256(raw.encode()).hexdigest() == receipt_sha256)
        batch = json.loads(raw, object_pairs_hook=_unique)
        _require(type(batch) is dict and set(batch) == {"schemaVersion", "basis", "source", "listings"}
                 and type(batch["schemaVersion"]) is int and batch["schemaVersion"] == 1
                 and batch["basis"] == "official_close" and batch["source"] == "Euronext"
                 and type(batch["listings"]) is list and len(batch["listings"]) == len(_OSLO))
        rows = {day: [] for day in days}
        remaining = dict(_OSLO)
        times = []
        for item in batch["listings"]:
            _require(type(item) is dict and set(item) == {"listingId", "isin", "mic", "currency",
                                                         "sourceUrl", "retrievedAt", "observations"})
            key = item["listingId"]
            isin = remaining.pop(key)
            url = (f"https://live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{isin}-XOSL?format=csv"
                   f"&decimal_separator=.&date_form=d/m/Y&op=&adjusted=&base100=&startDate={days[0]}&endDate={days[-1]}")
            _require(item["isin"] == isin and item["mic"] == "XOSL" and item["currency"] == "NOK"
                     and item["sourceUrl"] == url)
            stamp = _utc(item["retrievedAt"])
            local = _oslo_time(stamp)
            _require(stamp <= now and (str(local.date()) > days[-1] or
                                      (str(local.date()) == days[-1] and local.hour >= 17)))
            times.append(stamp)
            observations = item["observations"]
            _require(type(observations) is list and len(observations) == len(days))
            for day, mark in zip(days, observations):
                _require(type(mark) is dict and set(mark) == {"date", "close"} and mark["date"] == day)
                rows[day].append(dict(listingId=key, isin=isin, mic="XOSL", currency="NOK", date=day,
                                      close=mark["close"],
                                      sourceUrl=f"https://live.euronext.com/en/product/equities/{isin}-XOSL"))
        # All sessions become available together, never at a fictional earlier time.
        generated = max(times).isoformat()
        snapshots = [_json(dict(schemaVersion=1, source="Euronext", sourceUrl="https://live.euronext.com/",
                                session=day, generated=generated, rows=rows[day])) for day in days]
        result = official_close_history(snapshots, calendar=calendar, grant=grant, now=now)
        _require(result["status"] == "ready" and len(result["warmup"]) == 30)
        return dict(result, availableAt=generated, receiptSha256=receipt_sha256)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError, AttributeError):
        raise ValueError("Ineligible Oslo close history") from None
