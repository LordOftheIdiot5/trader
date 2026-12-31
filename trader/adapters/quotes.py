"""Stock prices with no account, no key and no KYC.

Alpaca gates API access behind account verification, which is a real obstacle
if you only want to watch a paper strategy think. This uses Yahoo's public
chart endpoint instead - the same source stockwatch already runs on, so the
ticker conventions carry over:

    EQNR.OL   Oslo          VOLV-B.ST  Stockholm
    SAP.DE    XETRA         MC.PA      Paris
    SHEL.L    London        NOVO-B.CO  Copenhagen
    NOKIA.HE  Helsinki      AAPL       US (no suffix)

Prices are delayed by roughly fifteen minutes on most venues. That is fine for
a strategy on a five-minute tick and useless for anything faster - if you ever
want intraday precision this is the piece to replace, not the engine.

Stdlib only, deliberately: this is the one component that has to work on a
fresh VPS before anything else is configured.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

ENDPOINT = "https://query1.finance.yahoo.com/v8/finance/chart/"
# Yahoo refuses requests without a plausible user agent.
USER_AGENT = "Mozilla/5.0 (compatible; trader/1.0; +https://trader.nordl.dev)"
TIMEOUT = 20


class YahooQuotes:
    """Last price per ticker, cached briefly.

    The cache is not an optimisation so much as manners: a strategy watching
    six symbols on a fast loop would otherwise hit a free public endpoint six
    times a tick and get itself rate limited.
    """

    def __init__(self, cache_seconds: float = 30.0) -> None:
        self.cache_seconds = cache_seconds
        self._cache: dict[str, tuple[float, float]] = {}

    def _fetch(self, ticker: str) -> float:
        url = f"{ENDPOINT}{urllib.parse.quote(ticker)}?range=1d&interval=1m"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = json.loads(response.read())

        result = (payload.get("chart") or {}).get("result")
        if not result:
            error = (payload.get("chart") or {}).get("error")
            raise ValueError(f"Yahoo has no data for {ticker}: {error}")

        meta = result[0].get("meta") or {}
        price = meta.get("regularMarketPrice")
        if not price:
            # Outside trading hours some tickers only carry a previous close.
            price = meta.get("previousClose")
        if not price or float(price) <= 0:
            raise ValueError(f"Yahoo returned no usable price for {ticker}")
        return float(price)

    def last_price(self, ticker: str) -> float:
        now = time.monotonic()
        cached = self._cache.get(ticker)
        if cached and now - cached[0] < self.cache_seconds:
            return cached[1]
        price = self._fetch(ticker)
        self._cache[ticker] = (now, price)
        return price

    # So this can be handed straight to PaperVenue as a price_source.
    def __call__(self, ticker: str) -> float:
        return self.last_price(ticker)


def _research_time(value):
    from datetime import datetime, timedelta

    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected a UTC timestamp")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("Expected a UTC timestamp")
    return stamp


def _market_ratios(observations, expected, as_of):
    """Use only paired Alchemy history columns, independent of the price feed.

    Missing or invalid optional evidence suppresses the affected ratio. A zero
    reported volume is meaningful, but a zero denominator is not.
    """
    import math
    from datetime import timedelta

    def number(n):
        return type(n) in (int, float) and 0 <= n < 1e30

    def ratio(numerator, denominator):
        if numerator is None or not denominator:
            return None
        value = numerator / denominator
        return value if math.isfinite(value) else None

    seen = {}
    for row in observations:
        if not isinstance(row, dict):
            raise ValueError("Expected a historical record")
        key = (row.get("asset_id"), row.get("utc_day"))
        if key not in expected:
            continue
        if key in seen:
            raise ValueError("Duplicate historical record")
        symbol, price, midnight = expected[key]
        received = _research_time(row.get("received_at"))
        if (row.get("symbol") != symbol or row.get("currency") != "USD"
                or not number(row.get("price")) or row["price"] != price
                or _research_time(row.get("observed_at")) != midnight
                or not midnight <= received <= as_of):
            raise ValueError("Ineligible historical record")
        seen[key] = tuple(row.get(k) if number(row.get(k)) else None
                          for k in ("volume", "market_cap"))

    def measures(asset):
        def record(offset):
            key = (asset, (as_of.date() - timedelta(days=offset)).isoformat())
            return seen.get(key, (None, None))

        volume, cap = record(0)
        history = [record(i)[0] for i in range(1, 21)]
        mean = None if None in history else math.fsum(history) / 20
        return ratio(volume, mean), ratio(volume * 100 if volume is not None else None, cap)

    return measures


def crypto_research(doc, *, as_of, observations=()):
    """Offline diagnostics on the 30 complete UTC days known at as_of.

    Use the Nordl snapshot and optionally same-day Alchemy history records
    (utc_day is the midnight following the close). No orders or ledger access.
    Volatility is the population deviation of 29 daily simple returns.
    Drawdowns are positive losses from running highs. Breadth counts assets
    whose ten-day mean exceeds the thirty-day mean.
    """
    import math
    import statistics
    from datetime import datetime, timedelta, timezone

    from ..benchmark import _TRIAL, _daily_closes

    if (not isinstance(as_of, datetime) or as_of.utcoffset() != timedelta(0)
            or not isinstance(doc, dict) or type(doc.get("schemaVersion")) is not int
            or doc["schemaVersion"] != 1 or doc.get("interval") != "1d"):
        raise ValueError("Expected a dated daily snapshot and UTC cutoff")
    generated = _research_time(doc.get("generatedAt"))
    if generated > as_of or generated.date() != as_of.date():
        raise ValueError("Snapshot unavailable at cutoff")
    marks, window = _daily_closes(doc, as_of.date())
    expected = {}
    for asset, symbol in _TRIAL.items():
        for day in window:
            midnight = datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc)
            expected[asset, midnight.date().isoformat()] = symbol, marks[day][symbol + "/USD"], midnight

    ratios = _market_ratios(observations, expected, as_of)
    assets = {}
    breadth = 0
    for asset, symbol in _TRIAL.items():
        prices = [marks[day][symbol + "/USD"] for day in window]
        fast, slow = math.fsum(prices[-10:]) / 10, math.fsum(prices) / 30
        breadth += fast > slow
        daily = [(b / a - 1) * 100 for a, b in zip(prices, prices[1:])]
        if not all(map(math.isfinite, daily)):
            raise ValueError("Unrepresentable daily return")
        peak = worst = 0
        for price in prices:
            peak = max(peak, price)
            current = (1 - price / peak) * 100
            worst = max(worst, current)
        relative, turnover = ratios(asset)
        assets[symbol] = dict(trend_pct=(fast / slow - 1) * 100,
                              volatility_pct=statistics.pstdev(daily),
                              drawdown_pct=worst, current_drawdown_pct=current,
                              relative_volume=relative, turnover_pct=turnover)
    return dict(mode="research_only", through=window[-1].isoformat(), breadth=breadth, assets=assets)


def committed_crypto_inputs(ledger, rows, as_of):
    """Join only matching stored rows. A backfill may describe today's trend
    without being evidence of what a historical simulation could have seen.
    Call only after the owner reader has validated and replayed this ledger.
    """
    from datetime import date, datetime, timedelta, timezone
    from ..benchmark import _TRIAL, Mark

    _, warm, days = json.loads(ledger)
    records = [(day, None, json.loads(values)) for day, values in warm]
    records.extend((day, _research_time(at), json.loads(values)) for day, at, values, _ in days)
    if not isinstance(rows, (list, tuple)) or len(rows) > 2000:
        raise ValueError("Expected bounded stored daily rows")
    known = {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError("Unknown archive format")
        key = row.get("asset_id")
        if key not in _TRIAL:
            if row.get("symbol") in _TRIAL.values():
                raise ValueError("Conflicting asset")
            continue
        label = row["utc_day"]
        if label != date.fromisoformat(label).isoformat() or (key, label) in known:
            raise ValueError("Repeated or ambiguous day")
        known[key, label] = row

    tickers = tuple(s+"/USD" for s in _TRIAL.values())
    prices = {a: dict(symbol=s, days=[]) for a, s in _TRIAL.items()}
    observations, complete, timely = [], 0, []
    for day, decision, values in records:
        midnight = datetime.combine(date.fromisoformat(day)+timedelta(days=1),
                                    datetime.min.time(), timezone.utc)
        label = str(midnight.date())
        batch = []
        paired = True
        for (asset, symbol), ticker in zip(_TRIAL.items(), tickers):
            price = values[ticker]
            bar = dict(day=day, close=price, asOf=label+"T00:00:00Z")
            prices[asset]["days"].append(bar)
            prices[asset]["latest"] = bar
            match = known.get((asset, label))
            if match is None:
                paired = False
                continue
            seen = _research_time(match["received_at"])
            if (not midnight <= seen <= as_of or _research_time(match["observed_at"]) != midnight
                    or match["currency"] != "USD" or match["symbol"] != symbol
                    or type(match["price"]) not in (float, int) or match["price"] != price):
                raise ValueError("Archive and paper marks disagree")
            observations.append(match)
            if seen.date() == midnight.date() and (decision is None or seen <= decision):
                batch.append(Mark(ticker, price, midnight, seen))
        # Never bridge gaps or use an older, better-performing window.
        complete = complete + 1 if paired else 0
        if len(batch) == len(tickers):
            timely.append((decision, tuple(batch)))
        else:
            timely.clear()
    snapshot = dict(provider="Alchemy Prices API", schemaVersion=1, currency="USD", interval="1d",
                    generatedAt=records[-1][1].isoformat(), assets=prices)
    trends = crypto_research(snapshot, as_of=as_of, observations=observations)
    return trends, complete, timely, tickers


def volume_confirmations(ledger, rows, as_of):
    """Research only. Require at least the previous 20-day average volume.

    Use a replay-validated ledger. Missing or untimely evidence cannot be
    scored as weak volume. These flags apply to entries only.
    """
    from datetime import timedelta
    from ..benchmark import _TRIAL

    _, _, timely, _ = committed_crypto_inputs(ledger, rows, as_of)
    archive = {(r["asset_id"], r["utc_day"]): r for r in rows if r.get("asset_id") in _TRIAL}
    result = {}
    for i, (decision, marks) in enumerate(timely):
        if decision is None or i < 20:
            continue
        observed = marks[0].observed
        if decision > as_of or decision.date() != observed.date():
            raise ValueError("Invalid decision time")
        expected = {}
        for offset, (_, batch) in enumerate(timely[i-20:i+1]):
            for (asset, symbol), mark in zip(_TRIAL.items(), batch):
                if (mark.observed != observed - timedelta(days=20-offset)
                        or mark.symbol != symbol + "/USD" or mark.available > decision):
                    raise ValueError("Mismatched volume window")
                expected[asset, str(mark.observed.date())] = symbol, mark.price, mark.observed
        ratios = _market_ratios((archive[key] for key in expected), expected, decision)
        flags = {}
        for asset, symbol in _TRIAL.items():
            relative, turnover = ratios(asset)
            flags[symbol + "/USD"] = (None if relative is None or turnover is None
                                     else relative >= 1 and turnover > 0)
        result[str(observed.date() - timedelta(days=1))] = flags
    return result


def alchemy_paper_quotes(raw, *, source, received_at, now, decision_at, previous):
    """Order-specific eligibility. Only the polling adapter can read marks without an order."""
    if decision_at is None:
        raise ValueError("Expected paper order time")
    return _alchemy_marks(raw, source=source, received_at=received_at, now=now,
                          decision_at=decision_at, previous=previous)


def _alchemy_marks(raw, *, source, received_at, now, decision_at, previous, on_rejection=None):
    """Validate one private Alchemy by-symbol response. No network or account access.

    The trusted caller stamps the transport and UTC receipt outside the payload,
    and supplies the persisted latest observation watermark per symbol (empty
    only on first use). Advance those watermarks atomically with paper state.
    This is an indicative USD mark, never an executable exchange quote.
    """
    import re
    from datetime import datetime, timedelta, timezone
    from decimal import Decimal

    def check(ok, reason="invalid-marks"):
        if not ok:
            if on_rejection is not None:
                on_rejection(reason)
            raise ValueError("Ineligible paper quote batch")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            check(key not in result)
            result[key] = value
        return result

    def utc(value):
        check(isinstance(value, str) and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)", value))
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    check(source == "alchemy" and isinstance(raw, str) and 0 < len(raw) <= 32768)
    check(all(isinstance(t, datetime) and t.tzinfo == timezone.utc
              for t in (received_at, now)))
    check(received_at <= now)
    if decision_at is not None:
        check(isinstance(decision_at, datetime) and decision_at.tzinfo == timezone.utc and decision_at < received_at)
    try:
        doc = json.loads(raw, object_pairs_hook=unique)
    except (RecursionError, ValueError):
        raise ValueError("Malformed paper quote batch") from None
    assets = ("BTC", "ETH", "SOL", "XRP")
    check(isinstance(previous, dict) and (not previous or
          set(previous) == {a + "/USD" for a in assets}))
    check(isinstance(doc, dict) and set(doc) == {"data"} and
          isinstance(doc["data"], list) and len(doc["data"]) == len(assets))
    result = {}
    for item in doc["data"]:
        check(isinstance(item, dict) and set(item) <= {"symbol", "prices", "error"}
              and item.get("error") is None and item.get("symbol") in assets)
        symbol = item["symbol"] + "/USD"
        prices = item.get("prices")
        check(symbol not in result and isinstance(prices, list) and len(prices) == 1)
        row = prices[0]
        check(isinstance(row, dict) and set(row) == {"currency", "value", "lastUpdatedAt"}
              and row["currency"] == "USD")
        price = row["value"]
        check(isinstance(price, str) and re.fullmatch(
            r"(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,18})?", price) and Decimal(price) > 0)
        observed = utc(row["lastUpdatedAt"])
        check(decision_at is None or decision_at < observed)
        check(observed <= received_at, "marks-future")
        check(now - observed <= timedelta(seconds=120), "marks-stale")
        if previous:
            check(utc(previous[symbol]) < observed, "marks-nonadvancing")
        result[symbol] = dict(symbol=symbol, price=price, source=source,
                              observed_at=observed.isoformat(), received_at=received_at.isoformat())
    return tuple(result[a + "/USD"] for a in assets)

INTRADAY_JOURNAL_SCHEMA = """CREATE TABLE IF NOT EXISTS intraday_journal(
 minute INTEGER PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)))"""


INTRADAY_SCHEMA = """CREATE TABLE intraday (
 id INTEGER PRIMARY KEY CHECK(id=1), mode TEXT NOT NULL DEFAULT 'off',
 minute INTEGER NOT NULL DEFAULT -1, samples INTEGER NOT NULL DEFAULT 0,
 diagnostics TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'idle',
 checkpoint TEXT NOT NULL DEFAULT 'null')"""


async def intraday_tick(env, clock):
    """Claim one UTC minute before the single private request. Never retry a billable fetch.

    Start with one row in mode 'check' and the PaperPriceCheck binding. After
    verification an operator switches the binding to PaperPriceFeed and the
    row to 'paper'. Disable by setting mode='off'. No daily ledger access.
    """
    import asyncio
    import math
    from datetime import datetime, timezone, timedelta
    from ..strategy import intraday_report, intraday_step
    db = env.INTRADAY_DB
    start = clock()
    if start.tzinfo != timezone.utc:
        raise ValueError("Expected UTC")
    minute = int(start.timestamp() // 60)
    row = await db.prepare(
        "UPDATE intraday SET minute=?, status='checking', samples=samples+(mode='check') "
        "WHERE id=1 AND minute<? AND (mode='paper' OR (mode='check' AND samples<3)) "
        "RETURNING json_array(mode,diagnostics,checkpoint) AS prior"
    ).bind(minute, minute).first("prior")
    # D1 first() returns JS null when no minute was claimed. Pyodide can
    # represent that with a distinct sentinel instead of Python None.
    if row is None or type(row).__name__ == "JsNull":
        return "idle"
    mode, diagnostics, saved = json.loads(row)
    async def stop(status):
        write = await db.prepare("UPDATE intraday SET status=?, mode=CASE WHEN ?='blocked' THEN 'off' "
                         "ELSE mode END WHERE id=1 AND minute=? AND mode=?").bind(
                             status, status, minute, mode).run()
        # Always commit the quota stop first, even during journal outages.
        if mode == "paper" and write.meta.changes == 1:
            await db.prepare("INSERT INTO intraday_journal VALUES (?,?,?)").bind(
                minute, status, json.dumps({"started": start.isoformat()})).run()
        return "blocked" if status == "blocked" else "unavailable"

    async def request():
        response = await env.PRICES.fetch("https://prices.internal/v1/marks", redirect="error")
        if response.status in (401, 403, 429):
            return "blocked", None
        if getattr(response, "redirected", True):
            return "redirect", None
        if response.status == 200:
            return None, await response.text()
        if mode == "paper" and response.status == 503:
            # PaperPriceFeed deliberately groups stale and future marks.
            # Only its fixed one-key envelopes can refine a generic refusal.
            # Retain key pairs so duplicate keys cannot become a valid code.
            try:
                raw = await response.text()
                if isinstance(raw, str) and len(raw) <= 256 and raw.isascii():
                    failure = json.loads(raw, object_pairs_hook=list)
                    for code, reason in (("ineligible", "feed-age"),
                                         ("unavailable", "feed-unavailable"),
                                         ("not-configured", "not-configured")):
                        if failure == [("status", code)]:
                            return reason, None
            except ValueError:
                pass
            return "service-http", None
        if mode == "check" and response.status == 503:
            # Only fixed private codes can reach D1. Never copy error text,
            # provider payloads or unknown status strings into the ledger.
            raw = await response.text()
            if isinstance(raw, str) and len(raw) <= 256:
                try:
                    failure = json.loads(raw)
                except ValueError:
                    failure = None
                for code in ("not-configured", "transport", "provider-http",
                             "invalid-payload", "invalid-quote", "future", "stale"):
                    if failure == {"status": code}:
                        return code, None
        return "service-http", None

    stage = "invalid-checkpoint"
    try:
        state = json.loads(saved)
        if state is not None:
            intraday_report(state)
        stage = "binding-transport"
        error, raw = await asyncio.wait_for(request(), 9)
        if error:
            stage = error
            raise ValueError("Unavailable marks")
        received = clock()
        stage = "late-receipt"
        if not start <= received <= start + timedelta(seconds=10):
            raise ValueError("Late receipt")
        stage = "invalid-response"
        if not isinstance(raw, str) or len(raw) > 32768:
            raise ValueError("Invalid response")
        if mode == "check":
            result = json.loads(raw)
            ages = result["ageSeconds"]
            at = datetime.fromisoformat(result["at"])
            if (set(result) != {"ageSeconds", "status", "at"} or
                    result["status"] != "fresh" or at.tzinfo != timezone.utc or
                    not isinstance(ages, dict) or set(ages) != {"BTC", "ETH", "SOL", "XRP"} or
                    any(type(age) not in (float, int) or not math.isfinite(age) for age in ages.values())):
                raise ValueError("Bad diagnostic")
            stage = "diagnostic-age"
            if abs((received-at).total_seconds()) > 10 or any(not 0 <= age <= 120 for age in ages.values()):
                raise ValueError("Bad age")
            stage = "invalid-checkpoint"
            samples = json.loads(diagnostics)
            samples.append(dict(at=at.isoformat(), ages=ages))
            diagnostics = json.dumps(samples[-3:], allow_nan=False)
            status = "checked"
        else:
            # Keep failures local to the same validation pass. Never use
            # exception strings, clock values or instrument data as statuses.
            stage = "invalid-marks"

            def mark_rejection(reason):
                nonlocal stage
                if reason in ("marks-stale", "marks-future", "marks-nonadvancing"):
                    stage = reason

            rows = _alchemy_marks(raw, source="alchemy", now=received,
                                  decision_at=None, received_at=received,
                                  previous=state["observed"] if state else {},
                                  on_rejection=mark_rejection)
            # The engine additionally checks each individual order's decision
            # against its own mark, even inside a complete four-asset batch.
            stage = "paper-state"
            receipt = {"started": start.isoformat()}
            updated = intraday_step(state, rows, received, journal=receipt)
            payload = json.dumps(receipt, separators=(",", ":"), allow_nan=False)
            intraday_report(updated)
            saved = json.dumps(updated, separators=(",", ":"), allow_nan=False)
            if len(saved) > 131072:
                raise ValueError("Checkpoint too large")
            status = "recorded"
    except asyncio.TimeoutError:
        return await stop("timeout")
    except Exception:
        return await stop(stage)
    if mode == "paper":
        # D1 batches are transactional. Guard both operations with the same
        # claim so a late worker cannot append a phantom fill or move state.
        guard = " WHERE id=1 AND mode='paper' AND minute=? AND status='checking' AND checkpoint=?"
        claim = (minute, json.loads(row)[2])
        insert = db.prepare("INSERT INTO intraday_journal SELECT ?,?,? FROM intraday" + guard)
        advance = db.prepare("UPDATE intraday SET checkpoint=?,status=?" + guard)
        statements = [insert.bind(minute, status if "books" in receipt else "duplicate", payload, *claim),
                      advance.bind(saved, status, *claim)]
        import sys
        if sys.platform == "emscripten":
            from pyodide.ffi import to_js
            statements = to_js(statements)
        result = await db.batch(statements)
        if result[0].meta.changes != 1 or result[1].meta.changes != 1:
            raise ValueError("Checkpoint changed")
        return status
    write = await db.prepare("UPDATE intraday SET diagnostics=?,checkpoint=?,status=? "
                             "WHERE id=1 AND mode=? AND minute=? AND checkpoint=?").bind(
                                 diagnostics, saved, status, mode, minute, json.loads(row)[2]).run()
    if write.meta.changes != 1:
        raise ValueError("Checkpoint changed")
    return status
