"""Tests for the no-account stock quote source.

Network is stubbed out. What matters here is the behaviour around a public
endpoint that will, sooner or later, return something unhelpful: an empty
result, a ticker that does not exist, or a price outside trading hours.
"""

from __future__ import annotations

import pytest

from trader.adapters.quotes import YahooQuotes


class Recorder(YahooQuotes):
    """A YahooQuotes whose network call is replaced by a canned answer."""

    def __init__(self, prices=None, error=None, **kwargs):
        super().__init__(**kwargs)
        self._prices = prices or {}
        self._error = error
        self.calls = 0

    def _fetch(self, ticker):
        self.calls += 1
        if self._error:
            raise self._error
        return self._prices[ticker]


class TestCaching:
    def test_a_repeat_within_the_window_does_not_hit_the_network(self):
        # Six symbols on a fast loop would otherwise rate-limit themselves.
        quotes = Recorder({"AAPL": 100.0}, cache_seconds=60)
        assert quotes.last_price("AAPL") == 100.0
        assert quotes.last_price("AAPL") == 100.0
        assert quotes.calls == 1

    def test_zero_cache_always_refetches(self):
        quotes = Recorder({"AAPL": 100.0}, cache_seconds=0)
        quotes.last_price("AAPL")
        quotes.last_price("AAPL")
        assert quotes.calls == 2

    def test_symbols_are_cached_separately(self):
        quotes = Recorder({"AAPL": 100.0, "MSFT": 200.0}, cache_seconds=60)
        assert quotes.last_price("AAPL") == 100.0
        assert quotes.last_price("MSFT") == 200.0
        assert quotes.calls == 2


class TestFailures:
    def test_an_error_propagates_rather_than_returning_zero(self):
        # A zero price would size an enormous order. It must raise.
        quotes = Recorder(error=ValueError("Yahoo has no data for NOPE"))
        with pytest.raises(ValueError, match="no data"):
            quotes.last_price("NOPE")

    def test_a_failure_is_not_cached(self):
        quotes = Recorder(error=ValueError("transient"))
        for _ in range(2):
            with pytest.raises(ValueError):
                quotes.last_price("AAPL")
        assert quotes.calls == 2, "a transient failure must be retried, not memoised"


class TestParsing:
    """Exercises the real _fetch against canned payloads, no network."""

    def _parse(self, monkeypatch, payload):
        import json

        class FakeResponse:
            def read(self):
                return json.dumps(payload).encode()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(
            "urllib.request.urlopen", lambda *a, **k: FakeResponse()
        )
        return YahooQuotes()._fetch("AAPL")

    def test_reads_the_regular_market_price(self, monkeypatch):
        payload = {"chart": {"result": [{"meta": {"regularMarketPrice": 123.45}}]}}
        assert self._parse(monkeypatch, payload) == 123.45

    def test_falls_back_to_previous_close_outside_hours(self, monkeypatch):
        payload = {"chart": {"result": [{"meta": {"previousClose": 99.5}}]}}
        assert self._parse(monkeypatch, payload) == 99.5

    def test_an_empty_result_is_an_error(self, monkeypatch):
        payload = {"chart": {"result": None, "error": {"code": "Not Found"}}}
        with pytest.raises(ValueError, match="no data"):
            self._parse(monkeypatch, payload)

    def test_a_zero_price_is_an_error(self, monkeypatch):
        payload = {"chart": {"result": [{"meta": {"regularMarketPrice": 0}}]}}
        with pytest.raises(ValueError, match="no usable price"):
            self._parse(monkeypatch, payload)


# Offline Alchemy/Nordl fixtures. No YahooQuotes instance or network needed.
def _research_inputs():
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 29, 11, 2, tzinfo=timezone.utc)
    doc = dict(schemaVersion=1, provider="Alchemy Prices API", currency="USD", interval="1d",
               generatedAt=now.isoformat(), assets={})
    extra = []
    for key, sym, prices in [
        ("bitcoin", "BTC", [100] * 20 + [110] * 10),
        ("ethereum", "ETH", [100] * 20 + [80] * 9 + [90]),
        ("solana", "SOL", [100] * 30),
        ("xrp", "XRP", list(range(1, 31))),
        ("bnb", "BNB", list(range(1, 31))),
    ]:
        rows = []
        for i, price in enumerate(prices):
            end = now.date() - timedelta(days=29-i)
            rows.append(dict(day=str(end - timedelta(days=1)), close=price, asOf=f"{end}T00:00:00Z"))
            extra.append(dict(asset_id=key, symbol=sym, currency="USD", price=price,
                              utc_day=str(end), observed_at=f"{end}T00:00:00.000Z",
                              received_at=f"{end}T01:12:03.038Z",
                              volume=200 if i == 29 else 100, market_cap=10000))
        doc["assets"][key] = dict(symbol=sym, latest=rows[-1], days=rows)
    return doc, now, extra


def test_crypto_research_uses_completed_sessions_only(monkeypatch):
    from copy import deepcopy
    from trader.adapters.quotes import crypto_research

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: pytest.fail("network"))
    doc, now, extra = _research_inputs()
    original = deepcopy((doc, extra))
    result = crypto_research(doc, as_of=now, observations=reversed(extra))
    assert (doc, extra) == original
    assert result["mode"] == "research_only"
    assert result["through"] == "2026-12-28"
    assert result["breadth"] == 2
    assets = result["assets"]
    assert set(assets) == {"BTC", "ETH", "SOL", "XRP"}
    assert assets["BTC"]["trend_pct"] == pytest.approx(100 * (110 / (3100/30) - 1))
    assert assets["BTC"]["volatility_pct"] == pytest.approx(10 * (28 ** .5) / 29)
    assert assets["ETH"]["drawdown_pct"] == pytest.approx(20)
    assert assets["ETH"]["current_drawdown_pct"] == pytest.approx(10)
    assert assets["SOL"]["volatility_pct"] == assets["SOL"]["trend_pct"] == 0
    assert assets["XRP"]["drawdown_pct"] == 0
    for asset in assets.values():
        assert asset["relative_volume"] == 2
        assert asset["turnover_pct"] == 2


def test_market_ratios_require_comparable_denominators():
    from trader.adapters.quotes import crypto_research

    doc, now, extra = _research_inputs()
    def btc():
        return crypto_research(doc, as_of=now, observations=extra)["assets"]["BTC"]

    baseline = crypto_research(doc, as_of=now)["assets"]["BTC"]
    assert baseline["relative_volume"] is baseline["turnover_pct"] is None
    extra[8]["volume"] = 500   # just outside the previous 20
    assert btc()["relative_volume"] == 2
    extra[29]["volume"] = 0
    assert btc()["relative_volume"] == btc()["turnover_pct"] == 0
    extra[9]["volume"] = None
    extra[29]["market_cap"] = 0
    assert btc() == baseline
    for row in extra[:29]:
        row["volume"] = 0
    extra[29]["volume"] = 200
    extra[29]["market_cap"] = float("nan")
    assert btc() == baseline


@pytest.mark.parametrize("bad", [
    {"received_at": "2026-12-29T11:02:01Z"}, {"received_at": "2026-12-28T23:59:59Z"},
    {"observed_at": "2026-12-29T12:00:00Z"}, {"symbol": "ETH"}, {"price": 999},
    {"currency": "EUR"}, {"received_at": "2026-12-29T01:30:00"},
])
def test_crypto_research_rejects_unpaired_evidence(bad):
    from trader.adapters.quotes import crypto_research

    doc, now, extra = _research_inputs()
    extra[29].update(bad)
    with pytest.raises(ValueError):
        crypto_research(doc, as_of=now, observations=extra)


@pytest.mark.parametrize("bad", [
    {"generatedAt": "2026-12-29T11:02:01Z"}, {"generatedAt": "2026-12-28T21:00:00Z"},
    {"currency": "EUR"}, {"provider": "Elsewhere"}, {"interval": "1h"}, {"schemaVersion": True},
])
def test_crypto_research_requires_as_of_snapshot(bad):
    from trader.adapters.quotes import crypto_research

    doc, now, _ = _research_inputs()
    doc.update(bad)
    with pytest.raises(ValueError):
        crypto_research(doc, as_of=now)


@pytest.mark.parametrize("problem", ["gap", "duplicate", "future", "nan", "paired_duplicate", "naive"])
def test_crypto_research_rejects_invalid_windows(problem):
    from trader.adapters.quotes import crypto_research

    doc, now, extra = _research_inputs()
    rows = doc["assets"]["solana"]["days"]
    if problem == "gap":
        del rows[5]
    elif problem == "duplicate":
        rows.insert(5, rows[5])
    elif problem == "future":
        rows[-1].update(day="2026-12-29", asOf="2026-12-30T00:00:00Z")
    elif problem == "nan":
        rows[-1]["close"] = float("nan")
    elif problem == "paired_duplicate":
        extra.append(extra[29])
    else:
        now = now.replace(tzinfo=None)
    with pytest.raises(ValueError):
        crypto_research(doc, as_of=now, observations=extra)


def test_entry_confirmation_point_in_time(tmp_path):
    import json
    from copy import deepcopy
    from datetime import timedelta
    from tests.test_strategy import _committed_crypto_research
    from trader.adapters.quotes import volume_confirmations

    case = _committed_crypto_research(tmp_path)
    ledger = json.loads(case["crypto_envelope"])[1]
    rows, now = case["crypto_rows"], case["as_of"]
    day = str(now.date() - timedelta(days=1))
    original = deepcopy(rows)
    before = volume_confirmations(ledger, rows, now)
    assert rows == original
    assert before[day] == {s + "/USD": True for s in ("BTC", "ETH", "SOL", "XRP")}
    assert len(before) > 1
    eth = sorted((r for r in rows if r["symbol"] == "ETH"), key=lambda r: r["utc_day"])
    eth[-22]["volume"] = 1e6
    eth[-1]["volume"] = 100
    assert volume_confirmations(ledger, rows, now)[day]["ETH/USD"] is True
    eth[-22]["volume"] = 100
    for volume, cap, expected in [(99, 100, False), (0, 100, False), (100, 0, None),
                                  (True, 10, None), (101, float("nan"), None), (None, 5, None)]:
        eth[-1].update(volume=volume, market_cap=cap)
        result = volume_confirmations(ledger, rows, now)
        assert result.pop(day)["ETH/USD"] is expected
        assert result == {k: v for k, v in before.items() if k != day}
    eth[-1].update(volume=100, market_cap=100)
    eth[-21]["volume"] = None
    assert volume_confirmations(ledger, rows, now)[day]["ETH/USD"] is None


@pytest.mark.parametrize("issue", ["gap", "late", "duplicate", "mismatch", "future"])
def test_entry_confirmation_incomplete_history(tmp_path, issue):
    import json
    from datetime import timedelta
    from tests.test_strategy import _committed_crypto_research
    from trader.adapters.quotes import volume_confirmations

    case = _committed_crypto_research(tmp_path)
    ledger = json.loads(case["crypto_envelope"])[1]
    rows, now = case["crypto_rows"], case["as_of"]
    row = next(r for r in rows if r["symbol"] == "ETH"
               and r["utc_day"] == str(now.date() - timedelta(days=1)))
    if issue == "gap":
        rows.remove(row)
    elif issue == "late":
        row["received_at"] = now.isoformat()
    elif issue == "duplicate":
        rows.append(row.copy())
    elif issue == "mismatch":
        row["price"] += 1
    else:
        row["received_at"] = (now + timedelta(seconds=1)).isoformat()
    if issue in ("late", "gap"):
        assert volume_confirmations(ledger, rows, now) == {}
    else:
        with pytest.raises(ValueError):
            volume_confirmations(ledger, rows, now)


def _paper_batch():
    return [{"symbol": asset, "error": None, "prices": [{
        "currency": "USD", "value": "100.012345678", "lastUpdatedAt": "2026-12-29T00:00:01.200Z"
    }]} for asset in ("SOL", "BTC", "XRP", "ETH")]


def _validated(batch, **kwargs):
    import json
    from datetime import datetime, timezone
    from trader.adapters.quotes import alchemy_paper_quotes
    params = dict(source="alchemy", previous={},
                  decision_at=datetime(2026, 12, 29, tzinfo=timezone.utc),
                  received_at=datetime(2026, 12, 29, 0, 0, 2, tzinfo=timezone.utc),
                  now=datetime(2026, 12, 29, 0, 2, 1, 200000, tzinfo=timezone.utc))
    params.update(kwargs)
    return alchemy_paper_quotes(batch if isinstance(batch, str) else json.dumps({"data": batch}), **params)


def test_alchemy_validated_at_age_limit_and_replay():
    batch = _paper_batch()
    quotes = _validated(batch)
    assert [q["symbol"] for q in quotes] == ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"]
    assert quotes[1] == dict(price="100.012345678", symbol="ETH/USD", source="alchemy",
                             observed_at="2026-12-29T00:00:01.200000+00:00",
                             received_at="2026-12-29T00:00:02+00:00")
    watermarks = {q["symbol"]: q["observed_at"] for q in quotes}
    with pytest.raises(ValueError):
        _validated(batch, previous=watermarks)
    for item in batch:
        item["prices"][0]["lastUpdatedAt"] = "2026-12-29T00:00:02+00:00"
    assert len(_validated(batch, previous=watermarks)) == 4
    watermarks["ETH/USD"] = "2026-12-29T00:00:03Z"
    with pytest.raises(ValueError):
        _validated(batch, previous=watermarks)


@pytest.mark.parametrize("field,value", [
    ("currency", "EUR"), ("currency", "USDT"), ("value", 1), ("value", "0.0"),
    ("value", "NaN"), ("value", "-3"), ("value", "1e500"), ("value", True),
    ("lastUpdatedAt", "2026-12-29T00:00:01.199999Z"),
    ("lastUpdatedAt", "2026-12-29T00:00:02.000001Z"),
    ("lastUpdatedAt", "2026-12-29T00:00:01.500"),
    ("lastUpdatedAt", "2026-12-29T00:00:01.500-02:00"),
    ("lastUpdatedAt", None), ("source", "unknown")])
def test_invalid_alchemy_mark_fails_batch(field, value):
    batch = _paper_batch()
    batch[2]["prices"][0][field] = value
    with pytest.raises(ValueError):
        _validated(batch)


def test_alchemy_no_same_tick_and_no_clock_skew():
    from datetime import datetime, timezone
    t = datetime(2026, 12, 29, 0, 0, 1, 200000, tzinfo=timezone.utc)
    for kwargs in (dict(decision_at=t), dict(now=t), dict(received_at=t.replace(tzinfo=None)),
                   dict(previous={"BTC/USD": "2026-12-29T00:00:00Z"}), dict(source="other")):
        with pytest.raises(ValueError):
            _validated(_paper_batch(), **kwargs)


def test_ambiguous_alchemy_response():
    import json
    batch = _paper_batch()
    raw = json.dumps({"data": batch})
    for bad in (None, [], batch[:-1], batch[1:] + batch[1:2], raw.replace('"value":', '"value":"1","value":'),
                raw.replace('"ETH"', '"WETH"'), raw.replace('null', '"provider error"'),
                raw.replace('"data"', '"unexpected"'), raw + raw, " " * 32769):
        with pytest.raises(ValueError):
            _validated(bad)
    batch[-1]["prices"] *= 2
    with pytest.raises(ValueError):
        _validated(batch)

def test_private_minute_worker_durable_and_budgeted(tmp_path):
    import asyncio
    import json
    import sqlite3
    import subprocess
    import sys
    from datetime import datetime, timezone, timedelta
    from types import SimpleNamespace
    from scripts.run import intraday_worker
    from trader.adapters.quotes import INTRADAY_SCHEMA, intraday_tick
    from trader.strategy import intraday_report

    db = sqlite3.connect(":memory:")
    from trader.adapters.quotes import INTRADAY_JOURNAL_SCHEMA
    db.execute(INTRADAY_SCHEMA)
    db.execute(INTRADAY_JOURNAL_SCHEMA)
    fault = None

    async def batch(statements):
        with db:
            first = await statements[0].run()
            if fault == "interrupt":
                raise RuntimeError("interrupted")
            second = await statements[1].run()
        if fault == "ack":
            raise RuntimeError("response lost")
        return [first, second]
    db.execute("INSERT INTO intraday(id,mode) VALUES (1,'check')")

    class JsNull:
        """D1 null sentinel from the Python Workers bridge."""

    class Statement:
        def __init__(self, sql):
            self.sql = sql
            self.args = ()

        def bind(self, *args):
            self.args = args
            return self

        async def first(self, key):
            row = db.execute(self.sql, self.args).fetchone()
            db.commit()  # D1 persists the minute claim before the separate batch.
            return row[0] if row else JsNull()

        async def run(self):
            return SimpleNamespace(meta=SimpleNamespace(changes=db.execute(self.sql, self.args).rowcount))

    t = datetime(2026, 12, 29, 8, 0, 2, tzinfo=timezone.utc)
    calls = []
    kind = "check"

    async def fetch(url, redirect):
        assert url == "https://prices.internal/v1/marks" and redirect == "error"
        calls.append(t)
        if kind == "broken-binding":
            raise RuntimeError("sensitive detail")
        if isinstance(kind, tuple):
            code, payload = kind
            async def mock_text():
                return payload if isinstance(payload, str) else json.dumps(payload)
            return SimpleNamespace(status=code, redirected=False, text=mock_text)
        async def body():
            if kind == "timeout":
                raise asyncio.TimeoutError()
            if kind == "check":
                return json.dumps(dict(status="fresh", ageSeconds=dict(BTC=1, ETH=2, SOL=3, XRP=1),
                                       at=t.isoformat()))
            data = _paper_batch()
            for row in data:
                row["prices"][0]["lastUpdatedAt"] = (t-timedelta(seconds=122 if kind=="old" else 1)).isoformat()
            return json.dumps({"data": data})
        return SimpleNamespace(status=429 if kind=="limit" else 200, redirected=False, text=body)
    env = SimpleNamespace(INTRADAY_DB=SimpleNamespace(prepare=Statement, batch=batch), PRICES=SimpleNamespace(fetch=fetch))
    def run():
        return asyncio.run(intraday_tick(env, lambda: t))
    def saved():
        return json.loads(db.execute("SELECT checkpoint FROM intraday").fetchone()[0])

    for _ in range(3):
        assert run() == "checked"
        assert run() == "idle"
        t += timedelta(minutes=1)
    assert run() == "idle" and len(calls)==3 and saved() is None
    def status():
        return db.execute("SELECT status FROM intraday").fetchone()[0]

    original = db.execute("SELECT diagnostics FROM intraday").fetchone()[0]
    good = dict(status="fresh", ageSeconds=dict(BTC=1, ETH=2, SOL=3, XRP=1), at=t.isoformat())
    for kind, expected in [
        *(( (503, {"status": code}), code) for code in
          ("not-configured","transport","provider-http","invalid-payload","invalid-quote","future","stale")),
        ((503, {"status":"sensitive detail"}), "service-http"),
        ((503, {"status":"stale","unexpected":"sensitive detail"}), "service-http"),
        ((500, {"status":"stale"}), "service-http"),
        ((200, {"status":"fresh"}), "invalid-response"),
        ((200, dict(good, ageSeconds=dict(good["ageSeconds"], BTC=True))), "invalid-response"),
        ((200, dict(good, ageSeconds=dict(good["ageSeconds"], BTC=121))), "diagnostic-age"),
        ("broken-binding", "binding-transport"), ("timeout","timeout")
    ]:
        # Independent fixtures at the third and final allowed attempt.
        db.execute("UPDATE intraday SET samples=2")
        prior_calls = len(calls)
        assert run() == "unavailable" and status() == expected
        assert saved() is None and run() == "idle"
        t += timedelta(minutes=1)
        assert run() == "idle" and len(calls)==prior_calls+1
        assert db.execute("SELECT diagnostics FROM intraday").fetchone()[0] == original
    for code in (401,403,429):
        db.execute("UPDATE intraday SET samples=0, mode='check'")
        kind = (code, {"status":"sensitive detail"})
        assert run() == "blocked" and status()=="blocked"
        t += timedelta(minutes=1)
        assert run()=="idle" and saved() is None
    db.execute("UPDATE intraday SET samples=0, mode='check'")
    kind="check"
    assert run()=="checked" and saved() is None
    t += timedelta(minutes=1)
    calls.clear()
    db.execute("UPDATE intraday SET mode='paper'")
    kind = "paper"
    for _ in range(3):
        assert run() == "recorded"
        assert run() == "idle"
        assert intraday_report(saved())["as_of"] == t.isoformat()
        t += timedelta(minutes=1)
    def journal():
        return [(m, s, json.loads(p)) for m, s, p in db.execute(
            "SELECT minute,status,payload FROM intraday_journal ORDER BY minute")]

    assert len(journal()) == 3
    for m, status_code, event in journal():
        assert status_code == "recorded"
        assert [b["interval_minutes"] for b in event["books"]] == [15, 60]
        assert "prices" not in event and "data" not in event
    # Each refusal consumes exactly one minute, records no response or
    # asset identifiers and preserves all portfolio and quote watermarks.
    prior = saved()
    replayed = _paper_batch()
    for item in replayed:
        item["prices"][0]["lastUpdatedAt"] = t.isoformat()
    replayed[-1]["prices"][0]["lastUpdatedAt"] = prior["observed"]["ETH/USD"]
    future = _paper_batch()
    for item in future:
        item["prices"][0]["lastUpdatedAt"] = (t + timedelta(days=1)).isoformat()
    failures = [
        ((200, {"data": replayed}), "marks-nonadvancing"),
        ((200, {"data": future}), "marks-future"),
        ((200, {"data": ["sensitive detail"]}), "invalid-marks"),
        ((200, "x" * 32769), "invalid-response"),
        ((503, {"status": "ineligible"}), "feed-age"),
        ((503, {"status": "unavailable"}), "feed-unavailable"),
        ((503, {"status": "not-configured"}), "not-configured"),
        ((503, {"status": "sensitive detail"}), "service-http"),
        ((503, {"status": "ineligible", "detail": "secret"}), "service-http"),
        ((503, '{"status":"secret","status":"ineligible"}'), "service-http"),
        ((503, '{"status":"unavailable"}' + " " * 256), "service-http"),
        ((503, "not json"), "service-http"),
        ((503, [["status", "unavailable"]]), "service-http"),
        ((500, {"status": "ineligible"}), "service-http"),
    ]
    for kind, expected in failures:
        before = len(calls)
        assert run() == "unavailable" and run() == "idle"
        assert len(calls) == before + 1 and status() == expected
        assert journal()[-1] == (int(t.timestamp() // 60), expected, {"started": t.isoformat()})
        assert saved() == prior
        t += timedelta(minutes=1)
    kind = "paper"
    assert run() == "recorded" and run() == "idle" and saved() != prior
    assert journal()[-1][1] == "recorded"
    t += timedelta(minutes=1)
    prior = saved()
    for fault in ("interrupt", "ack"):
        with pytest.raises(RuntimeError):
            run()
        assert run() == "idle"
        if fault == "interrupt":
            assert saved() == prior and len(journal()) == 4 + len(failures)
        else:
            assert saved() != prior and len(journal()) == 5 + len(failures)
            assert journal()[-1][0] == journal()[-2][0] + 2
            assert journal()[-1][2]["as_of"] == saved()["report"]["as_of"]
        t += timedelta(minutes=1)
    fault = None
    prior = saved()
    for kind in ("old","timeout","limit"):
        assert run() == ("blocked" if kind=="limit" else "unavailable")
        assert saved() == prior
        t += timedelta(minutes=1)
    assert run() == "idle" and len(calls) == 9 + len(failures)
    assert [s for _, s, _ in journal()[-3:]] == ["marks-stale", "timeout", "blocked"]
    assert all(set(r) == {"started"} for _, _, r in journal()[-3:])
    assert status()=="blocked" and saved()==prior
    dest = tmp_path/"private"
    assert intraday_worker([str(dest)]) == 0
    assert not (dest/"trader"/"adapters"/"alpaca.py").exists()
    assert "Yahoo" not in (dest/"trader"/"adapters"/"quotes.py").read_text(encoding="utf-8")
    subprocess.run([sys.executable,"-B","-c","from trader.adapters.quotes import intraday_tick; "
                    "from trader.strategy import intraday_step"],cwd=dest,check=True)


def test_official_private_service_offline(tmp_path):
    import ast
    import shutil
    import subprocess
    from pathlib import Path
    tree=ast.parse((Path(__file__).parents[1]/"scripts/run.py").read_bytes())
    adapter=next(n.value.value for n in tree.body if isinstance(n,ast.Assign)
                 and getattr(n.targets[0],"id",None)=="_OSLO_CLOSE_INPUTS")
    assert 'redirect:"error"' in adapter and 'cache:"no-store"' in adapter
    if not shutil.which("node"):
        pytest.skip("Node required for Worker replay")
    test=tmp_path/"check.mjs"
    test.write_text(adapter.replace("export default {","const worker={")+r"""
import assert from "node:assert/strict";
const Real=Date;
globalThis.Date=class extends Real {
  static now(){return Real.parse("2026-12-29T11:02:00Z")}
  constructor(...args){super(...(args.length?args:[Date.now()]))}
};
globalThis.setTimeout=(fn,ms)=>ms===500?queueMicrotask(fn):null;
let calls=0,mode="ok";
globalThis.fetch=async(url,init)=>{
  calls++;
  assert.equal(init.redirect,"error");
  const isin=new URL(url).pathname.split("/").at(-1).split("-")[0];
  const lines=["Equities","XOSL",isin,"Date;Open;High;Low;Last;Close;Number of Shares;Number of Trades;Turnover;vwap"];
  for(const d of sessions())lines.push(d.split("-").reverse().join("/")+";100;101;98;100;99;100;1;10000;100");
  lines.push("24/12/2026;0;0;0;0;99;0;0;0;0");
  if(mode==="holiday")lines[lines.length-1]+="1";
  if(mode==="missing")lines.splice(5,1);
  if(mode==="duplicate")lines.push(lines[4]);
  if(mode==="wrong")lines[2]="other";
  const r=new Response(lines.join("\n"),{status:mode==="blocked"?403:200});
  Object.defineProperty(r,"url",{value:mode==="redirect"?url+"x":url});
  return r;
};
const url="https://stock.internal/v1/xosl/closes";
assert.equal((await worker.fetch(new Request(url+"?date=1"))).status,404);
assert.equal(calls,0);
const response=await worker.fetch(new Request(url));
assert.equal(response.status,200);
assert.equal(calls,5);
const {raw,receipt_sha256}=await response.json();
assert.equal(receipt_sha256.length,64);
const listings=JSON.parse(raw).listings;
assert.equal(listings.length,5);
assert.ok(listings.every(x=>x.observations.length===30&&x.observations.at(-1).date==="2026-12-28"));
for(mode of ["holiday","missing","duplicate","wrong","redirect","blocked"]){
  calls=0;
  assert.equal((await worker.fetch(new Request(url))).status,503);
  assert.equal(calls,1);
}
""",encoding="utf-8")
    subprocess.run(["node",str(test)],check=True,timeout=15)


def test_worker_calendar_matches_daily_every_day_through_2027(tmp_path):
    import ast,json,shutil,subprocess
    from datetime import date,timedelta
    from pathlib import Path
    from trader.strategies.crossover import _close_calendar
    if not shutil.which("node"):
        pytest.skip("Node required for service calendar replay")
    tree=ast.parse((Path(__file__).parents[1]/"scripts/run.py").read_bytes())
    adapter=next(n.value.value for n in tree.body if isinstance(n,ast.Assign)
                 and getattr(n.targets[0],"id",None)=="_OSLO_CLOSE_INPUTS")
    js=tmp_path/"calendar.mjs"
    js.write_text(adapter+"""
const result=[];
for(let t=Date.parse("2027-01-01T11:02Z"); t<Date.parse("2028-01-01T00:00Z");t+=86400000){
 Date.now=()=>t;result.push(sessions());
}
Date.now=()=>Date.parse("2027-06-15T22:30Z");
result.push(sessions());
Date.now=()=>Date.parse("2027-12-31T23:30Z");
let blocked=false;
try{sessions()}catch{blocked=true}
if(!blocked)throw Error("expiry");
console.log(JSON.stringify(result));
""",encoding="utf-8")
    result=json.loads(subprocess.check_output(["node",str(js)],timeout=15))
    sessions=_close_calendar()["sessions"]
    days=[date(2027,1,1)+timedelta(days=i) for i in range(365)]+[date(2027,6,16)]
    assert result==[[s for s in sessions if s<str(d)][-30:] for d in days]
