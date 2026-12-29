"""Tests for the publish-worthiness check.

The failure this guards against is quiet and expensive in a different way to
the trading ones: a dashboard that redeploys every five minutes forever,
burning Actions minutes and burying real changes in noise.
"""

from __future__ import annotations

from trader.state import material_fingerprint, paper_diagnostics


def snapshot(**overrides) -> dict:
    base = {
        "generated_at": "2026-08-25T12:00:00+00:00",
        "risk": {"orders_today": 0, "halted": False},
        "venues": {"paper": {"cash": 100_000.0, "positions": {}}},
        "recent": [],
    }
    base.update(overrides)
    return base


def test_the_clock_alone_is_not_a_change():
    # The whole point: a quiet tick must not trigger a deploy.
    a = snapshot()
    b = snapshot(generated_at="2026-08-25T18:30:00+00:00")
    assert material_fingerprint(a) == material_fingerprint(b)


def test_a_new_order_is_a_change():
    a = snapshot()
    b = snapshot(risk={"orders_today": 1, "halted": False})
    assert material_fingerprint(a) != material_fingerprint(b)


def test_a_halt_is_a_change():
    # The most important one to publish promptly.
    a = snapshot()
    b = snapshot(risk={"orders_today": 0, "halted": True})
    assert material_fingerprint(a) != material_fingerprint(b)


def test_a_new_position_is_a_change():
    a = snapshot()
    b = snapshot(venues={"paper": {"cash": 95_000.0, "positions": {"BTC/USD": 1}}})
    assert material_fingerprint(a) != material_fingerprint(b)


def test_a_journal_entry_is_a_change():
    # Refusals matter too: a strategy hitting its cap should show up.
    a = snapshot()
    b = snapshot(recent=[{"kind": "rejected", "reason": "over cap"}])
    assert material_fingerprint(a) != material_fingerprint(b)


def test_key_order_does_not_matter():
    # Dict ordering must not manufacture a spurious change.
    a = {"generated_at": "x", "risk": {"a": 1, "b": 2}}
    b = {"risk": {"b": 2, "a": 1}, "generated_at": "y"}
    assert material_fingerprint(a) == material_fingerprint(b)


def test_non_serialisable_values_do_not_raise():
    # snapshot() carries whatever a venue returned; it must never crash here.
    from datetime import datetime

    assert material_fingerprint({"risk": {"at": datetime(2026, 1, 1)}})


NOW = "2026-12-29T00:40:00Z"


def test_dashboard_does_not_prove_liveness_or_refresh_the_risk_day():
    state = snapshot(generated_at=NOW, risk={"day": "2026-12-28", "halted": False})
    before = material_fingerprint(state)
    result = paper_diagnostics(state, as_of=NOW)
    assert result["snapshot"] == "fresh"
    assert result["risk_day"] == "stale"
    assert result["heartbeat"] == "missing"
    assert result["runner"] == "unknown"
    assert result["last_outcome"] == "unknown"
    assert material_fingerprint(state) == before
    assert "heartbeat" not in state


def test_independent_heartbeat_and_utc_boundary():
    state = snapshot(risk={"day": "2026-12-29"})
    result = paper_diagnostics(state, as_of=NOW, heartbeat_at="2026-12-29T01:40:00+02:00")
    assert result["heartbeat"] == "fresh"
    assert result["runner"] == "heartbeat_observed"
    assert result["snapshot"] == "stale"
    assert result["risk_day"] == "current"


def test_invalid_future_and_missing_evidence():
    for value, expected in [
        (None, "missing"), ("", "invalid"), (True, "invalid"),
        ("2026-12-29T00:10:00", "invalid"), ("2026-12-29T00:10:00+00:60", "invalid"),
        ("2026-12-29T00:41:00Z", "future"), ("2026-12-28T23:39:59Z", "stale"),
        ("0001-01-01T00:00:00+01:00", "invalid"),
    ]:
        out = paper_diagnostics(snapshot(generated_at=value), as_of=NOW, heartbeat_at=value)
        assert out["snapshot"] == out["heartbeat"] == expected
        assert out["runner"] == "unknown"
    for value, expected in [(None, "missing"), ("20261229", "invalid"),
                            ("2026-02-30", "invalid"), ("2026-12-30", "future")]:
        out = paper_diagnostics(snapshot(risk={"day": value}), as_of=NOW)
        assert out["risk_day"] == expected
    import pytest
    with pytest.raises(ValueError):
        paper_diagnostics({}, as_of="local")


def _fill(at=NOW, **fields):
    row = dict(kind="fill", at=at, venue="paper", order_id="paper-11",
               price=12345, symbol="private", side="buy", quantity=1, fee=0)
    row.update(fields)
    return row


def test_uncertain_fills_never_count_as_paper_activity():
    changes = [dict(venue="other"), dict(order_id="paper-0"), dict(price=True),
               dict(price=float("nan")), dict(quantity=0), dict(fee=-1), dict(symbol=" "),
               dict(side="hold"), dict(fee=float("inf")), dict(price=10**500)]
    for rows in [[_fill(**c)] for c in changes] + [[dict(kind="fill", at=NOW)], [_fill(), _fill()]]:
        result = paper_diagnostics(snapshot(generated_at=NOW, recent=rows), as_of=NOW)
        assert result["counts"] == {"unverified_fill": len(rows)}


def test_analyst_outcomes_are_not_fills_and_errors_remain_private():
    messages = [
        "desk did not reach a decision: every analyst seat failed [private error]",
        "desk: No analyst had a view this run.", "desk: analysts_partial [timeout] no_views",
        "desk: no_views", "desk: chair_no_trade", "desk: risk_approved", "desk: risk_veto",
        "desk unavailable: private error", "desk: historical commentary",
    ]
    entries = [dict(kind="note", at=NOW, message=m) for m in messages]
    entries += [dict(kind="rejected", at=NOW, reason="private"), _fill()]
    out = paper_diagnostics(snapshot(generated_at=NOW, recent=entries), as_of=NOW)
    assert out["counts"] == dict(analyst_failure=1, no_views=3, risk_approved=1,
                                 chair_no_trade=1, risk_veto=1, desk_error=1,
                                 desk_summary=1, rejected=1, fill=1)
    assert out["partial_rounds"] == 1
    assert out["last_outcome"] == "fill"
    assert all(raw not in str(out) for raw in ["private", "12345", "commentary", "100000"])


def test_missing_journal_and_invalid_snapshot_cannot_establish_activity():
    bad = [None, {}, {"kind": "fill", "at": "2026-12-29T00:40:01Z"}]
    for snap in [None, {"recent": [{"kind": "fill", "at": NOW}]},
                 snapshot(generated_at=NOW, recent=bad), snapshot(generated_at=NOW, recent={})]:
        result = paper_diagnostics(snap, as_of=NOW)
        assert result["counts"] == {}
        assert result["last_outcome"] == "unknown"


def test_limit_and_chronology_respect_snapshot_time():
    rows = [_fill(), _fill(at="2026-12-29T00:39:30Z")]
    rows += [dict(kind="rejected", at="2026-12-29T00:01:00Z")] * 55
    result = paper_diagnostics(snapshot(generated_at="2026-12-29T00:39:45Z", recent=rows), as_of=NOW)
    assert result["counts"] == {"fill": 1, "rejected": 49}
    assert result["last_outcome"] == "fill"


def _review(book="stocks", **changes):
    return dict(dict(book=book, currency="USD" if book == "crypto" else "NOK",
                     approved_for_public=True, mode="paper", session="2026-12-28",
                     observed_at="2026-12-29T00:10:00Z", expires_at="2026-12-30T00:10:00Z",
                     sessions=30, pending=2, fills=0, net_return_pct=0.0,
                     basket_return_pct=1.25, cost_pct=0, max_drawdown_pct=0), **changes)


def test_review_books_use_independent_counts_and_windows():
    from trader.state import paper_comparison

    stocks = _review()
    crypto = _review("crypto", pending=0, fills=12, net_return_pct=-2.5,
                     cost_pct=.45, max_drawdown_pct=4.5)
    summary = paper_comparison({"stocks": stocks, "crypto": crypto}, as_of=NOW)
    assert summary["stocks"]["status"] == summary["crypto"]["status"] == "reviewed"
    assert summary["stocks"]["fills"] == 0 and summary["stocks"]["pending"] == 2
    assert summary["crypto"]["fills"] == 12 and summary["crypto"]["pending"] == 0
    assert summary["crypto"]["net_return_pct"] == -2.5
    assert summary["stocks"]["basket_return_pct"] == 1.25
    assert summary["crypto"]["cost_pct"] == .45
    assert summary["crypto"]["max_drawdown_pct"] == 4.5
    assert "approved_for_public" not in summary["stocks"]
    assert stocks == _review()


def test_review_suppresses_unavailable_or_premature_returns():
    from trader.state import paper_comparison

    empty = paper_comparison({}, as_of=NOW)
    assert empty == {"stocks": {"status": "missing"}, "crypto": {"status": "missing"}}
    summary = paper_comparison({"stocks": _review(sessions=29, net_return_pct=None),
                                "crypto": _review("crypto", expires_at=NOW)}, as_of=NOW)
    assert summary["stocks"]["status"] == "insufficient"
    assert summary["stocks"]["sessions"] == 29
    assert "net_return_pct" not in summary["stocks"] and "cost_pct" not in summary["stocks"]
    assert summary["crypto"] == {"status": "stale", "session": "2026-12-28"}


def test_review_rejects_private_data_mixed_books_and_invalid_values():
    import pytest
    from trader.state import paper_comparison

    for bad in [snapshot(), _review("crypto"), _review(currency="USD"), _review(mode="live"),
                _review(approved_for_public=1), _review(approved_for_public=False),
                _review(account="hidden"), _review(fills=[_fill()]), _review(pending=True),
                _review(sessions=-1), _review(session="2026-12-27"), _review(session="unknown"),
                _review(observed_at="2026-12-29T01:00:00Z"), _review(expires_at="2099-01-01T00:00:00Z"),
                _review(cost_pct=-1), _review(max_drawdown_pct=101), _review(net_return_pct=True),
                _review(net_return_pct=float("nan")), _review(basket_return_pct=float("inf"))]:
        summary = paper_comparison({"stocks": bad}, as_of=NOW)
        assert summary["stocks"] == {"status": "unverified"}
    assert paper_comparison({"crypto": _review("crypto", session="2026-12-29")},
                            as_of=NOW)["crypto"]["status"] == "unverified"
    with pytest.raises(ValueError):
        paper_comparison({}, as_of="missing")


def test_site_ships_only_missing_review_states_and_isolated_synthetic_prices():
    import json
    from pathlib import Path
    from trader.state import paper_comparison

    html = (Path(__file__).resolve().parents[1] / "site/index.html").read_text(encoding="utf8")
    reviews = html.split('<script id="reviews" type="application/json">')[1].split("</script>")[0]
    assert json.loads(reviews) == paper_comparison({}, as_of=NOW)
    for text in ("Oslo stocks", "Crypto", "No public report", "Synthetic simulation",
                 "Runner status unknown", "30 forward sessions", "connect-src 'none'"):
        assert text in html
    for key in ("account_id", '"positions"', "holdings", "equity", "private_key", "state.json"):
        assert key not in html


# Exercise the private service with the production ledger writers and fixtures.
# SQLite's query-only flag prevents even a transient write by the reader.
def _owner(now, crypto=None, stocks=None, enabled="1"):
    import asyncio
    from types import SimpleNamespace
    from trader.state import owner_report

    for conn in [crypto.db if crypto else None, stocks.connection if stocks else None]:
        if conn is not None:
            conn.execute("PRAGMA query_only=ON")
    env = SimpleNamespace(TRIAL_DB=crypto, STOCK_DB=stocks, STOCK_ENABLED=enabled)
    return asyncio.run(owner_report(env, now))


def _private_trial(path, n=30):
    from tests.test_benchmark import _advance, _PrivateD1, _cloud, _snapshot
    _advance(path, init=True)
    db = _PrivateD1(path)
    db.unpause()
    for size in range(31, n + 1):
        _cloud(db, size)
    return db, _snapshot(n)[1]


def test_owner_crypto_pending_then_filled(tmp_path):
    import json
    from tests.test_benchmark import _cloud, _snapshot
    db, now = _private_trial(tmp_path)
    result = _owner(now, db, enabled="0")
    assert result["stocks"] == {"status": "inactive", "currency": "NOK"}
    # The separate intraday service never shares the daily report or its storage.
    assert set(result) == {"crypto", "stocks"}
    first = result["crypto"]
    assert first["status"] == "active" and first["sessions"] == 1
    assert first["currency"] == "USD" and first["cash"] == first["start"] == 100000
    assert not first["fills"] and not first["holdings"] and not first["fees"]
    assert first["history"][0]["basket"] is None
    assert first["pending"] == [dict(day="2026-01-30", symbol="ETH/USD", side="buy",
                                     quantity=db.receipt()["pending"][0][2],
                                     decisionAt=first["observedAt"])]
    assert first["nextSession"] == "2026-01-31" and not first["riskRejected"]
    assert {"symbol": "ETH/USD", "action": "buy"} in first["signals"]
    db.db.execute("PRAGMA query_only=OFF")
    _cloud(db, 31)
    report = _owner(_snapshot(31)[1], db)["crypto"]
    assert report["sessions"] == 2 and report["status"] == "active"
    assert not report["pending"] and report["equity"] < report["start"]
    assert report["costs"] > report["fees"] > 0 and report["drawdownPct"] > 0
    assert report["history"][-1]["smallBasket"] == db.receipt()["smallBasket"]
    assert report["history"][-1]["basket"] == db.receipt()["basket"]
    assert report["fills"] == [dict(day="2026-01-31", symbol="ETH/USD", side="buy",
                                    quantity=first["pending"][0]["quantity"],
                                    fee=db.receipt()["fills"][0]["fee"])]
    assert report["nextSession"] is None and not report["riskRejected"]
    assert set(report["holdings"][0]) == {"symbol", "quantity"}
    assert all(secret not in json.dumps(result) for secret in
               ("ledger", "seed", "close", "price", "asOf", "sourceSha256"))


def test_owner_reports_verified_risk_refusal_without_a_fill(tmp_path):
    from tests.test_benchmark import _cloud, _local_feed, _snapshot

    db, _ = _private_trial(tmp_path)
    doc, now = _snapshot(31)
    eth = doc["assets"]["ethereum"]
    eth["days"][-1]["close"] = eth["latest"]["close"] = 1500
    assert _cloud(db, source=_local_feed(doc)) == "recorded"
    book = _owner(now, db)["crypto"]
    assert book["riskRejected"] == ["ETH/USD"]
    assert not book["fills"] and not book["fees"]


def test_owner_missing_paused_stale_and_replay(tmp_path):
    from datetime import timedelta
    from trader.benchmark import _ledger_blob
    import json
    db, now = _private_trial(tmp_path, 31)
    assert _owner(now)["crypto"]["status"] == "unavailable"
    assert _owner(now - timedelta(seconds=1), db)["crypto"]["status"] == "invalid"
    assert _owner(now + timedelta(days=1), db)["crypto"] == dict(status="stale", currency="USD")
    db.db.execute("PRAGMA query_only=OFF")
    db.db.execute("UPDATE paper_trial SET paused=1")
    assert _owner(now, db)["crypto"] == dict(status="paused", currency="USD")
    _, warm, records = json.loads(db.state()[1])
    for bad in [records + records[-1:], [*records[:-1], [*records[-1][:-1], '{"cash":999}']]]:
        db.db.execute("PRAGMA query_only=OFF")
        db.db.execute("UPDATE paper_trial SET ledger=?,paused=0", (_ledger_blob(warm, bad),))
        assert _owner(now, db)["crypto"] == dict(status="invalid", currency="USD")
    db.db.execute("PRAGMA query_only=OFF")
    db.db.execute("DELETE FROM paper_trial")
    assert _owner(now, db)["crypto"]["status"] == "waiting"


def _private_stocks(n=32, price=None):
    from datetime import datetime
    from tests.test_strategy import StockDB, _stock_fixture, _run_stock
    db = StockDB()
    for k in range(29, n+1):
        doc = _stock_fixture(k, price)
        if _run_stock(db, doc) == "halted":
            break
    return db, datetime.fromisoformat(doc["asOf"])


def test_owner_separates_warmup_and_stock_receipts():
    from datetime import timedelta
    from tests.test_strategy import StockDB
    import json
    db, now = _private_stocks(29)
    assert _owner(now, stocks=StockDB())["stocks"]["status"] == "waiting"
    book = _owner(now, stocks=db)["stocks"]
    assert book["status"] == "warming" and book["sessions"] == 0
    assert not book["history"] and not book["signals"]
    assert len(book["readiness"]) == 5 and book["readiness"][0]["sessions"] == 29
    db, now = _private_stocks(30)
    first = _owner(now, stocks=db)["stocks"]
    assert len(first["pending"]) == 5 and not first["fills"]
    assert all(o["decisionAt"] == first["observedAt"] for o in first["pending"])
    calendar = db.stored()["state"]["calendar"]["sessions"]
    assert first["nextSession"] == calendar[calendar.index(first["session"]) + 1]
    assert first["sessions"] == 1 and first["history"][-1]["basket"] is None
    db, now = _private_stocks()
    book = _owner(now, stocks=db)["stocks"]
    assert book["currency"] == "NOK" and book["status"] == "active"
    assert book["sessions"] == len(book["history"]) == 3 and not book["pending"]
    assert len(book["fills"]) == len(book["holdings"]) == 5
    assert book["fees"] > 0 and book["costs"] == db.stored()["state"]["costs"]
    assert book["drawdownPct"] > 0 and book["history"][-1]["basket"] > 0
    assert book["history"][-1]["smallBasket"] is None
    assert all(k not in json.dumps(book) for k in ("ref:XOSL:", "proofs", "lastTradePrice", "digest"))
    assert _owner(now + timedelta(days=3), stocks=db)["stocks"] == dict(status="stale", currency="NOK")


def test_owner_stock_corruption_rejected_without_disclosing_input():
    from trader.strategies.crossover import _digest
    import json
    db, now = _private_stocks()
    original = db.stored()
    for bad in ("duplicate", "cash", "asset", "halt", "hidden", "fills", "cashflow", "basket"):
        data = json.loads(json.dumps(original))
        state, log = data["state"], data["log"]
        if bad == "duplicate":
            log.insert(1, log[0])
        elif bad == "cash":
            state["cash"] = 9999999
        elif bad == "asset":
            log[-2]["holdings"]["private"] = 10
        elif bad == "halt":
            log[0]["halted"] = True
        elif bad == "hidden":
            log[0]["equity"] = "private"
        elif bad == "cashflow":
            log[-2]["cash"] += 1
        elif bad == "basket":
            log[-2]["benchmark"]["holdings"]["private"] = 99
        else:
            log[-2]["fills"] *= 2
        data["digest"] = _digest([state, log])
        db.connection.execute("PRAGMA query_only=OFF")
        db.connection.execute("UPDATE stock_trial SET envelope=?", (json.dumps(data),))
        assert _owner(now, stocks=db)["stocks"] == dict(status="invalid", currency="NOK")


def test_owner_stock_stop_remains_visible():
    def price(i):
        return 100 if i < 30 else [105, 130, 160, 195, 240, 185, 142, 110, 85][i-30]
    db, now = _private_stocks(39, price)
    book = _owner(now, stocks=db)["stocks"]
    assert book["status"] == "halted" and book["drawdownPct"] >= 5
    assert not book["pending"]


def test_owner_corrupt_or_incomplete_one_leg_never_poison_other(tmp_path):
    import json
    from tests.test_strategy import StockDB
    db, now = _private_trial(tmp_path)
    stocks = StockDB()
    for blob, status in [('{"state":{}}', 'incomplete'), ('{"state":1,"state":2}', 'invalid'),
                         ('private', 'invalid')]:
        stocks.connection.execute("PRAGMA query_only=OFF")
        stocks.connection.execute("UPDATE stock_trial SET envelope=?", (blob,))
        result = _owner(now, db, stocks)
        assert result["stocks"] == dict(status=status, currency="NOK")
        assert result["crypto"]["status"] == "active"
        assert 'private' not in json.dumps(result)


def test_owner_crypto_explicit_loss_stop(tmp_path):
    from tests.test_benchmark import _cloud, _local_feed, _snapshot
    db, _ = _private_trial(tmp_path)
    for n in range(31, 43):
        doc, now = _snapshot(n)
        eth = doc["assets"]["ethereum"]
        eth["days"][30]["close"] = 500
        for day in eth["days"][31:]:
            day["close"] = 1
        eth["latest"] = eth["days"][-1].copy()
        if _cloud(db, n, source=_local_feed(doc)) == "halted":
            break
    report = _owner(now, db)["crypto"]
    assert report["status"] == "halted" and not report["pending"]
    assert report["drawdownPct"] >= 5


def test_research_rows_are_private_session_specific_and_idempotent(monkeypatch):
    import asyncio
    import json
    import sqlite3
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from trader import strategy, state

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE paper_research(book TEXT,session TEXT,report TEXT,PRIMARY KEY(book,session))")
    seen = []
    now = datetime(2026, 12, 29, 11, 2, tzinfo=timezone.utc)

    class Query:
        def __init__(self, sql):
            self.sql = sql

        def bind(self, *args):
            self.args = args
            return self

        async def run(self):
            assert self.sql == state._RESEARCH_WRITE
            conn.execute(self.sql, self.args)

        async def first(self, name):
            if name == "envelope":
                return "frozen decision"
            return conn.execute(self.sql, self.args).fetchone()[0]

    class Input:
        status = 200

        async def fetch(self, url, redirect):
            assert url == "https://inputs.internal/history" and redirect == "error"
            return self

        async def text(self):
            return '[{"volume": 5}]'

    def analyze(**kwargs):
        assert kwargs["crypto_rows"] == [{"volume": 5}]
        assert kwargs["stock_envelope"] is None
        seen.append(kwargs["crypto_envelope"])
        return dict(mode="research_only", crypto=dict(session="2026-12-28", status="active",
                    trends={"breadth": len(seen)}))

    monkeypatch.setattr(strategy, "private_research_pass", analyze, raising=False)
    env = SimpleNamespace(TRIAL_DB=SimpleNamespace(prepare=Query), INPUTS=Input(), PAPER_RESEARCH="1")
    assert asyncio.run(state.capture_disclosures(env)) is None
    for _ in range(2):
        asyncio.run(state.record_research(env, now))
    assert seen == ["frozen decision"]*2
    assert conn.execute("SELECT count(*) FROM paper_research").fetchone()[0] == 1
    for session in ("2026-12-27", "2026-12-28"):
        report = dict(session=session, status="active", observedAt=now.isoformat())
        asyncio.run(state._attach_research(env, "crypto", report, now))
        if session == "2026-12-28":
            assert report["research"]["trends"]["breadth"] == 1
        else:
            assert "research" not in report
        assert "frozen decision" not in json.dumps(report)
    conn.close()


def test_private_inputs_whitelist(monkeypatch):
    import subprocess
    from scripts.run import _RESEARCH_INPUTS

    code = _RESEARCH_INPUTS.replace("export default {", "const worker={") + """
    const env={ARCHIVE:{prepare(sql){
      if(!sql.startsWith('SELECT') || !sql.includes('LIMIT 1720') || !sql.includes('alchemy_history_observations')) throw Error();
      return {all:async()=>({success:true,results:[{volume:2}]})}
    }}};
    for(const path of ['history?sql=x','data/private.json','data/news-universe/2026-1.json','other']){
      const r=await worker.fetch(new Request('https://inputs.internal/'+path),env);
      if(r.status!==404)throw Error();
    }
    const r=await worker.fetch(new Request('https://inputs.internal/history'),env);
    if(r.status!==200 || (await r.json())[0].volume!==2)throw Error();
    const denied=await worker.fetch(new Request('https://inputs.internal/history',{method:'POST'}),env);
    if(denied.status!==404)throw Error();
    globalThis.fetch=async url=>new Response("fixture");
    const path="https://inputs.internal/data/company-issuer-daily-v1.json";
    if((await worker.fetch(new Request(path),env)).status!==200) throw Error();
    if((await worker.fetch(new Request(path+"?other=x"),env)).status!==404) throw Error();
    globalThis.fetch=async url=>new Response(new Uint8Array(6000001));
    const large=await worker.fetch(new Request('https://inputs.internal/data/news-store/2026-12.json'),env);
    if(large.status!==503)throw Error();
    """
    subprocess.run(["node", "--input-type=module"], input=code.encode(), check=True, timeout=15)


def _daily_proof():
    from datetime import date, timedelta
    ticker = "ref:XOSL:EQNR"
    common = dict(generation=8, payloadHash="a"*64)
    directory = dict(**common, companies=[dict(id=ticker, listingIds=[ticker], kind="listed")])
    start = date(2026,12,28)
    item = dict(id="c"*32, companyId=ticker, file="news-store/2026-12.json", row=3,
                kind="issuer_disclosure", topic="Other", published="2026-12-29T00:00:00Z")
    inputs = {f"{prefix}/{month}.json":dict(status="available", sha256="a"*64,
              sourceDate="2027-01-03") for month in ("2026-12","2027-01")
              for prefix in ("news-store","news-universe")}
    fields = dict(**common, schema=1, fromDate=str(start), throughDate="2027-01-03",truncated=False)
    feed = dict(**fields, eligible=1, items=[item], inputs=inputs)
    days = [dict(date=str(start+timedelta(days=i)),listed=dict(status="available",items=[]),
                 unlisted=dict(status="unavailable")) for i in range(7)]
    days[1]["listed"]["items"].append(dict(item,listingId=ticker))
    proof = dict(**fields, days=days, inputs={k:dict(v,capturedAt="2027-01-03T08:00:00Z")
                                            for k,v in inputs.items()})
    return directory, feed, proof


def test_compact_feed_counts_and_unknown():
    import json, hashlib
    from copy import deepcopy
    from trader.desk.research import audit_issuer_snapshot, IssuerReceipt, _pin
    ticker = "ref:XOSL:EQNR"
    control = dict(mode="paper",signals={ticker:"buy"},decisionAt="2027-01-03T10:00:00Z")
    stamp = "2027-01-03T09:00:00Z"
    def verify(directory, feed, proof, corrupt=False):
        raw = json.dumps(proof).encode()
        feed["issuerDailySha256"] = hashlib.sha256(raw).hexdigest()
        receipt = IssuerReceipt(_pin(control), stamp, _pin([stamp,directory,feed]))
        sources = {"company-issuer-daily-v1.json":raw + (b" " if corrupt else b"")}
        result = audit_issuer_snapshot(control,directory,feed,sources,receipt=receipt)
        return result["comparison"][0]["events"]
    case = _daily_proof()
    assert verify(*case) == 1
    assert verify(*case,corrupt=True) is None
    for change in ("day","input","listed","omit","listing","time","digest","generation","partial","dup"):
        directory,feed,proof = deepcopy(case)
        day = proof["days"][1]
        row = day["listed"]["items"][0]
        meta = proof["inputs"]["news-store/2026-12.json"]
        if change == "day": day["date"] = "2026-12-30"
        if change == "input": del proof["inputs"]["news-universe/2027-01.json"]
        if change == "listed": day["listed"] = {"status":"unavailable"}
        if change == "omit": day["listed"]["items"].clear()
        if change == "listing": row["listingId"] = "ref:XOSL:DNB"
        if change == "time": meta["capturedAt"] = "2027-01-03T11:00:00Z"
        if change == "digest": meta["sha256"] = "b"*64
        if change == "generation": proof["generation"] += 1
        if change == "partial": proof["truncated"] = True
        if change == "dup": day["listed"]["items"].append(row)
        assert verify(directory,feed,proof) is None, change
    directory,feed,proof = case
    feed.update(items=[],eligible=0)
    proof["days"][1]["listed"]["items"].clear()
    assert verify(directory,feed,proof) == 0

def test_compact_snapshot_uses_only_pinned_companion(monkeypatch):
    import asyncio, hashlib, json
    from datetime import datetime as clock, timezone
    from types import SimpleNamespace
    from trader import state

    class Clock(clock):
        @classmethod
        def now(cls, tz=None):
            return clock(2027,1,3,9,tzinfo=timezone.utc)

    monkeypatch.setattr(state, "datetime", Clock)
    directory, feed, proof = _daily_proof()
    payload = json.dumps(proof)
    feed["issuerDailySha256"] = hashlib.sha256(payload.encode()).hexdigest()
    fixtures = {"data/company-directory-v1.json":json.dumps(directory),
                "data/company-intelligence-v1.json":json.dumps(feed),
                "data/company-issuer-daily-v1.json":payload}
    calls = []
    async def get(env, path, limit):
        calls.append(path)
        return fixtures[path]
    monkeypatch.setattr(state,"_input",get)
    env = SimpleNamespace(STOCK_ENABLED="1")
    def capture():
        calls.clear()
        result = asyncio.run(state.capture_disclosures(env))
        assert calls == list(fixtures)
        return result
    snap = capture()
    assert snap[2] == {"company-issuer-daily-v1.json":payload.encode()}
    fixtures["data/company-issuer-daily-v1.json"] += " "
    assert capture() is None
    del fixtures["data/company-issuer-daily-v1.json"]
    calls.clear()
    assert asyncio.run(state.capture_disclosures(env)) is None
    assert len(calls) == 3


def test_owner_official_close_basis_and_cutoff():
    import json
    import pytest
    from trader.state import _stock_book
    from trader.strategies.crossover import _digest
    from tests.test_strategy import _csv_batch
    from tests.test_strategy import StockDB, _stock_fixture, _run_stock
    from datetime import datetime
    db = StockDB()
    for count in (30,31):
        doc = _stock_fixture(count)
        _run_stock(db, doc)
    now = datetime.fromisoformat(doc["asOf"])
    data = db.stored()
    state, log = data["state"], data["log"]
    state["calendar"] = _csv_batch()[1]["calendar"]
    state["calendar"]["id"] = "xosl-winter-2026-close"
    for row in log:
        row.update(basis="official_close", closeReceipt="a"*64)
        for fill in row["fills"]:
            fill["tradeAt"]=row["session"]+"T15:30:00Z"

    def read():
        state.update(log[-1])
        data["digest"]=_digest([state,log])
        return _stock_book(json.dumps(data),now)
    book=read()
    assert book["basis"]=="official_close" and len(book["fills"])==5
    assert "closeReceipt" not in json.dumps(book)
    log[0]["basis"]="unadjusted_last_trade"
    with pytest.raises(ValueError):
        read()
    log[0]["basis"]="official_close"
    log[-1]["fills"][0]["tradeAt"]=log[-1]["session"]+"T14:30:00Z"
    with pytest.raises(ValueError):
        read()
