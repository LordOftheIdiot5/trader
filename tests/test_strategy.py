"""Tests for the strategy interface and the worked example.

The interesting cases are all about silence: a strategy that trades when it
should not is the expensive failure, and "not enough data yet" is the state
it spends most of its life in.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace
from trader.strategies.crossover import advance_stock_trial

from datetime import datetime, timezone

import pytest

from trader.adapters.base import Position
from trader.strategies.crossover import Crossover
from trader.strategy import Context, PriceHistory

NOW = datetime(2026, 8, 25, tzinfo=timezone.utc)


def context(history, prices, positions=None, cash=10_000.0) -> Context:
    return Context(
        now=NOW,
        prices=prices,
        positions=positions or {},
        cash=cash,
        venue="paper",
        history=history,
    )


def feed(history, symbol, prices):
    for price in prices:
        history.record(symbol, price)
    return history


class TestPriceHistory:
    def test_mean_is_none_until_the_window_is_full(self):
        history = feed(PriceHistory(), "BTC/USD", [1, 2, 3])
        assert history.mean("BTC/USD", 5) is None
        assert history.mean("BTC/USD", 3) == pytest.approx(2.0)

    def test_unknown_symbol_is_none_not_an_error(self):
        assert PriceHistory().mean("NOPE", 3) is None

    def test_zero_and_negative_prices_are_dropped(self):
        # A dead feed reporting 0 would drag the average toward zero and read
        # as a crash the strategy would act on.
        history = feed(PriceHistory(), "BTC/USD", [100, 0, -5, 100])
        assert history.series("BTC/USD") == [100, 100]

    def test_the_ring_is_bounded(self):
        history = feed(PriceHistory(maxlen=10), "BTC/USD", range(1, 101))
        assert len(history.series("BTC/USD")) == 10
        assert history.series("BTC/USD")[0] == 91

    def test_window_must_be_positive(self):
        with pytest.raises(ValueError, match="window must be positive"):
            PriceHistory().mean("BTC/USD", 0)


class TestCrossoverConfiguration:
    def test_fast_must_be_shorter_than_slow(self):
        with pytest.raises(ValueError, match="must be shorter"):
            Crossover(("BTC/USD",), fast=30, slow=10)

    @pytest.mark.parametrize("allocation", [0, 1.5, -0.1])
    def test_allocation_must_be_a_sane_fraction(self, allocation):
        with pytest.raises(ValueError, match="allocation"):
            Crossover(("BTC/USD",), allocation=allocation)


class TestCrossoverSilence:
    """Most ticks should produce nothing. These are the cases that must."""

    def test_says_nothing_before_the_window_fills(self):
        strategy = Crossover(("BTC/USD",), fast=2, slow=4)
        history = feed(PriceHistory(), "BTC/USD", [100, 101])
        assert strategy.decide(context(history, {"BTC/USD": 101})) == []

    def test_says_nothing_when_the_price_is_missing(self):
        strategy = Crossover(("BTC/USD",), fast=2, slow=4)
        history = feed(PriceHistory(), "BTC/USD", [100, 101, 102, 103])
        assert strategy.decide(context(history, {})) == []

    def test_does_not_buy_twice_into_the_same_signal(self):
        strategy = Crossover(("BTC/USD",), fast=2, slow=4)
        history = feed(PriceHistory(), "BTC/USD", [100, 100, 100, 110, 120])
        held = {"BTC/USD": Position("BTC/USD", 1.0, 100.0)}
        assert strategy.decide(context(history, {"BTC/USD": 120}, held)) == []

    def test_does_not_sell_what_it_does_not_hold(self):
        # Without this it would emit a short on every downward cross.
        strategy = Crossover(("BTC/USD",), fast=2, slow=4)
        history = feed(PriceHistory(), "BTC/USD", [120, 120, 120, 100, 90])
        assert strategy.decide(context(history, {"BTC/USD": 90})) == []


class TestCrossoverSignals:
    def test_buys_when_fast_crosses_above_slow(self):
        strategy = Crossover(("BTC/USD",), fast=2, slow=4, allocation=0.1)
        history = feed(PriceHistory(), "BTC/USD", [100, 100, 100, 110, 130])
        [intent] = strategy.decide(context(history, {"BTC/USD": 130}, cash=10_000))

        assert intent.side == "buy"
        assert intent.symbol == "BTC/USD"
        assert intent.strategy == "crossover-2-4"
        # 10% of 10,000 at 130.
        assert intent.quantity == pytest.approx(1000 / 130, rel=1e-6)

    def test_sells_the_whole_position_on_the_downward_cross(self):
        strategy = Crossover(("BTC/USD",), fast=2, slow=4)
        history = feed(PriceHistory(), "BTC/USD", [130, 130, 130, 110, 90])
        held = {"BTC/USD": Position("BTC/USD", 2.5, 120.0)}
        [intent] = strategy.decide(context(history, {"BTC/USD": 90}, held))

        assert intent.side == "sell"
        assert intent.quantity == 2.5

    def test_sizing_shrinks_as_cash_shrinks(self):
        # A fixed fraction means a losing streak bets less, automatically.
        strategy = Crossover(("BTC/USD",), fast=2, slow=4, allocation=0.1)
        history = feed(PriceHistory(), "BTC/USD", [100, 100, 100, 110, 130])

        [rich] = strategy.decide(context(history, {"BTC/USD": 130}, cash=10_000))
        [poor] = strategy.decide(context(history, {"BTC/USD": 130}, cash=1_000))
        assert poor.quantity == pytest.approx(rich.quantity / 10)

    def test_handles_several_symbols_independently(self):
        strategy = Crossover(("BTC/USD", "ETH/USD"), fast=2, slow=4, allocation=0.1)
        history = PriceHistory()
        feed(history, "BTC/USD", [100, 100, 100, 110, 130])
        feed(history, "ETH/USD", [100, 100, 100, 100, 100])

        intents = strategy.decide(
            context(history, {"BTC/USD": 130, "ETH/USD": 100})
        )
        assert [i.symbol for i in intents] == ["BTC/USD"]


class TestHistoryPersistence:
    """History has to survive a restart, or the desk goes blind after every
    deploy for as long as it takes to re-collect 30 observations."""

    def test_a_round_trip_preserves_the_series(self, tmp_path):
        path = tmp_path / "history.json"
        feed(PriceHistory(), "BTC/USD", [1, 2, 3]).save(path)
        assert PriceHistory.load(path).series("BTC/USD") == [1, 2, 3]

    def test_a_missing_file_is_an_empty_history_not_a_crash(self, tmp_path):
        assert len(PriceHistory.load(tmp_path / "nope.json")) == 0

    def test_a_corrupt_file_does_not_stop_the_engine_starting(self, tmp_path):
        # An hour of silence beats a crash loop.
        path = tmp_path / "history.json"
        path.write_text("{not json at all")
        assert len(PriceHistory.load(path)) == 0

    def test_junk_values_are_skipped_not_fatal(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text('{"BTC/USD": [1, "x", null, 3]}')
        assert PriceHistory.load(path).series("BTC/USD") == [1, 3]

    def test_the_bound_is_reapplied_on_load(self, tmp_path):
        path = tmp_path / "history.json"
        feed(PriceHistory(maxlen=500), "BTC/USD", range(1, 101)).save(path)
        assert len(PriceHistory.load(path, maxlen=10).series("BTC/USD")) == 10

    def test_the_write_is_atomic(self, tmp_path):
        # Write-then-rename: a crash mid-write must leave the old file intact.
        path = tmp_path / "history.json"
        feed(PriceHistory(), "BTC/USD", [1, 2]).save(path)
        feed(PriceHistory(), "BTC/USD", [9, 9, 9]).save(path)
        assert PriceHistory.load(path).series("BTC/USD") == [9, 9, 9]
        assert not list(tmp_path.glob("*.tmp")), "no temp file left behind"


# Local SQLite with the same two calls as the private D1 binding.
class StockDB:
    def __init__(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("CREATE TABLE stock_trial(id INTEGER PRIMARY KEY, envelope TEXT)")
        self.connection.execute("INSERT INTO stock_trial VALUES(1,'{}')")
        self.race = False

    def prepare(self, sql):
        self.sql = sql
        return self

    def bind(self, *args):
        self.args = args
        return self

    async def first(self, key):
        assert key == "envelope"
        return self.connection.execute(self.sql).fetchone()[0]

    async def run(self):
        if self.race:
            self.connection.execute("UPDATE stock_trial SET envelope='changed'")
        result = self.connection.execute(self.sql, self.args)
        return SimpleNamespace(meta=SimpleNamespace(changes=result.rowcount))

    def stored(self):
        return json.loads(self.connection.execute("SELECT envelope FROM stock_trial").fetchone()[0])


_LISTINGS = {"EQNR": "NO0010096985", "DNB": "NO0010161896", "MOWI": "NO0003054108",
             "TEL": "NO0010063308", "ORK": "NO0003733800"}
_DAYS = [date(2026, 12, 1) + timedelta(days=i) for i in range(62)]
_SESSIONS = [str(d) for d in _DAYS if d.weekday() < 5 and str(d) not in
             {"2026-12-24", "2026-12-25", "2026-12-31", "2027-01-01"}]


def _stock_fixture(n=30, price=None):
    """Made-up marks, real reviewed session boundaries. Never call a provider."""
    def bar(i):
        day = _SESSIONS[i]
        return dict(date=day, lastTradePrice=str(i+100 if price is None else price(i)),
                    lastTradeAt=day + "T15:18:00Z", observedAt=_SESSIONS[i+1] + "T06:00:00+00:00",
                    sourceSha256=hashlib.sha256(day.encode()).hexdigest(), observedEligibleTrades=10)
    rows = [dict(listingId="ref:XOSL:" + k, isin=isin,
                 observations=[bar(i) for i in range(max(0, n-30), n)])
            for k, isin in _LISTINGS.items()]
    return dict(schemaVersion=1, source="Euronext", mic="XOSL", currency="NOK",
                classification="observed_central_order_book_last_trade_not_official_close",
                officialClose=False, publicPublicationAllowed=False, commercialExportAllowed=False,
                sourceWindow="PREVIOUS_TRADING_DAY", asOf=_SESSIONS[n] + "T07:00:00Z",
                calendar={"id": "cash-dec2026-jan2027-v3", "from": "2026-12-01",
                          "through": "2027-01-31", "sessions": list(_SESSIONS)},
                grant=dict(id="xosl-private-paper-v1", validFrom="2026-12-01",
                           validUntil="2027-02-28", privatePaper=True, derivedRetention=True),
                listings=rows)


def _run_stock(db, doc, *, now=None, status=200, redirected=False, text=None):
    async def fetch(url, *, redirect):
        assert url == "https://stock.internal/v1/xosl/paper" and redirect == "error"

        async def body():
            return json.dumps(doc) if text is None else text
        return SimpleNamespace(status=status, text=body, redirected=redirected)
    clock = now or datetime.fromisoformat(doc["asOf"].replace("Z", "+00:00"))
    return asyncio.run(advance_stock_trial(db, clock, fetch))


@pytest.mark.parametrize("status, count", [(503, 1), (502, 2)])
def test_oslo_retry_independent_of_crypto_failure(monkeypatch, status, count):
    from trader import benchmark
    doc = _stock_fixture()
    db = StockDB()
    now = datetime.fromisoformat(doc["asOf"].replace("Z", "+00:00"))
    calls = []

    async def clock():
        return now + timedelta(seconds=2)

    async def fetch(url, *, redirect):
        calls.append(url)
        assert url == "https://stock.internal/v1/xosl/paper" and redirect == "error"

        async def body():
            return json.dumps(doc)
        return SimpleNamespace(status=status if len(calls) == 1 else 200, text=body)

    monkeypatch.setattr(benchmark, "_retry_time", clock)
    env = SimpleNamespace(STOCK_DB=db, STOCK_ENABLED="1", STOCK_SOURCE=SimpleNamespace(fetch=fetch))
    with pytest.raises(RuntimeError, match="crypto") as stopped:
        asyncio.run(benchmark.scheduled_paper(env, now, None))
    assert len(calls) == count
    if count == 2:
        assert "stocks" not in str(stopped.value)
        assert len(db.stored()["log"]) == 1
    else:
        assert "stocks" in str(stopped.value)
        assert not db.stored()


def test_oslo_true_gap_preserves_pending_orders():
    from trader.benchmark import PaperGap
    db = StockDB()
    assert _run_stock(db, _stock_fixture(30)) == "recorded"
    before = db.stored()
    assert before["state"]["pending"]
    with pytest.raises(PaperGap, match=_SESSIONS[30]):
        _run_stock(db, _stock_fixture(32))
    assert db.stored() == before


async def _late_stock_clock():
    return datetime(2027, 1, 18, 23, 0, 1, tzinfo=timezone.utc)


def test_oslo_retry_cannot_cross_local_midnight(monkeypatch):
    from trader import benchmark
    db = StockDB()
    calls = []

    async def unavailable(url, **kwargs):
        calls.append(url)
        raise TimeoutError()

    monkeypatch.setattr(benchmark, "_retry_time", _late_stock_clock)
    env = SimpleNamespace(STOCK_DB=db, STOCK_ENABLED="1", STOCK_SOURCE=SimpleNamespace(fetch=unavailable))
    now = datetime(2027, 1, 18, 22, 59, 59, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="stocks"):
        asyncio.run(benchmark.scheduled_paper(env, now, None))
    assert len(calls) == 1 and not db.stored()


def test_oslo_first_decision_and_next_mark_costs():
    db = StockDB()
    partial = _stock_fixture()
    partial["listings"][0]["observations"] = partial["listings"][0]["observations"][1:]
    assert _run_stock(db, partial) == "recorded"
    warm = db.stored()["state"]
    assert warm["readiness"]["ref:XOSL:EQNR"] == 29 and not warm["signals"]
    assert warm["equity"] == 100000 and not warm["pending"] and not warm["benchmark"]
    assert _run_stock(db, _stock_fixture(31)) == "recorded"
    first = db.stored()["state"]
    assert len(first["pending"]) == 5 and not first["holdings"]
    assert set(first["signals"].values()) == {"buy"}
    assert first["equity"] == first["cashBenchmark"] and first["benchmark"] is None
    assert _run_stock(db, _stock_fixture(32)) == "recorded"
    saved = db.stored()
    settled = saved["state"]
    assert settled["equity"] == pytest.approx(100000 - 5 * 15 * 131 * .002001)
    assert settled["costs"] == pytest.approx(100000 - settled["equity"])
    assert len(settled["fills"]) == 5 and settled["currency"] == "NOK"
    assert all(f["decisionAt"] < f["tradeAt"] for f in settled["fills"])
    assert 99790 < settled["benchmark"]["equity"] < settled["equity"]
    assert _run_stock(db, _stock_fixture(32)) == "duplicate"
    assert db.stored() == saved


@pytest.mark.parametrize("field,value", [
    ("source", "Yahoo"), ("mic", "MERK"), ("currency", "USD"),
    ("officialClose", True), ("publicPublicationAllowed", True),
    ("commercialExportAllowed", True), ("schemaVersion", True),
    ("classification", "close"), ("sourceWindow", "CURRENT_DAY"),
    ("grant.privatePaper", 1), ("grant.derivedRetention", False),
    ("grant.id", "any"), ("grant.validUntil", "2027-01-01"),
    ("grant.validFrom", "2027-01-30"), ("grant", None),
    ("listings.0.isin", "NO0010161896"), ("listings.0.listingId", "ref:XOSL:DNB"),
    ("listings.0.observations.29.date", "2026-12-23"),
    ("listings.0.observations.28.observedEligibleTrades", True),
    ("listings.0.observations.12.sourceSha256", "a"*64),
    ("listings.0.observations.27.lastTradePrice", "nan"),
    ("listings.0.observations.27.lastTradePrice", "0"),
    ("listings.0.observations.27.lastTradePrice", "64"),
    ("listings.0.observations.27.corporateAction", "split"),
    ("listings.0.observations.29.observedAt", _SESSIONS[30]+"T08:00:00Z"),
    ("listings.0.observations.29.lastTradeAt", _SESSIONS[28]+"T15:00:00Z"),
    ("calendar.through", "2027-01-01"), ("calendar.sessions.17", "2026-12-24"),
    ("calendar.sessions.0", "2026-12-05"), ("calendar.sessions", _SESSIONS[1:]),
])
def test_refuse_stock_inputs(field, value):
    db, doc = StockDB(), _stock_fixture()
    keys = field.split(".")
    obj = doc
    for key in keys[:-1]:
        obj = obj[int(key) if key.isdigit() else key]
    obj[int(keys[-1]) if keys[-1].isdigit() else keys[-1]] = value
    with pytest.raises(ValueError):
        _run_stock(db, doc)
    assert db.stored() == {}


def test_holiday_stale_file_cannot_advance_warmup():
    db = StockDB()
    n = _SESSIONS.index("2026-12-28")
    prior = _stock_fixture(n)
    assert _run_stock(db, prior) == "recorded"
    saved = db.stored()
    assert saved["state"]["session"] == "2026-12-23"
    prior["asOf"] = "2026-12-29T07:00:00Z"
    with pytest.raises(ValueError):
        _run_stock(db, prior)
    assert db.stored() == saved
    assert _run_stock(db, _stock_fixture(n+1)) == "recorded"


def test_overlap_gap_and_revisions_do_not_change_the_ledger():
    db = StockDB()
    _run_stock(db, _stock_fixture())
    initial = db.stored()
    for n in [29, 30, 31, 32]:
        doc = _stock_fixture(n)
        if n in (30, 31):
            doc["listings"][2]["observations"][-2]["lastTradePrice"] = "131"
        with pytest.raises(ValueError):
            _run_stock(db, doc)
        assert db.stored() == initial


def test_late_decision_does_not_fill_an_already_seen_trade():
    db = StockDB()
    doc = _stock_fixture()
    doc["asOf"] = _SESSIONS[30] + "T17:00:00Z"
    _run_stock(db, doc)
    _run_stock(db, _stock_fixture(31))
    assert not db.stored()["state"]["fills"]
    _run_stock(db, _stock_fixture(32))
    assert len(db.stored()["state"]["fills"]) == 5


def test_projection_latency_and_binding_failures():
    db, doc = StockDB(), _stock_fixture()
    now = datetime.fromisoformat(doc["asOf"].replace("Z", "+00:00"))
    for opts in [dict(status=503), dict(redirected=True), dict(text='{"grant":1,"grant":2}'),
                 dict(now=now-timedelta(seconds=61)), dict(now=now+timedelta(minutes=6))]:
        with pytest.raises(ValueError):
            _run_stock(db, doc, **opts)
    with pytest.raises(ValueError):
        asyncio.run(advance_stock_trial(db, now, None))
    assert db.stored() == {}
    assert _run_stock(db, doc, now=now-timedelta(seconds=3)) == "recorded"


def test_ledger_race_and_tampering():
    db = StockDB()
    db.race = True
    with pytest.raises(ValueError):
        _run_stock(db, _stock_fixture())
    db = StockDB()
    _run_stock(db, _stock_fixture())
    data = db.stored()
    data["state"]["cash"] = 777
    db.connection.execute("UPDATE stock_trial SET envelope=?", (json.dumps(data),))
    with pytest.raises(ValueError):
        _run_stock(db, _stock_fixture(31))


def test_simulated_drawdown_halts_future_decisions():
    db = StockDB()

    def price(i):
        return 100 if i < 30 else [105, 130, 160, 195, 240, 185, 142, 110, 85][i-30]

    for n in range(30, 40):
        status = _run_stock(db, _stock_fixture(n, price))
        if status == "halted":
            break
    assert status == "halted"
    saved = db.stored()
    assert saved["state"]["halted"] and not saved["state"]["pending"]
    assert _run_stock(db, _stock_fixture(n, price)) == "halted"
    assert db.stored() == saved


def test_daily_after_close_invocations_keep_original_instruction():
    db = StockDB()
    for n in (30, 31, 32):
        doc = _stock_fixture(n)
        doc["asOf"] = _SESSIONS[n] + "T18:00:00Z"
        assert _run_stock(db, doc) == "recorded"
    first, second, third = db.stored()["log"]
    assert first["pending"] == second["pending"]
    assert not second["fills"] and not second["benchmark"]
    assert len(third["fills"]) == 5 and third["benchmark"]
    assert all(f["decisionAt"] == first["decisionAt"] for f in third["fills"])
    assert third["basketDecisionAt"] == first["decisionAt"]


def test_empty_or_late_data_cannot_advance_a_funded_trial():
    db = StockDB()
    _run_stock(db, _stock_fixture())
    _run_stock(db, _stock_fixture(31))
    old = db.stored()
    for row in ([], [{"lastTradeAt": _SESSIONS[31] + "T22:00:00Z"}]):
        doc = _stock_fixture(32)
        if row:
            doc["listings"][0]["observations"][-1].update(row[0])
        else:
            doc["listings"][0]["observations"] = []
        with pytest.raises(ValueError):
            _run_stock(db, doc)
        assert db.stored() == old


def test_future_calendar_extension_requires_matching_overlap():
    db = StockDB()
    _run_stock(db, _stock_fixture(30))
    doc = _stock_fixture(31)
    doc["calendar"].update(id="xosl-extra", through="2027-02-02")
    doc["calendar"]["sessions"].extend(["2027-02-01", "2027-02-02"])
    assert _run_stock(db, doc) == "recorded"
    doc["calendar"]["sessions"].remove("2027-02-01")
    with pytest.raises(ValueError):
        _run_stock(db, doc)


@pytest.mark.parametrize("stamp,eligible", [
    ("07:59:59Z", False), ("08:00:00Z", True), ("15:30:00Z", True),
    ("15:30:00.000001Z", False), ("22:00:00Z", False),
])
def test_oslo_reviewed_session_window(stamp, eligible):
    doc = _stock_fixture()
    doc["listings"][0]["observations"][-1]["lastTradeAt"] = _SESSIONS[29] + "T" + stamp
    if eligible:
        assert _run_stock(StockDB(), doc) == "recorded"
    else:
        with pytest.raises(ValueError):
            _run_stock(StockDB(), doc)


def test_effective_decision_includes_service_clock_latency():
    db = StockDB()
    doc = _stock_fixture()
    doc["asOf"] = _SESSIONS[30] + "T15:18:02Z"
    clock = datetime.fromisoformat(_SESSIONS[30] + "T15:17:59+00:00")
    _run_stock(db, doc, now=clock)
    _run_stock(db, _stock_fixture(31))
    assert not db.stored()["state"]["fills"]


# Synthetic dates and amounts only. Never use an order adapter in this comparison.
def _contest(prices=None, weeks=False):
    from trader.benchmark import Holdout, Mark
    prices = prices or list(range(100, 136))
    symbols = ("BTC/USD",)
    clocks = tuple(NOW + timedelta(days=i) for i in range(len(prices)))
    if weeks:
        symbols = tuple("ref:XOSL:" + name for name in _LISTINGS)
        clocks = tuple(datetime.fromisoformat(d+"T15:00:00+00:00") for d in _SESSIONS[:len(prices)])
    rows = tuple(tuple(Mark(symbol, price, stamp, stamp) for symbol in symbols)
                 for stamp, price in zip(clocks, prices))
    plan = Holdout(symbols, clocks[29], clocks[30:], 100000, 7*86400, 10, 0, 10, 100, 500)
    return plan, rows[:30], rows[30:]


def test_offline_contenders_use_previous_mark_and_charge_the_same_costs():
    from trader.strategy import simulate_contenders
    from trader.benchmark import evaluate_holdout
    args = _contest()
    results = simulate_contenders(*args, currency="USD")
    assert results == simulate_contenders(*args, currency="USD")
    assert tuple(results) == ("sma_10_30", "momentum_20", "breakout_20_10")
    for rows in results.values():
        first = rows[0]
        assert first.units == (round(2000 / 129, 8),)
        assert first.decision_at == args[0].training_end < first.at
        assert first.cash == pytest.approx(100000 - first.units[0]*130*1.002)
        costs = evaluate_holdout(args[0], rows)["strategy"]
        assert costs["fees"] == costs["slippage"] > 0
        assert all(r.status == "hold" for r in rows[1:])


def test_future_move_changes_equity_but_never_the_preceding_order():
    from trader.strategy import simulate_contenders
    a = simulate_contenders(*_contest(), currency="USD")
    b = simulate_contenders(*_contest(list(range(100, 131))+[80, 78, 77, 76]), currency="USD")
    for label in a:
        assert a[label][0] == b[label][0]
        assert a[label][1].units == b[label][1].units
        assert a[label][1].equity != b[label][1].equity
        assert all(row.units[0] >= 0 for row in b[label])
    for label in ("breakout_20_10", "momentum_20"):
        assert b[label][2].units == (0,) and b[label][2].status == "rebalance"


def test_competing_rules_distinguish_a_retracement_and_hold_flat():
    from trader.strategy import simulate_contenders
    data = _contest([90]*20+[110]*9+[100]*5)
    rows = simulate_contenders(*data, currency="USD")
    assert rows["sma_10_30"][0].units == (20,)
    assert rows["momentum_20"][0].units == (20,)
    assert rows["breakout_20_10"][0].units == (0,)
    for run in simulate_contenders(*_contest([100]*34), currency="USD").values():
        assert all(step.equity == 100000 and step.status == "hold" for step in run)


def test_oslo_contenders_require_reviewed_sessions_and_whole_shares():
    from trader.strategy import simulate_contenders
    p, warm, rows = _contest(weeks=True)
    for run in simulate_contenders(p, warm, rows, currency="NOK").values():
        assert run[0].units == (15,)*5
    with pytest.raises(ValueError):
        simulate_contenders(p, warm[:12]+warm[13:]+rows[:1], rows, currency="NOK")


@pytest.mark.parametrize("fault", [
    "late", "same", "warmup", "gap", "nan", "currency", "symbol", "schedule",
    "stale", "duplicate", "cost", "overdraft", "limit", "bad_warm", "unfinished",
])
def test_competition_fails_as_a_unit(fault):
    from dataclasses import replace
    from trader.strategy import simulate_contenders
    plan, warm, rows = _contest()
    currency = "USD"
    mark = rows[0][0]
    if fault == "late":
        mark = replace(mark, available=mark.available+timedelta(seconds=1))
    elif fault == "same":
        mark = replace(mark, observed=plan.training_end)
    elif fault == "warmup":
        warm = warm[1:]
    elif fault == "gap":
        rows = rows[:2]+rows[3:]
        plan = replace(plan, dates=plan.dates[:2]+plan.dates[3:])
    elif fault == "nan":
        mark = replace(mark, price=float("nan"))
    elif fault == "currency":
        currency = "NOK"
    elif fault == "symbol":
        mark = replace(mark, symbol="ETH/USD")
    elif fault == "schedule":
        plan = replace(plan, dates=plan.dates[1:])
    elif fault == "stale":
        plan = replace(plan, max_age_seconds=100)
    elif fault == "duplicate":
        warm = warm[:5]+warm[4:5]+warm[6:]
    elif fault == "cost":
        plan = replace(plan, fee_bps=-1)
    elif fault == "overdraft":
        mark = replace(mark, price=10**7)
    elif fault == "limit":
        plan = replace(plan, max_turnover_pct=1)
    elif fault == "bad_warm":
        warm = warm[:-1]+((replace(warm[-1][0], available=plan.dates[0]),),)
    elif fault == "unfinished":
        warm = warm[:-1]+((replace(warm[-1][0], observed=plan.training_end-timedelta(hours=1)),),)
    with pytest.raises(ValueError):
        simulate_contenders(plan, warm, ((mark,),)+rows[1:], currency=currency)


def _committed_crypto_research(tmp_path, n=33):
    from tests.test_state import _private_trial
    from tests.test_benchmark import _snapshot
    trial, now = _private_trial(tmp_path, n)
    archive = []
    for key, asset in _snapshot(n)[0]["assets"].items():
        for row in asset["days"]:
            stamp = row["asOf"]
            archive.append(dict(asset_id=key, symbol=asset["symbol"], currency="USD",
                                utc_day=stamp[:10], observed_at=stamp,
                                received_at=stamp[:11]+"02:00:00Z", price=row["close"],
                                market_cap=10000, volume=150 if stamp[:10] == str(now.date()) else 100))
    return dict(as_of=now, crypto_rows=archive, crypto_envelope=json.dumps(trial.state()))


def test_offline_pass_reports_eligible_rules_without_changing_the_book(tmp_path):
    from copy import deepcopy
    from trader.strategy import private_research_pass
    case = _committed_crypto_research(tmp_path)
    before = deepcopy(case)
    result = private_research_pass(**case)
    assert case == before and result == private_research_pass(**case)
    assert result["mode"] == "research_only" and result["stocks"]["status"] == "inactive"
    book = result["crypto"]
    assert book["status"] == "active" and book["readyDays"] == book["timelyDays"] == 33
    assert book["trends"]["breadth"] == 1
    eth = book["trends"]["assets"]["ETH"]
    assert eth["relative_volume"] == eth["turnover_pct"] == 1.5
    assert eth["volatility_pct"] > 0
    group = book["comparison"]
    assert group["sessions"] == 3 and group["insufficient_history"] is True
    assert set(group["rules"]) == {"sma_10_30", "momentum_20", "breakout_20_10"}
    assert group["rules"]["sma_10_30"]["net_pct"] > group["rules"]["sma_10_30"]["stress_pct"]
    assert all(item not in json.dumps(result) for item in
               ("pending", "holdings", "received_at", "cash", "ledger", "quantity"))


@pytest.mark.parametrize("reason", ["backfill", "gap", "duplicate", "future", "delayed",
                                     "ambiguous", "mismatch", "corrupt", "short", "wrong_day"])
def test_invalid_or_late_research_never_produces_contender_performance(tmp_path, reason):
    from trader.strategy import private_research_pass
    args = _committed_crypto_research(tmp_path, 31 if reason == "short" else 33)
    rows, now = args["crypto_rows"], args["as_of"]
    if reason == "backfill":
        for item in rows:
            item["received_at"] = now.isoformat()
    elif reason == "gap":
        del rows[10]
    elif reason == "duplicate":
        rows.append(dict(rows[10]))
    elif reason == "future":
        rows[-1]["received_at"] = (now+timedelta(seconds=1)).isoformat()
    elif reason == "delayed":
        args["as_of"] = now+timedelta(hours=2)
        rows[-1]["received_at"] = (now+timedelta(hours=1)).isoformat()
    elif reason == "ambiguous":
        rows[-1]["symbol"] = "BTC"
    elif reason == "mismatch":
        rows[-1]["price"] += 1
    elif reason == "corrupt":
        args["crypto_envelope"] = "private-secret"
    elif reason == "wrong_day":
        args["as_of"] += timedelta(days=1)
    result = private_research_pass(**args)
    book = result["crypto"]
    assert not book["comparison"]["rules"]
    assert book["comparison"]["insufficient_history"]
    if reason == "backfill":
        assert book["timelyDays"] == 1 and book["trends"]["breadth"] == 1
    if reason == "corrupt":
        assert book["status"] == "invalid" and "private-secret" not in json.dumps(result)
    if reason == "wrong_day":
        assert book["status"] == "stale"


def test_missing_optional_analytics_remain_unknown(tmp_path):
    from trader.strategy import private_research_pass
    args = _committed_crypto_research(tmp_path)
    args["crypto_rows"][-1].update(volume=None, market_cap=0)
    book = private_research_pass(**args)["crypto"]
    assert book["comparison"]["rules"]
    asset = book["trends"]["assets"]["XRP"]
    assert asset["relative_volume"] is asset["turnover_pct"] is None
    with pytest.raises(ValueError):
        private_research_pass(as_of=NOW.replace(tzinfo=None), crypto_rows=[])


def test_research_never_substitutes_later_data_for_an_earlier_gap(tmp_path):
    from trader.strategy import private_research_pass
    sample = _committed_crypto_research(tmp_path, 35)
    sample["crypto_rows"][2]["received_at"] = sample["as_of"].isoformat()
    report = private_research_pass(**sample)["crypto"]
    assert report["readyDays"] == 35 and report["timelyDays"] == 32
    assert report["comparison"]["sessions"] == 2
    sample["crypto_rows"] = []
    empty = private_research_pass(**sample)["crypto"]
    assert empty["status"] == "active" and empty["dataStatus"] == "unavailable"
    assert empty["trends"]["assets"]["ETH"]["relative_volume"] is None
    assert not empty["comparison"]["rules"]


@pytest.mark.parametrize("mode", ["allowed", "blocked", "missing", "partial"])
def test_volume_shadow_does_not_change_controls(tmp_path, monkeypatch, mode):
    from datetime import timedelta
    from copy import deepcopy
    from trader.adapters import quotes
    from trader.strategy import private_research_pass

    case = _committed_crypto_research(tmp_path)
    before = deepcopy(case)
    reference = private_research_pass(**case)["crypto"]["comparison"]["rules"]

    def evidence(ledger, rows, now):
        marks = {}
        # The final close cannot be used to confirm the preceding decision.
        for i in (4, 3, 2):
            date = str(now.date() - timedelta(days=i))
            marks[date] = {s+"/USD": mode == "allowed" for s in ("BTC","ETH","SOL","XRP")}
        if mode == "partial":
            marks[date]["SOL/USD"] = None
        if mode == "missing":
            del marks[date]
        return marks

    monkeypatch.setattr(quotes, "volume_confirmations", evidence, raising=False)
    result = private_research_pass(**case)["crypto"]["comparison"]
    assert case == before and result["rules"] == reference
    experiment = result["volume_shadow"]
    if mode in ("missing", "partial"):
        assert experiment == {"status": "unavailable"}
    elif mode == "allowed":
        assert experiment == dict(status="ready", **reference["sma_10_30"])
    else:
        assert experiment["net_pct"] == experiment["turnover_pct"] == 0
        assert experiment["passive_pct"] == reference["sma_10_30"]["passive_pct"]


def test_weak_volume_never_blocks_a_trend_exit():
    from trader.strategy import _simulate_rules
    plan, warm, marks = _contest([100]*29 + [110, 80, 75])
    flags = {str(batch[0].observed.date()-timedelta(days=1)): {"BTC/USD": allowed}
             for batch, allowed in [(warm[-1], True), (marks[0], False)]}
    buy, sell = _simulate_rules(plan, warm, marks, currency="USD",
                                confirmations=flags)["sma_10_30"]
    assert buy.units[0] > 0 and sell.units == (0,)
    assert buy.at == sell.decision_at < sell.at


def _official_inputs(n):
    from trader.strategies.crossover import _digest, _OSLO
    base = _stock_fixture(n)
    grant = dict(base["grant"], id="xosl-official-close-history-v1",
                 calendarSha256=_digest(base["calendar"]), instruments=dict(_OSLO))
    docs = []
    for day in _SESSIONS[:n]:
        rows = [dict(listingId=k, isin=v, currency="NOK", mic="XOSL", close=100,
                     date=day, sourceUrl=f"https://live.euronext.com/en/product/equities/{v}-XOSL")
                for k,v in _OSLO.items()]
        docs.append(dict(schemaVersion=1, source="Euronext", sourceUrl="https://live.euronext.com/",
                         session=day, generated=day+"T20:00:00Z", rows=rows))
    return docs, dict(calendar=base["calendar"], grant=grant, now=datetime.fromisoformat(base["asOf"]))


@pytest.mark.parametrize("n", [18,29,30,36])
def test_official_history_independent_of_execution(n):
    from trader.strategies.crossover import official_close_history
    docs, args = _official_inputs(n)
    def read():
        return official_close_history([json.dumps(d) for d in reversed(docs)], **args)
    result = read()
    assert set(result["consecutive"].values()) == {n}
    assert result["status"] == ("ready" if n >= 30 else "warming")
    assert "fills" not in result and "pending" not in result
    if n >= 30:
        assert [d for d, _ in result["warmup"]] == _SESSIONS[n-30:n]
    del docs[-4]
    assert min(read()["consecutive"].values()) == 3 and "warmup" not in read()
    docs[-1]["rows"][0].update(priceStatus="retained",date=_SESSIONS[0])
    assert read()["status"] == "incomplete"
    args["grant"] = None
    assert read() == {"status": "rights_required"}


@pytest.mark.parametrize("issue", ["grant", "calendar", "rights", "issuer", "conflict",
                                   "future", "duplicate", "exchange", "currency", "trade", "nan"])
def test_official_history_fail_closed(issue):
    from trader.strategies.crossover import official_close_history
    docs, args = _official_inputs(30)
    row = docs[-1]["rows"][0]
    if issue == "grant": args["grant"]["id"] = "xosl-private-paper-v1"
    if issue == "calendar": args["calendar"]["sessions"].pop(0)
    if issue == "rights": args["grant"]["privatePaper"] = 1
    if issue == "issuer": row["isin"] = docs[-1]["rows"][1]["isin"]
    if issue == "conflict": docs[-1]["rows"].append(dict(row,close=101))
    if issue == "future": docs[-1]["generated"] = "2027-02-02T00:00:00Z"
    if issue == "duplicate": docs.append(docs[-1])
    if issue == "exchange": row["mic"] = "XNAS"
    if issue == "currency": row["currency"] = "USD"
    if issue == "trade": row["lastTradePrice"] = "110"
    if issue == "nan": row["close"] = float("nan")
    with pytest.raises(ValueError):
        official_close_history([json.dumps(d) for d in docs], **args)


def test_extended_reviewed_calendar_warms_only_latest_thirty():
    from trader.strategies.crossover import official_close_history, _digest
    docs, args = _official_inputs(30)
    # Synthetic calendar extension, independently pinned by the test policy.
    earlier = [date(2026, 12, 1)-timedelta(days=i) for i in range(1, 160)]
    prefix = list(reversed([str(d) for d in earlier if d.weekday() < 5][:90]))
    args["calendar"].update({"id":"fixture-extended", "from":prefix[0],
                             "sessions":prefix + _SESSIONS})
    args["grant"].update(calendarSha256=_digest(args["calendar"]), validFrom=prefix[0])
    history = [dict(docs[0],session=d,generated=d+"T20:00:00Z",
                    rows=[dict(row,date=d) for row in docs[0]["rows"]]) for d in prefix] + docs
    result = official_close_history(list(map(json.dumps, history)), **args)
    assert min(result["consecutive"].values()) == 120
    assert len(result["warmup"]) == 30 and result["warmup"][0][0] == _SESSIONS[0]
    history[-1]["generated"] = history[-1]["session"]+"T09:30:00Z"
    with pytest.raises(ValueError):
        official_close_history(list(map(json.dumps, history)), **args)


def _tick(at, price=100, symbol="ETH/USD", lag=0):
    return dict(type="quote", at=at.isoformat(),
                quote=dict(symbol=symbol, price=str(price), source="alchemy",
                           observed_at=(at - timedelta(seconds=lag)).isoformat(),
                           received_at=at.isoformat()))


def _intent(at, key="one", **options):
    return dict(dict(type="order", id=key, at=at.isoformat(), symbol="ETH/USD",
                     quantity=1.0, side="buy"), **options)


def test_anytime_paper_intent_needs_later_mark_and_is_replayable():
    from trader.strategy import replay_intraday

    start = datetime(2026, 12, 27, 23, 59, 47, tzinfo=timezone.utc)
    intent = _intent(start)
    events = [intent, intent, _tick(start), _tick(start + timedelta(seconds=5), lag=5)]
    waiting = replay_intraday(15, events)
    assert len(waiting["pending"]) == 1 and not waiting["outcomes"]
    tick = _tick(start + timedelta(seconds=23), 120)
    events.extend([tick, tick])
    book = replay_intraday(15, events)
    assert book == replay_intraday(15, json.loads(json.dumps(events)))
    [outcome] = book["outcomes"]
    assert outcome["status"] == "filled" and outcome["observed_at"] == tick["at"]
    assert outcome["id"] == "one" and outcome["price"] == pytest.approx(120.12)
    assert book["cash"] == pytest.approx(100_000 - 120.12 * 1.001)
    assert book["holdings"] == {"ETH/USD": 1.0}
    assert not book["pending"]


def test_anytime_cancel_expire_and_decline():
    from trader.strategy import replay_intraday

    events = [_intent(NOW), dict(type="cancel", at=NOW.isoformat(), id="one"),
              _intent(NOW, "two"), _tick(NOW + timedelta(minutes=5)),
              _intent(NOW + timedelta(minutes=6), "three", quantity=100),
              _tick(NOW + timedelta(minutes=7))]
    book = replay_intraday(60, events)
    assert [o["status"] for o in book["outcomes"]] == ["cancelled", "expired", "rejected"]
    assert book["cash"] == 100_000 and not book["holdings"]


def test_drawdown_cancels_before_filling_and_restart_keeps_stop():
    from trader.strategy import replay_intraday

    second = timedelta(seconds=1)
    events = [_intent(NOW, quantity=90), _tick(NOW + second),
              _intent(NOW + 2*second, "two", side="sell"), _tick(NOW + 3*second, 40),
              _tick(NOW + timedelta(days=1))]
    book = replay_intraday(60, events)
    assert book["halted"] and not book["pending"] and book["holdings"] == {"ETH/USD": 90}
    assert [o["status"] for o in book["outcomes"]] == ["filled", "halted"]
    assert replay_intraday(60, json.loads(json.dumps(events))) == book


@pytest.mark.parametrize("replacement", [
    dict(source="other"), dict(symbol="DNB/NOK"), dict(price="NaN"), dict(price="0"),
    dict(price=True), dict(received_at=(NOW + timedelta(seconds=1)).isoformat()),
    dict(observed_at=(NOW + timedelta(seconds=1)).isoformat()),
    dict(observed_at=(NOW - timedelta(seconds=121)).isoformat()), dict(price="101"),
    dict(observed_at=(NOW - timedelta(seconds=1)).isoformat()), dict(currency="NOK"),
])
def test_intraday_rejects_unusable_or_conflicting_observations(replacement):
    from trader.strategy import replay_intraday

    bad = _tick(NOW)
    bad["quote"].update(replacement)
    with pytest.raises(ValueError):
        replay_intraday(15, [_tick(NOW), bad])


@pytest.mark.parametrize("events", [
    [_intent(NOW), _intent(NOW, quantity=2)],
    [_intent(NOW, quantity=float("nan"))], [_intent(NOW, quantity=False)],
    [_intent(NOW, symbol="BTC/EUR")], [_intent(NOW, side="short")],
    [_intent(NOW), _intent(NOW, "two")], [_tick(NOW), _tick(NOW - timedelta(seconds=1))],
])
def test_intraday_rejects_conflicting_or_invalid_intents(events):
    from trader.strategy import replay_intraday

    with pytest.raises(ValueError):
        replay_intraday(60, events)


@pytest.mark.parametrize("minutes,count", [(15, 30), (60, 21)])
def test_completed_intervals_only_no_forward_fill_and_independent_execution(minutes, count):
    from trader.strategy import replay_intraday

    step = timedelta(minutes=minutes)
    second = timedelta(seconds=1)
    events = []
    for i in range(1, count+1):
        at = NOW + i*step
        events.extend([_tick(at - second, 100+i), _tick(at, 100+i)])
    assert not replay_intraday(minutes, events[:-1])["pending"]
    book = replay_intraday(minutes, events)
    assert book["readiness"]["ETH/USD"] == count
    [order] = book["pending"]
    assert order["side"] == "buy" and order["decision_at"] == at.isoformat()
    after = replay_intraday(minutes, events + [_tick(at + second, 130)])
    assert after["outcomes"][0]["status"] == "filled" and not after["pending"]
    gap = events[:4] + events[6:]
    assert not replay_intraday(minutes, gap)["pending"]
    assert not replay_intraday(60 if minutes == 15 else 15, events)["pending"]


def test_stale_held_asset_blocks_other_fills_and_clock_expires_order():
    from trader.strategy import replay_intraday

    events = [_intent(NOW), _tick(NOW + timedelta(seconds=1)),
              _intent(NOW + timedelta(minutes=3), "two", symbol="BTC/USD"),
              _tick(NOW + timedelta(minutes=4), symbol="BTC/USD")]
    stale = replay_intraday(15, events)
    assert stale["stale_marks"] == ["ETH/USD"]
    assert stale["pending"][0]["symbol"] == "BTC/USD"
    events.append(dict(type="clock", at=(NOW + timedelta(minutes=8)).isoformat()))
    assert replay_intraday(15, events)["outcomes"][-1]["status"] == "expired"


def test_sell_and_replay_all_assets():
    from trader.strategy import replay_intraday

    events = []
    for i, symbol in enumerate(("BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD")):
        at = NOW + timedelta(seconds=10*i)
        events.extend([_intent(at, f"buy{i}", symbol=symbol), _tick(at + timedelta(seconds=1), symbol=symbol),
                       _intent(at + timedelta(seconds=2), f"sell{i}", symbol=symbol, side="sell"),
                       _tick(at + timedelta(seconds=3), symbol=symbol)])
    book = replay_intraday(60, events)
    assert len(book["outcomes"]) == 8
    assert not book["holdings"] and not book["pending"]
    assert book["cash"] == pytest.approx(100_000 - 4 * 0.4)


# One complete synthetic API batch. No provider or ledger access.
def _minute(at, price=100, *, lag=0):
    return tuple(_tick(at, price, asset + "/USD", lag)["quote"]
                 for asset in ("BTC", "ETH", "SOL", "XRP"))


def _intraday_signal(minutes):
    from trader.strategy import intraday_step

    state = None
    for i in range(1, (30 if minutes == 15 else 21) + 1):
        end = NOW + timedelta(minutes=i*minutes)
        for t in (end - timedelta(minutes=1), end):
            state = intraday_step(state, _minute(t, 100+i), t)
    return state, end


@pytest.mark.parametrize("minutes,index", [(15, 0), (60, 1)])
def test_intraday_restart_and_single_fill(minutes, index):
    from trader.strategy import intraday_report, intraday_step

    pending, end = _intraday_signal(minutes)
    book = intraday_report(pending)["books"][index]
    assert book["interval_minutes"] == minutes and book["total_fills"] == 0
    assert len(book["pending"]) == 4
    before = json.dumps(pending, sort_keys=True)
    later = end + timedelta(seconds=60)
    tick = _minute(later, 135)
    advanced = intraday_step(json.loads(before), tick, later)
    assert advanced == intraday_step(pending, tick, later)
    assert before == json.dumps(pending, sort_keys=True)
    assert intraday_step(advanced, tick, later + timedelta(seconds=1)) == advanced
    public = intraday_report(advanced)
    assert set(public) == {"version", "mode", "currency", "as_of", "observed", "books"}
    assert public["as_of"] == later.isoformat()
    book = public["books"][index]
    assert book["total_fills"] == 4 and not book["pending"]
    assert 0 < book["total_fees"] and 0 < book["total_slippage"]
    assert all(o["status"] == "filled" and o["decision_at"] < o["observed_at"]
               for o in book["outcomes"])
    assert not public["books"][1-index]["total_fills"]
    book.clear()
    assert intraday_report(advanced)["books"][index]["total_fills"] == 4


def test_intraday_delays_expiry_gaps_and_sticky_drawdown():
    from trader.strategy import intraday_report, intraday_step

    state, end = _intraday_signal(15)
    # An earlier observed mark arriving late is never an execution mark.
    stamp = end + timedelta(minutes=1)
    delayed = intraday_step(state, _minute(stamp, 130, lag=60), stamp)
    assert delayed == state
    after = end + timedelta(minutes=5)
    expired = intraday_step(delayed, _minute(after), after)
    assert [o["status"] for o in expired["report"]["books"][0]["outcomes"]] == ["expired"]*4
    tomorrow = end + timedelta(days=1)
    gap = intraday_step(expired, _minute(tomorrow), tomorrow)
    assert not any(gap["report"]["books"][0]["readiness"].values())

    filled = intraday_step(state, _minute(stamp), stamp)
    crashed = stamp + timedelta(minutes=1)
    # Orders were sized at 130 and filled at 100. A drop to 20 loses
    # about 4.94% including costs. At 15 it exceeds 5%.
    near = intraday_step(filled, _minute(crashed, 20), crashed)
    assert not intraday_report(near)["books"][0]["halted"]
    stopped = intraday_step(filled, _minute(crashed, 15), crashed)
    restarted = intraday_step(json.loads(json.dumps(stopped)), _minute(tomorrow), tomorrow)
    book, other = intraday_report(restarted)["books"]
    assert book["halted"] and book["reason"] == "5% peak drawdown"
    assert not book["pending"] and book["total_fills"] == 4 and not other["halted"]
    assert restarted["books"]["15"]["daily"]["orders"] == 0


def test_intraday_rejects_invalid_batches_without_advancing():
    from trader.strategy import intraday_step

    state = intraday_step(None, _minute(NOW), NOW)
    before = json.dumps(state)
    later = NOW + timedelta(minutes=1)
    ticks = _minute(later)
    for batch in (ticks[:-1], ticks[::-1], ticks[:-1] + _minute(NOW)[-1:],
                  _minute(NOW, 101), _minute(later, lag=121), _minute(later, lag=-1)):
        with pytest.raises(ValueError):
            intraday_step(state, batch, later)
    with pytest.raises(ValueError):
        intraday_step(state, _minute(NOW - timedelta(seconds=1)), NOW - timedelta(seconds=1))
    with pytest.raises(ValueError):
        intraday_step(state, ticks, later.replace(tzinfo=None))
    assert json.dumps(state) == before


def test_intraday_validation_at_read_and_resume():
    from trader.strategy import _checkpoint_digest, intraday_report, intraday_step

    state = intraday_step(None, _minute(NOW), NOW)
    for mutate in (
        lambda s: s["books"]["15"]["history"].update({"BTC/USD": [42]*31}),
        lambda s: s["report"]["books"][0].update(cash=101_000, equity=101_000),
        lambda s: s["books"]["60"]["daily"].update(orders=-1),
        lambda s: s["report"]["books"][1].update(halted="false"),
        lambda s: s.update(version=2),
        lambda s: s["report"].update(unexpected=True),
        lambda s: s["report"]["books"][1].update(pending=[{}]),
    ):
        damaged = json.loads(json.dumps(state))
        mutate(damaged)
        with pytest.raises(ValueError):
            intraday_report(damaged)
        del damaged["digest"]
        damaged["digest"] = _checkpoint_digest(damaged)
        with pytest.raises(ValueError):
            intraday_report(damaged)
        with pytest.raises(ValueError):
            intraday_step(damaged, _minute(NOW), NOW)


@pytest.mark.parametrize("minutes,index", [(15, 0), (60, 1)])
def test_intraday_journal_is_detached_and_restarts(minutes, index):
    from trader.strategy import intraday_step

    receipt = {}
    t = NOW + timedelta(minutes=minutes)
    first = t - timedelta(minutes=1)
    seed = intraday_step(None, _minute(first, 100), first, journal=receipt)
    assert receipt["mark_relatives"] is None and receipt["previous_as_of"] is None
    assert all(b["decisions"] == [] for b in receipt["books"])
    receipt = {}
    intraday_step(seed, _minute(t, 120), t, journal=receipt)
    assert {d["reason"] for d in receipt["books"][index]["decisions"]} == {"warmup"}
    assert set(receipt["mark_relatives"].values()) == {1.2}
    assert "prices" not in receipt and "history" not in json.dumps(receipt, allow_nan=False)

    pending, end = _intraday_signal(minutes)
    at = end + timedelta(minutes=1)
    tick = _minute(at, 135)
    receipt = {}
    advanced = intraday_step(json.loads(json.dumps(pending)), tick, at, journal=receipt)
    assert advanced == intraday_step(pending, tick, at)
    assert receipt["previous_as_of"] == end.isoformat()
    assert receipt["as_of"] == at.isoformat() and receipt["observed"] == advanced["observed"]
    book = receipt["books"][index]
    assert book["outcomes"] == advanced["report"]["books"][index]["outcomes"]
    assert len(book["outcomes"]) == 4 and not book["pending"]
    assert all(o["price"] > 135 and o["fee"] > 0 and o["slippage"] > 0 for o in book["outcomes"])
    book["outcomes"][0].clear()
    receipt["observed"].clear()
    duplicate = {}
    assert intraday_step(advanced, tick, at, journal=duplicate) == advanced and duplicate == {}
    gap = {}
    later = at + timedelta(days=1)
    intraday_step(advanced, _minute(later, 135), later, journal=gap)
    assert not gap["books"][index]["outcomes"]
    assert {d["reason"] for d in gap["books"][index]["decisions"]} == {"gap-reset"}


def test_intraday_bounded_history_and_totals():
    from trader.strategy import intraday_step

    state = None
    fills, created = [], set()
    for i in range(1, 150):
        end = NOW + timedelta(minutes=15*i)
        for t in (end - timedelta(minutes=1), end, end + timedelta(minutes=1)):
            receipt = {}
            state = intraday_step(state, _minute(t, 100 + (i // 10) % 2), t, journal=receipt)
            book = receipt["books"][0]
            created.update(d["order_id"] for d in book["decisions"] if d.get("order_id"))
            fills.extend(o for o in book["outcomes"] if o["status"] == "filled")
    assert len(json.dumps(state)) < 128_000
    assert all(len(x) <= 30 for x in state["books"]["15"]["history"].values())
    active = state["report"]["books"][0]
    assert len(active["outcomes"]) == 20 and active["total_fills"] > 20
    assert len(fills) == len({o["id"] for o in fills}) == active["total_fills"]
    assert all(o["id"] in created for o in fills)
    assert sum(o["fee"] for o in fills) == pytest.approx(active["total_fees"])
    assert sum(o["slippage"] for o in fills) == pytest.approx(active["total_slippage"])


def _csv_batch():
    from trader.strategies.crossover import _digest, _OSLO
    _, args = _official_inputs(18)
    start = date(2026, 11, 13)
    prefix = [str(start + timedelta(days=i)) for i in range(18) if (start+timedelta(days=i)).weekday()<5]
    args["calendar"].update(id="fixture-reviewed-extended", **{"from":str(start)}, sessions=prefix+_SESSIONS)
    args["grant"].update(validFrom=str(start), calendarSha256=_digest(args["calendar"]))
    listings = [dict(listingId=k, isin=v, mic="XOSL", currency="NOK", retrievedAt="2026-12-29T06:15:00Z",
                     sourceUrl=f"https://live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{v}-XOSL?format=csv&decimal_separator=.&date_form=d/m/Y&op=&adjusted=&base100=&startDate=2026-11-13&endDate=2026-12-28",
                     observations=[dict(date=d, close=100+i) for i,d in enumerate(prefix+_SESSIONS[:18])])
                for k,v in _OSLO.items()]
    return dict(schemaVersion=1, basis="official_close", source="Euronext", listings=listings), args


def test_oslo_csv_warmup_only():
    from trader.strategies.crossover import validate_oslo_history
    doc, args = _csv_batch()
    raw = json.dumps(doc)
    args["receipt_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    result = validate_oslo_history(raw, **args)
    assert set(result) == {"status","basis","expected","consecutive","warmup","availableAt","receiptSha256"}
    assert result["availableAt"] == "2026-12-29T06:15:00+00:00"
    assert result["receiptSha256"] == args["receipt_sha256"]
    assert result["expected"]=="2026-12-28" and result["warmup"][0][0]=="2026-11-13"
    assert len(result["warmup"])==30 and all(len(row)==5 for _,row in result["warmup"])
    with pytest.raises(ValueError):
        validate_oslo_history(raw.replace('"close": 100', '"close": 101'), **args)
    args["grant"]=None
    assert validate_oslo_history(raw, **args)=={"status":"rights_required"}


@pytest.mark.parametrize("issue", ["gap","dup","issuer","currency","mic","basis","time","future","url",
                                   "calendar","grant","price","trade","keys","duplicate_day","holiday"])
def test_oslo_batch_guard(issue):
    from trader.strategies.crossover import validate_oslo_history, _digest
    doc, args = _csv_batch()
    item = doc["listings"][0]
    obs = item["observations"]
    if issue=="gap": obs.pop(5)
    if issue=="dup": doc["listings"][1] = item
    if issue=="issuer": item["isin"] = doc["listings"][1]["isin"]
    if issue=="currency": item["currency"]="USD"
    if issue=="mic": item["mic"]="MERK"
    if issue=="basis": doc["basis"]="last_trade"
    if issue=="time": item["retrievedAt"]="2026-12-28T15:59:59Z"
    if issue=="future": item["retrievedAt"]="2026-12-29T07:00:01Z"
    if issue=="url": item["sourceUrl"]+="&adjusted=1"
    if issue=="calendar":
        args["calendar"]["sessions"].pop(1)
        args["grant"]["calendarSha256"]=_digest(args["calendar"])
    if issue=="grant": args["grant"]["validFrom"]="2026-11-16"
    if issue=="price": obs[1]["close"]=True
    if issue=="trade": obs[0]["lastTradePrice"]=1
    if issue=="duplicate_day": obs[1]=obs[0]
    if issue=="holiday": obs[-1]["date"]="2026-12-25"
    raw=json.dumps(doc)
    if issue=="keys": raw=raw.replace('"close": 100','"close": 99, "close": 100')
    with pytest.raises(ValueError, match="Ineligible Oslo close history"):
        validate_oslo_history(raw, receipt_sha256=hashlib.sha256(raw.encode()).hexdigest(), **args)


def _close_db():
    db = StockDB()
    db.connection.execute("CREATE TABLE stock_attempt(day TEXT PRIMARY KEY)")
    return db


def _close_run(db, day="2026-12-29", hour=11, mutate=None):
    from trader.strategies.crossover import _close_calendar, _sessions
    now = datetime.fromisoformat(f"{day}T{hour:02}:02:00+00:00")
    calendar = _close_calendar()
    days = _sessions(calendar, now.date())
    doc, _ = _csv_batch()
    for item in doc["listings"]:
        item["retrievedAt"] = now.isoformat()
        item["sourceUrl"] = item["sourceUrl"].split("&startDate=")[0]+f"&startDate={days[0]}&endDate={days[-1]}"
        item["observations"] = [dict(date=d, close=100+calendar["sessions"].index(d)) for d in days]
    if mutate:
        mutate(doc["listings"][0])
    raw = json.dumps(doc)

    async def fetch(url, *, redirect):
        assert url == "https://stock.internal/v1/xosl/closes" and redirect == "error"

        async def body():
            return json.dumps(dict(raw=raw, receipt_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        return SimpleNamespace(status=200, text=body)
    return asyncio.run(advance_stock_trial(db, now, fetch, official=True, clock=lambda:now+timedelta(seconds=1)))


@pytest.mark.parametrize("hour,filled", [(11,5),(13,0),(17,0)])
def test_private_close_decision_precedes_eligible_price(hour,filled):
    db = _close_db()
    assert _close_run(db,hour=hour) == "recorded"
    first = db.stored()["state"]
    assert first["session"]=="2026-12-28" and first["basis"]=="official_close"
    assert not first["fills"] and len(first["pending"]) == 5
    assert _close_run(db,hour=hour+1) == "duplicate"
    assert _close_run(db,"2026-12-30") == "recorded"
    second = db.stored()["state"]
    assert len(second["fills"])==filled and len(second["pending"])==5-filled
    assert _close_run(db,"2026-12-31") == "recorded"
    assert len(db.stored()["state"]["holdings"])==5
    assert _close_run(db,"2027-01-04") == "duplicate"
    assert db.connection.execute("SELECT count(*) FROM stock_attempt").fetchone()[0]==3


def test_private_close_reject_changed_marks_or_missing_session():
    from trader.benchmark import PaperGap
    db = _close_db()
    _close_run(db)
    old = db.stored()
    with pytest.raises(ValueError):
        _close_run(db,"2026-12-30",mutate=lambda x:x["observations"][2].update(close=104))
    with pytest.raises(ValueError):
        _close_run(db,"2026-12-30")
    with pytest.raises(PaperGap):
        _close_run(db,"2026-12-31")
    with pytest.raises(ValueError):
        _run_stock(db, _stock_fixture())
    assert db.stored()==old


@pytest.mark.parametrize("change", [lambda x:x.update(retrievedAt="2026-12-29T10:00:00Z"),
                                   lambda x:x.update(retrievedAt="2026-12-29T11:05:00Z"),
                                   lambda x:x.update(isin="NO0000000000"),
                                   lambda x:x["observations"].pop(),
                                   lambda x:x["observations"][-1].update(close=1000)])
def test_bad_close_consumes_one_attempt_only(change):
    db = _close_db()
    with pytest.raises(ValueError):
        _close_run(db,mutate=change)
    with pytest.raises(ValueError):
        _close_run(db)
    assert db.stored()=={}


def test_xosl_2027_calendar_and_legacy_ledger_transition():
    from trader.strategies.crossover import _close_calendar, _digest
    from trader.state import _stock_book
    db = _close_db()
    _close_run(db)
    saved = db.stored()
    saved["state"]["calendar"] = _close_calendar(legacy=True)
    saved["digest"] = _digest([saved["state"],saved["log"]])
    db.connection.execute("UPDATE stock_trial SET envelope=?",(json.dumps(saved),))
    old = _stock_book(json.dumps(saved),datetime.fromisoformat("2026-12-29T17:00:00+00:00"))
    assert len(old["pending"]) == 5
    assert _close_run(db, "2026-12-30") == "recorded"
    assert db.stored()["log"][0] == saved["log"][0]
    assert db.stored()["state"]["calendar"]["through"] == "2027-12-31"
    assert len(db.stored()["state"]["fills"]) == 5
    db = _close_db()
    _close_run(db, "2027-01-30")
    assert _close_run(db, "2027-02-01") == "duplicate"
    assert _close_run(db, "2027-02-02") == "recorded"
    assert db.stored()["state"]["session"] == "2027-02-01"
    with pytest.raises(ValueError):
        _close_run(db,"2028-01-03")


@pytest.mark.parametrize("day,previous", [
    ("2027-03-30","2027-03-24"), ("2027-05-07","2027-05-05"),
    ("2027-05-18","2027-05-14"), ("2027-12-27","2027-12-23"),
    ("2027-12-31","2027-12-30")])
def test_xosl_official_2027_holidays(day, previous):
    db = _close_db()
    _close_run(db,day)
    assert db.stored()["state"]["session"] == previous


@pytest.mark.parametrize("start,review,hour,mark",[
    ("2027-03-24","2027-03-25",10,"12:10"),("2027-03-24","2027-03-25",11,None),
    ("2027-03-30","2027-03-31",11,"14:30"),("2027-03-30","2027-03-31",12,None),
    ("2027-11-01","2027-11-02",12,"15:30"),("2027-11-01","2027-11-02",13,None)])
def test_xosl_cutoff_and_report(start,review,hour,mark):
    from trader.state import _stock_book
    db = _close_db()
    _close_run(db,start,hour)
    _close_run(db,review)
    report=_stock_book(json.dumps(db.stored()),datetime.fromisoformat(review+"T15:00:00+00:00"))
    assert len(report["fills"]) == (5 if mark else 0)
    if mark:
        assert all(f["tradeAt"]==start+"T"+mark+":00Z" for f in db.stored()["state"]["fills"])
