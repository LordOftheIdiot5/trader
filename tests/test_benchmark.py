"""Tests for the benchmark.

Every test here guards against the benchmark flattering the strategy. A
benchmark that is easier to beat than reality is worse than none: it converts
"we do not know if this works" into a confident wrong answer.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from trader.benchmark import (
    MEANINGFUL_DAYS, Benchmark, EvaluationStep, Holdout, Mark, evaluate_holdout,
)


def bench(tmp_path, cash=10_000.0, **kwargs) -> Benchmark:
    return Benchmark(path=tmp_path / "benchmark.json", starting_cash=cash, **kwargs)


class TestEntry:
    def test_the_basket_is_equal_weight(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0, "ETH/USD": 200.0})
        # 5,000 into each.
        assert b.holdings["BTC/USD"] == pytest.approx(50.0)
        assert b.holdings["ETH/USD"] == pytest.approx(25.0)

    def test_entry_pays_slippage_and_fees(self, tmp_path):
        # A benchmark entering at a perfect mid is one nobody could have had,
        # and the difference is a free head start over the strategy.
        free = bench(tmp_path / "a", slippage_bps=0, fee_bps=0)
        free.start({"BTC/USD": 100.0})
        costly = bench(tmp_path / "b", slippage_bps=50, fee_bps=50)
        costly.start({"BTC/USD": 100.0})
        assert costly.holdings["BTC/USD"] < free.holdings["BTC/USD"]

    def test_starting_twice_does_nothing(self, tmp_path):
        b = bench(tmp_path)
        b.start({"BTC/USD": 100.0})
        first = dict(b.holdings)
        b.start({"BTC/USD": 500.0})
        assert b.holdings == first, "the basket is bought once, at inception"

    def test_unpriceable_symbols_are_skipped(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0, "BROKEN/USD": 0})
        assert list(b.holdings) == ["BTC/USD"]

    def test_no_prices_means_not_started(self, tmp_path):
        b = bench(tmp_path)
        b.start({})
        assert not b.started


class TestValuation:
    def test_a_flat_market_returns_roughly_the_starting_cash(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0, "ETH/USD": 200.0})
        assert b.value({"BTC/USD": 100.0, "ETH/USD": 200.0}) == pytest.approx(10_000.0)

    def test_a_doubling_doubles_the_basket(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0})
        assert b.value({"BTC/USD": 200.0}) == pytest.approx(20_000.0)

    def test_a_missing_price_holds_that_leg_at_entry(self, tmp_path):
        # A feed outage must not read as the position going to zero.
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0, "ETH/USD": 200.0})
        assert b.value({"BTC/USD": 100.0}) == pytest.approx(10_000.0)


class TestComparison:
    def test_excess_return_is_the_difference(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0})
        # Basket doubles to 20,000; the strategy only reached 15,000.
        result = b.compare(15_000.0, {"BTC/USD": 200.0})
        assert result["buy_and_hold_return_pct"] == pytest.approx(100.0)
        assert result["strategy_return_pct"] == pytest.approx(50.0)
        assert result["excess_return_pct"] == pytest.approx(-50.0)

    def test_beating_the_basket_shows_positive_excess(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0})
        assert b.compare(12_000.0, {"BTC/USD": 100.0})["excess_return_pct"] > 0

    def test_a_short_sample_is_labelled_as_noise(self, tmp_path):
        b = bench(tmp_path)
        b.start({"BTC/USD": 100.0})
        result = b.compare(11_000.0, {"BTC/USD": 100.0})
        assert not result["meaningful"]
        assert "noise" in result["caveat"]

    def test_a_long_sample_drops_the_caveat(self, tmp_path):
        b = bench(tmp_path)
        b.start({"BTC/USD": 100.0})
        b.started_at = "2020-01-01T00:00:00+00:00"
        result = b.compare(11_000.0, {"BTC/USD": 100.0})
        assert result["meaningful"] and result["caveat"] == ""
        assert result["days_running"] > MEANINGFUL_DAYS

    def test_unstarted_reports_unavailable_rather_than_zero(self, tmp_path):
        assert bench(tmp_path).compare(10_000.0, {})["available"] is False


class TestPersistence:
    def test_the_basket_survives_a_restart(self, tmp_path):
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0})
        assert bench(tmp_path).holdings["BTC/USD"] == pytest.approx(100.0)

    def test_a_restart_does_not_rebuy_at_todays_price(self, tmp_path):
        # Re-entering at the current price would erase any drawdown and make
        # the strategy look better than it is.
        b = bench(tmp_path, slippage_bps=0, fee_bps=0)
        b.start({"BTC/USD": 100.0})
        reloaded = bench(tmp_path, slippage_bps=0, fee_bps=0)
        reloaded.start({"BTC/USD": 999.0})
        assert reloaded.entry_prices["BTC/USD"] == pytest.approx(100.0)

    def test_a_corrupt_file_leaves_it_unstarted_rather_than_wrong(self, tmp_path):
        (tmp_path / "benchmark.json").write_text("{ not json")
        assert not bench(tmp_path).started


def synthetic():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = tuple(start + timedelta(days=i) for i in range(4))
    plan = Holdout(("A", "B"), start - timedelta(days=1), dates, 100, 300, 0, 0, 0, 30, 200)
    steps = tuple(EvaluationStep(
        at, (Mark("A", price, at, at), Mark("B", 100, at, at)),
        at - timedelta(minutes=1), "hold" if i else "rebalance", (1, 0), 0, price, True
    ) for i, (at, price) in enumerate(zip(dates, (100, 120, 90, 110))))
    return plan, steps


class TestOfflineHoldout:
    def test_frozen_benchmarks_and_path(self):
        plan, rows = synthetic()
        result = evaluate_holdout(plan, rows)
        assert result == evaluate_holdout(plan, rows)
        assert result["samples"] == 4 and result["excluded"] == 0
        assert result["short_sample"] and "noise" in result["caveat"]
        assert result["strategy"]["max_drawdown_pct"] == pytest.approx(25)
        assert result["strategy"]["turnover_pct"] == 100
        assert result["equal_weight"]["value"] == 105
        assert result["cash"]["return_pct"] == 0
        assert result["excess_vs_basket_pct"] == pytest.approx(5)
        assert result["excess_vs_cash_pct"] == pytest.approx(10)

    def test_round_trip_costs_and_equal_weight_entry(self):
        plan, rows = synthetic()
        plan = replace(plan, fee_bps=10, spread_bps=40, slippage_bps=30, operating_cost_per_step=1)
        # Buy 50, sell 60. One-way rate 0.6% on both legs.
        rows = (replace(rows[0], units=(0.5, 0), cash=48.7, equity=98.7),
                replace(rows[1], status="rebalance", units=(0, 0), cash=107.34, equity=107.34),
                replace(rows[2], units=(0, 0), cash=106.34, equity=106.34),
                replace(rows[3], units=(0, 0), cash=105.34, equity=105.34))
        out = evaluate_holdout(plan, rows)
        s = out["strategy"]
        assert s["value"] == pytest.approx(105.34)
        assert s["turnover_pct"] == pytest.approx(110)
        assert [s[k] for k in ("fees","spread","slippage","operating_cost")] == pytest.approx([.11,.22,.33,4])
        assert out["equal_weight"]["value"] == pytest.approx(105/1.006)
        assert out["cash"]["value"] == 100

    def test_tiny_capital_cannot_hide_an_overdraft(self):
        plan, rows = synthetic()
        plan = replace(plan, capital=1e-9, max_turnover_pct=200)
        rows = tuple(replace(row, units=(2e-11, 0), cash=0, equity=row.equity*2e-11) for row in rows)
        with pytest.raises(ValueError, match="reconciliation_failed"):
            evaluate_holdout(plan, rows)

    def test_oversized_integer_stops_cleanly(self):
        plan, rows = synthetic()
        large = 10**400
        with pytest.raises(ValueError, match="invalid_limits"):
            evaluate_holdout(replace(plan, capital=large), rows)
        q, other = rows[0].marks
        for bad in (replace(rows[0], marks=(replace(q,price=large),other)),
                    replace(rows[0], units=(large, 0))):
            with pytest.raises(ValueError, match="invalid_mark|invalid_position"):
                evaluate_holdout(plan, (bad, *rows[1:]))

    def test_explicit_all_cash_hold(self):
        plan, rows = synthetic()
        rows = tuple(replace(r, units=(0, 0), cash=100, equity=100, status="hold") for r in rows)
        assert evaluate_holdout(plan, rows)["strategy"]["turnover_pct"] == 0

    @pytest.mark.parametrize("change", [
        dict(status="partial"), dict(status="failed"), dict(status=None), dict(status=""),
        dict(status="hold"), dict(risk_ok=False), dict(risk_ok=1), dict(cash=1), dict(equity=99),
        dict(units=(-1, 0)), dict(units=()), dict(units=(1, 1), equity=200),
        dict(equity=float("nan")), dict(cash=float("inf")),
    ])
    def test_invalid_decisions_or_balances(self, change):
        plan, rows = synthetic()
        with pytest.raises(ValueError):
            evaluate_holdout(plan, (replace(rows[0], **change), *rows[1:]))

    def test_freeze_dates_capital_and_universe(self):
        plan, rows = synthetic()
        for change in (dict(capital=101), dict(capital=True), dict(symbols=("A","A")),
                       dict(symbols=("B","A")), dict(training_end=plan.dates[0]),
                       dict(dates=plan.dates[::-1]), dict(dates=(plan.dates[0],)*4),
                       dict(max_age_seconds=-1), dict(fee_bps=-1), dict(spread_bps=float("nan"))):
            with pytest.raises(ValueError):
                evaluate_holdout(replace(plan, **change), rows)
        for bad in (rows[1:], rows[::-1], (rows[0], rows[0], *rows[2:])):
            with pytest.raises(ValueError):
                evaluate_holdout(plan, bad)

    def test_missing_future_or_expired_evidence(self):
        plan, rows = synthetic()
        row = rows[1]
        q, other = row.marks
        for change in (dict(price=0), dict(price=True), dict(price=float("nan")),
                       dict(available=row.at + timedelta(seconds=1)), dict(available=row.decision_at),
                       dict(observed=row.at - timedelta(minutes=6)), dict(observed=row.decision_at),
                       dict(observed=row.at.replace(tzinfo=None)), dict(symbol="B")):
            with pytest.raises(ValueError, match="invalid_mark|universe_mismatch"):
                evaluate_holdout(plan, (rows[0], replace(row,marks=(replace(q,**change),other)), *rows[2:]))
        for bad in (replace(row, marks=(q,)), replace(row, decision_at=row.at),
                    replace(row, decision_at=row.at-timedelta(minutes=6))):
            with pytest.raises(ValueError):
                evaluate_holdout(plan, (rows[0], bad, *rows[2:]))

    def test_stop_at_breach_even_if_recovered_by_end(self):
        plan, rows = synthetic()
        for limit in (dict(max_drawdown_pct=24),dict(max_turnover_pct=99)):
            with pytest.raises(ValueError, match="risk_limit"):
                evaluate_holdout(replace(plan, **limit), rows)
        assert evaluate_holdout(replace(plan,max_drawdown_pct=25),rows)["samples"] == 4


def _frozen_sample(n=4, start=None):
    anchor = start or datetime(2025, 1, 1, tzinfo=timezone.utc)
    dates = tuple(anchor+timedelta(days=i+1) for i in range(n))
    plan = Holdout(("BTC/USD",), anchor, dates, 100000, 86400, 10, 0, 10, 50, 100)
    steps, cash = [], plan.capital
    for i, at in enumerate(dates):
        price = (100, 105, 110, 108)[min(3, i)]
        units = 20 if i < 2 else 0
        if i == 0:
            cash -= 2000 * 1.002
        elif i == 2:
            cash += 2200 * .998
        steps.append(EvaluationStep(at, (Mark("BTC/USD", price, at, at),),
                     at-timedelta(days=1), "rebalance" if i in (0, 2) else "hold",
                     (units,), cash, cash+units*price, True))
    return plan, {name: tuple(steps) for name in ("sma_10_30", "momentum_20", "breakout_20_10")}


def test_offline_evaluation_reconciles_cash_costs_risk_and_concentration():
    from trader.benchmark import evaluate_contenders
    plan, runs = _frozen_sample()
    report = evaluate_contenders(plan, runs, currency="USD", as_of=plan.dates[-1])
    assert report == evaluate_contenders(plan, runs, currency="USD", as_of=plan.dates[-1])
    assert report["insufficient_history"] and not report["promotion_allowed"]
    assert set(report["strategies"]) == set(runs)
    for result in report["strategies"].values():
        for metric, multiplier in (("base", 1), ("stress", 2)):
            row = result[metric]
            expected = 100200 - 8.40*multiplier
            assert row["strategy"]["value"] == pytest.approx(expected)
            assert row["strategy"]["fees"] == pytest.approx(4.20*multiplier)
            assert row["strategy"]["turnover_pct"] == pytest.approx(4.2)
            assert row["strategy"]["max_drawdown_pct"] > 0
            assert row["cash"]["value"] == 100000
            passive = 98000 + 2000 * 1.08/(1+.002*multiplier)
            assert row["small_basket"]["value"] == pytest.approx(passive)
            assert row["excess_vs_small_basket_pct"] == pytest.approx((expected-passive)/1000)
            stats = row["concentration"]
            assert stats["round_trips"] == stats["winners"] == 1
            assert stats["best_trade_share_of_winning_pnl_pct"] == 100
            assert stats["without_best_trade_pct"] == pytest.approx(0)
            assert stats["max_single_exposure_pct"] >= 2


def test_open_position_is_marked_and_not_counted_as_winning_round_trip():
    from trader.benchmark import evaluate_contenders
    plan, runs = _frozen_sample(2)
    stats = evaluate_contenders(plan, runs, currency="USD", as_of=plan.dates[-1])
    row = stats["strategies"]["sma_10_30"]["base"]
    assert row["strategy"]["value"] == 100096
    assert row["concentration"]["round_trips"] == 0
    assert row["concentration"]["without_best_trade_pct"] is None
    assert row["concentration"]["best_trade_share_of_winning_pnl_pct"] is None


@pytest.mark.parametrize("issue", [
    "early", "zone", "overlap", "marks", "late", "missing", "name", "currency",
    "fees", "gap", "units", "switch", "order_time", "training",
])
def test_competition_rejects_incomparable_evidence(issue):
    from trader.benchmark import evaluate_contenders
    p, runs = _frozen_sample()
    as_of, currency = p.dates[-1], "USD"
    name = "momentum_20"
    r = runs[name]
    if issue == "early":
        as_of -= timedelta(seconds=1)
    if issue == "zone":
        as_of = as_of.replace(tzinfo=None)
    if issue == "overlap":
        p = replace(p, training_end=p.dates[0])
    if issue == "marks":
        runs[name] = (*r[:-1], replace(r[-1], marks=(replace(r[-1].marks[0], price=99),)))
    if issue == "late":
        runs[name] = (replace(r[0], marks=(replace(r[0].marks[0], available=as_of),)), *r[1:])
    if issue == "missing":
        runs[name] = r[:-1]
    if issue == "name":
        runs.pop(name)
    if issue == "currency":
        currency = "NOK"
    if issue == "fees":
        p = replace(p, fee_bps=0)
    if issue == "gap":
        p = replace(p, dates=p.dates[:-1]+(as_of+timedelta(days=1),), max_age_seconds=172800)
        as_of = p.dates[-1]
        runs = {k: (*v[:-1], replace(v[-1], at=as_of,
                 marks=(Mark("BTC/USD", 108, as_of, as_of),))) for k,v in runs.items()}
    if issue == "units":
        runs[name] = (*r[:-1], replace(r[-1], units=(1,)))
    if issue == "switch":
        runs[name] = (*r[:-1], replace(r[-1], risk_ok=False))
    if issue == "order_time":
        runs[name] = (replace(r[0], decision_at=p.training_end+timedelta(seconds=2)), *r[1:])
    if issue == "training":
        p = replace(p, training_end=p.training_end-timedelta(seconds=1))
    with pytest.raises(ValueError):
        evaluate_contenders(p, runs, currency=currency, as_of=as_of)


def test_joint_windows_are_ordered_disjoint_and_have_independent_starting_cash():
    from trader.benchmark import evaluate_windows
    p, runs = _frozen_sample(31)
    q, other = _frozen_sample(start=p.dates[-1])
    windows = ((p, runs), (q, other))
    evidence = evaluate_windows(windows, currency="USD", as_of=q.dates[-1])
    assert len(evidence) == 2 and not evidence[0]["insufficient_history"]
    assert evidence[1]["insufficient_history"]
    for bad in ((), (windows[0], windows[0]), windows[::-1]):
        with pytest.raises(ValueError):
            evaluate_windows(bad, currency="USD", as_of=q.dates[-1])


def test_oslo_passive_uses_whole_shares_through_holiday_gap():
    from trader.benchmark import evaluate_contenders
    symbols = tuple("ref:XOSL:"+s for s in ("EQNR", "DNB", "TEL", "MOWI", "ORK"))
    dates = tuple(datetime(2026, 12, i, 15, 30, tzinfo=timezone.utc) for i in (22, 23, 28))
    plan = Holdout(symbols, dates[0], dates[1:], 100000, 7*86400, 10, 0, 10, 10, 100)
    rows = tuple(EvaluationStep(at, tuple(Mark(s, price, at, at) for s in symbols),
                      dates[i], "hold", (0,)*5, 100000, 100000, True)
                 for i, (price, at) in enumerate(zip((130, 140), dates[1:])))
    runs = {name: rows for name in ("sma_10_30", "momentum_20", "breakout_20_10")}
    report = evaluate_contenders(plan, runs, currency="NOK", as_of=dates[-1])
    case = report["strategies"]["sma_10_30"]["base"]
    assert case["small_basket"]["value"] == pytest.approx(100000+5*15*(140-130*1.002))
    assert case["strategy"]["value"] == 100000


def test_first_utc_observation_cannot_skip_a_session():
    from trader.benchmark import evaluate_contenders
    p, runs = _frozen_sample()
    for offset, allowed in [(timedelta(days=-1), False), (timedelta(microseconds=-1), False),
                            (timedelta(0), True), (timedelta(hours=23), True)]:
        start = p.training_end + offset
        window = replace(p, training_end=start, max_age_seconds=3*86400)
        supplied = {k: (replace(v[0], decision_at=start), *v[1:]) for k, v in runs.items()}
        if allowed:
            result = evaluate_contenders(window, supplied, currency="USD", as_of=p.dates[-1])
            assert result["evidence"] == "supplied_ledgers"
            assert result["unseen_verified"] is result["strategy_provenance_verified"] is False
            assert "additive" in result["cost_model"]
        else:
            with pytest.raises(ValueError, match="missing_session"):
                evaluate_contenders(window, supplied, currency="USD", as_of=p.dates[-1])


@pytest.mark.parametrize("day,hour,minute,allowed", [
    (22, 15, 30, False), (23, 15, 29, False), (23, 15, 30, True),
    (24, 11, 0, True), (27, 23, 30, True), (28, 9, 0, True),
])
def test_initial_oslo_session_uses_local_hours_and_holidays(day, hour, minute, allowed):
    from trader.benchmark import evaluate_contenders
    cutoff = datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)
    dates = tuple(datetime(2026, 12, i, 15, tzinfo=timezone.utc) for i in (28, 29))
    names = tuple("ref:XOSL:"+s for s in ("EQNR", "DNB", "TEL", "MOWI", "ORK"))
    p = Holdout(names, cutoff, dates, 100000, 7*86400, 10, 0, 10, 10, 100)
    rows = tuple(EvaluationStep(at, tuple(Mark(name, 130, at, at) for name in names),
                               before, "hold", (0,)*5, 100000, 100000, True)
                 for before, at in zip((cutoff, dates[0]), dates))
    runs = {name: rows for name in ("sma_10_30", "momentum_20", "breakout_20_10")}
    if not allowed:
        with pytest.raises(ValueError, match="missing_session"):
            evaluate_contenders(p, runs, currency="NOK", as_of=dates[-1])
        return
    report = evaluate_contenders(p, runs, currency="NOK", as_of=dates[-1])
    for case in report["strategies"]["breakout_20_10"].values():
        assert case["equal_weight"]["basis"] == "theoretical_fractional_units"
        assert case["small_basket"]["basis"] == "whole_shares"


def paper_preview(fixture, costs):
    """Rebuild the frozen page series from its published hypothetical inputs."""
    marks = fixture["marks"]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = tuple(start + timedelta(days=i) for i in range(len(marks)))
    fee, spread, slippage, overhead = costs
    plan = Holdout(("A", "B"), start - timedelta(days=1), dates, 10_000, 300,
                   fee, spread, slippage, 100, 400, overhead)
    rate = (fee + spread / 2 + slippage) / 10_000
    cash, previous, rows = plan.capital, (0, 0), []
    paths = {"strategy": [], "equal_weight": []}
    for i, (at, prices) in enumerate(zip(dates, marks)):
        units = tuple(fixture["units"][i // 7])
        delta = [(n - old) * p for n, old, p in zip(units, previous, prices)]
        cash -= sum(delta) + sum(map(abs, delta)) * rate + overhead
        equity = cash + sum(n * p for n, p in zip(units, prices))
        rows.append(EvaluationStep(
            at, tuple(Mark(s, p, at, at) for s, p in zip(plan.symbols, prices)),
            at - timedelta(minutes=1), "hold" if units == previous else "rebalance",
            units, cash, equity, True,
        ))
        previous = units
        if i == 0:
            # evaluate_holdout requires two observations. Mark day one separately.
            paths["strategy"].append(round(equity, 6))
            paths["equal_weight"].append(round(plan.capital / (1 + rate), 6))
        else:
            report = evaluate_holdout(replace(plan, dates=dates[:i+1]), tuple(rows))
            for name, path in paths.items():
                path.append(round(report[name]["value"], 6))
    score = report["strategy"]
    assert report["short_sample"] and report["samples"] == 28 and report["excluded"] == 0
    assert report["cash"]["value"] == plan.capital
    return dict(paths, costs=costs, breakdown=[
        round(score[k], 6) for k in ("fees", "spread", "slippage", "operating_cost")
    ], max_drawdown=round(score["max_drawdown_pct"], 6))


def test_static_paper_preview_matches_every_benchmark_mark():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "site" / "index.html").read_text(encoding="utf-8")
    data = json.loads(page.split('<script id="experiment" type="application/json">')[1]
                      .split('</script>')[0])
    assert len(data["marks"]) == 28 and len(data["units"]) == 4
    for name, costs in {"Base": [5, 12, 4, 0.5], "Low": [1, 4, 1, 0.1],
                        "Stress": [25, 60, 20, 3]}.items():
        assert data["profiles"][name] == paper_preview(data, costs)
    assert set(data["profiles"]) == {"Base", "Low", "Stress"}


def test_static_paper_preview_keeps_runner_separate():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "site" / "index.html").read_text(encoding="utf-8")
    assert "Runner status unknown" in page and "Synthetic simulation" in page
    assert "connect-src 'none'" in page and "form-action 'none'" in page
    # Only an explicit owner navigation may leave the offline lab.
    owner = '<a class="owner-link" href="https://paper.nordl.dev/" rel="noreferrer">'
    assert page.count(owner) == 1
    page = page.replace(owner, "")
    for forbidden in ("state.json", "fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon",
                      "EventSource", "<form", "https://", "halt_reason", "venues", "order_id"):
        assert forbidden not in page


# Forward paper trial. All dates, prices and decisions are isolated fixtures.
def _snapshot(n=30):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assets = {}
    for key, symbol in zip(("bitcoin","ethereum","solana","xrp"), ("BTC","ETH","SOL","XRP")):
        days = []
        for i in range(n):
            day = base + timedelta(days=i)
            days.append(dict(day=day.date().isoformat(), close=100 + i if symbol=="ETH" else 100,
                             asOf=(day + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")))
        assets[key] = dict(symbol=symbol, days=days, latest=days[-1].copy())
    return dict(provider="Alchemy Prices API", currency="USD", assets=assets), base + timedelta(days=n, hours=5)


def _advance(root, n=30, init=False):
    from trader.benchmark import advance_trial
    return advance_trial(root, *_snapshot(n), initialize=init)


def test_trial_next_close_costs_and_repeated_run(tmp_path):
    start = _advance(tmp_path, init=True)
    assert not start["fills"] and start["equity"] == 100000
    assert start["pending"] == [["ETH/USD", "buy", round(2000/129, 8)]]
    assert _advance(tmp_path) == start
    tick = _advance(tmp_path, 31)
    assert tick == _advance(tmp_path, 31)
    assert not tick["pending"] and len(tick["fills"]) == 1
    assert tick["fills"][0]["price"] == pytest.approx(130*1.001)
    assert tick["equity"] == pytest.approx(100000 - round(2000/129,8)*130*(1.001**2-1))
    assert tick["basket"] == pytest.approx(100000/1.001**2)
    assert tick["smallBasket"] == pytest.approx(92000 + 8000/1.001**2)
    assert tick["cashBenchmark"] == 100000
    later = _advance(tmp_path, 32)
    assert not later["fills"] and later["equity"] > tick["equity"]
    assert later["basket"] == pytest.approx(tick["basket"]*(3 + 131/130)/4)


@pytest.mark.parametrize("bad", ["gap","repeat","ticker","missing","future","unit","nan","range",
                                 "source","stale","latest","revised","incomplete","tz","ambiguous"])
def test_trial_refuses_invalid_input(tmp_path, bad):
    from trader.benchmark import advance_trial
    before = _advance(tmp_path,init=True)
    doc, now = _snapshot(31)
    item = doc["assets"]["bitcoin"]
    rows = item["days"]
    if bad=="gap": rows.pop(-3)
    if bad=="repeat": rows.append(rows[-1])
    if bad=="ticker": item["symbol"]="ETH"
    if bad=="missing": del doc["assets"]["solana"]
    if bad=="future": now -= timedelta(days=1)
    if bad=="unit": doc["currency"]="EUR"
    if bad=="nan": rows[-2]["close"]=float("nan")
    if bad=="range": rows[-2]["close"]=0
    if bad=="source": doc["provider"]="other"
    if bad=="stale": now += timedelta(days=1)
    if bad=="latest": item["latest"]["day"]="2024-01-01"
    if bad=="revised": rows[0]["close"]=88
    if bad=="incomplete": rows[-2]["asOf"]=rows[-1]["asOf"]
    if bad=="tz": now = now.replace(tzinfo=None)
    if bad=="ambiguous": doc["assets"]["other"]=item
    with pytest.raises(ValueError):
        advance_trial(tmp_path, doc, now)
    assert _advance(tmp_path)==before


def test_trial_restart_and_gaps(tmp_path):
    with pytest.raises(ValueError): _advance(tmp_path)
    _advance(tmp_path,init=True)
    with pytest.raises(ValueError): _advance(tmp_path,init=True)
    with pytest.raises(ValueError): _advance(tmp_path,32)
    _advance(tmp_path,31)
    with pytest.raises(ValueError): _advance(tmp_path)
    (tmp_path/"HALT").touch()
    with pytest.raises(ValueError): _advance(tmp_path,32)


def test_trial_rejects_tampered_decision(tmp_path):
    import sqlite3
    _advance(tmp_path, init=True)
    db = sqlite3.connect(tmp_path/"trial.sqlite")
    with db:
        db.execute("UPDATE days SET receipt = '{}'")
    db.close()
    with pytest.raises(ValueError): _advance(tmp_path,31)


def test_trial_gap_at_execution_limit(tmp_path):
    from trader.benchmark import advance_trial
    _advance(tmp_path, init=True)
    doc, now = _snapshot(31)
    item = doc["assets"]["ethereum"]
    item["days"][-1]["close"] = item["latest"]["close"] = 1500
    tick = advance_trial(tmp_path, doc, now)
    assert not tick["fills"] and tick["rejected"] == ["ETH/USD"]
    assert tick["equity"] == 100000


def test_trial_command_never_uses_general_runner(tmp_path, monkeypatch, capsys):
    from scripts import run

    doc, now = _snapshot()

    class Clock:
        @staticmethod
        def now(zone):
            return now

    monkeypatch.setattr(run, "datetime", Clock)
    monkeypatch.setattr(run, "__file__", str(tmp_path/"scripts"/"run.py"))
    monkeypatch.setattr(run, "main", lambda: pytest.fail("entered general runner"))
    monkeypatch.setattr(run, "load_dotenv", lambda: pytest.fail("attempted credential loading"))
    snapshot = tmp_path/"snapshot.json"
    snapshot.write_text(json.dumps(doc), encoding="utf-8")
    assert run.paper_trial([str(snapshot),"--initialize"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["mode"] == "paper" and not first["fills"]
    assert run.paper_trial([str(snapshot)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    for flag in ("--push", "--live", "--strategy", "--venue"):
        with pytest.raises(SystemExit):
            run.paper_trial([str(snapshot),flag])
    snapshot.write_text('{"currency":"USD","currency":"NOK"}', encoding="utf-8")
    assert run.paper_trial([str(snapshot)]) == 1
    assert not (tmp_path/"site").exists()


def test_trial_keep_going_on_rolling_window_and_exit(tmp_path):
    from trader.benchmark import advance_trial
    _advance(tmp_path, init=True)
    _advance(tmp_path, 31)
    for n in range(32, 45):
        doc, now = _snapshot(n)
        for asset in doc["assets"].values():
            asset["days"] = asset["days"][-30:]
            if asset["symbol"] == "ETH":
                for row in asset["days"]:
                    if row["day"] >= "2026-02-01":
                        row["close"] = 90
                asset["latest"] = asset["days"][-1]
        receipt = advance_trial(tmp_path, doc, now)
        if receipt["fills"]:
            assert receipt["fills"][0]["side"] == "sell"
            assert receipt["cash"] == receipt["equity"] < 100000
            assert not receipt["holdings"]
            assert receipt == advance_trial(tmp_path, doc, now)
            return
    pytest.fail("position was never closed")


def test_trial_deleted_tail_cannot_be_replaced(tmp_path):
    import sqlite3
    from contextlib import closing
    _advance(tmp_path,init=True)
    _advance(tmp_path,31)
    with closing(sqlite3.connect(tmp_path/"trial.sqlite")) as db, db:
        db.execute("DELETE FROM days WHERE day=(SELECT MAX(day) FROM days)")
    with pytest.raises(ValueError,match="incomplete or modified"):
        _advance(tmp_path,31)


def test_trial_standalone_dispatch_without_venue_packages(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1]/"scripts"/"run.py"
    snapshot = tmp_path/"invalid.json"
    snapshot.write_text("{}", encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", "-S", str(script), "paper-trial", str(snapshot)],
                            capture_output=True, text=True, cwd=tmp_path, timeout=15)
    assert result.returncode == 1
    assert "Paper trial stopped" in result.stderr and "Traceback" not in result.stderr

# In-memory SQL and fake fetch only. No service binding, credentials or deployment.
class _PrivateD1:
    def __init__(self, local):
        import sqlite3
        from trader.benchmark import TRIAL_IMPORT, TRIAL_SCHEMA, export_paper_seed

        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.execute(TRIAL_SCHEMA)
        self.db.execute(TRIAL_IMPORT, export_paper_seed(local / "trial.sqlite"))
        self.before_write = None
        self.lose_response = False

    def prepare(self, sql):
        parent = self

        class Statement:
            def bind(self, *values):
                self.values = values
                return self

            async def first(self, column):
                assert column == "envelope"
                result = parent.db.execute(sql, getattr(self, 'values', ())).fetchone()
                return result[0] if result else None

            async def run(self):
                from types import SimpleNamespace
                if parent.before_write:
                    parent.before_write(self.values)
                cursor = parent.db.execute(sql, self.values)
                if parent.lose_response:
                    raise OSError("response lost")
                return SimpleNamespace(meta=SimpleNamespace(changes=cursor.rowcount))

        return Statement()

    def unpause(self):
        self.db.execute("UPDATE paper_trial SET paused=0")

    def state(self):
        return self.db.execute("SELECT seed,ledger,paused FROM paper_trial").fetchone()

    def receipt(self):
        return json.loads(json.loads(self.state()[1])[2][-1][-1])


@pytest.fixture
def cloud_trial(tmp_path):
    _advance(tmp_path, init=True)
    trial = _PrivateD1(tmp_path)
    try:
        yield trial
    finally:
        trial.db.close()


def _local_feed(doc, status=200, redirected=False):
    async def fetch(url, **kwargs):
        assert url == "https://crypto.nordl.dev/api/daily-prices"
        assert kwargs == {"redirect": "error"}

        class Response:
            async def text(self):
                return doc if isinstance(doc, str) else json.dumps(doc)

        response = Response()
        response.status = status
        response.redirected = redirected
        return response
    return fetch


def _cloud(trial, n=31, *, source=None):
    import asyncio
    from trader.benchmark import advance_cloud_trial

    doc, now = _snapshot(n)
    return asyncio.run(advance_cloud_trial(trial, now, source or _local_feed(doc)))


def test_private_seed_is_paused_and_replays_all_local_receipts(cloud_trial, tmp_path):
    trial = cloud_trial
    original = trial.state()
    assert trial.receipt() == _advance(tmp_path)
    assert original[2] == 1
    with pytest.raises(ValueError, match="paused"):
        _cloud(trial)
    trial.unpause()
    assert _cloud(trial, 30) == "duplicate"
    assert trial.state()[:2] == original[:2]
    for n in range(31, 37):
        assert _cloud(trial, n) == "recorded"
        assert trial.receipt() == _advance(tmp_path, n)
        snapshot = trial.state()
        assert _cloud(trial, n) == "duplicate"
        assert trial.state() == snapshot


@pytest.mark.parametrize("bad", ["missing", "damaged", "seed", "gap", "stale", "revised",
                                 "redirect", "http", "duplicate", "pause-race"])
def test_cloud_stops_without_advancing(cloud_trial, bad):
    trial = cloud_trial
    trial.unpause()
    doc, now = _snapshot(31)
    if bad == "missing":
        trial.db.execute("DELETE FROM paper_trial")
    if bad == "damaged":
        trial.db.execute("UPDATE paper_trial SET ledger='{}'")
    if bad == "seed":
        trial.db.execute("UPDATE paper_trial SET seed='wrong'")
    if bad == "revised":
        doc["assets"]["solana"]["days"][1]["close"] += 1
    if bad == "pause-race":
        trial.before_write = lambda _: trial.db.execute("UPDATE paper_trial SET paused=1")
    if bad == "duplicate":
        doc = '{"assets": {}, "assets": {}}'
    before = trial.state()
    source = _local_feed(doc, 403 if bad == "http" else 200, bad == "redirect")
    with pytest.raises(ValueError):
        if bad == "gap":
            _cloud(trial, 32)
        elif bad == "stale":
            _cloud(trial, 32, source=_local_feed(_snapshot(31)[0]))
        else:
            _cloud(trial, source=source)
    if bad == "pause-race":
        assert trial.state() == (*before[:2], 1)
    else:
        assert trial.state() == before


def test_cloud_lost_acknowledgement_and_concurrent_commit(cloud_trial):
    trial = cloud_trial
    trial.unpause()
    trial.lose_response = True
    with pytest.raises(OSError):
        _cloud(trial)
    trial.lose_response = False
    committed = trial.state()
    assert _cloud(trial) == "duplicate"
    assert trial.state() == committed
    assert len(trial.receipt()["fills"]) == 1
    trial.before_write = lambda args: trial.db.execute(
        "UPDATE paper_trial SET ledger=? WHERE id=1", args[:1])
    assert _cloud(trial, 32) == "duplicate"
    assert len(json.loads(trial.state()[1])[2]) == 3


def test_cloud_refuses_conflicting_winner(cloud_trial):
    trial = cloud_trial
    trial.unpause()
    before = trial.state()
    _cloud(trial)
    winner = trial.state()
    trial.db.execute("UPDATE paper_trial SET ledger=?", (before[1],))
    trial.before_write = lambda args: trial.db.execute(
        "UPDATE paper_trial SET ledger=?", (winner[1],))
    doc, _ = _snapshot(31)
    btc = doc["assets"]["bitcoin"]
    btc["days"][-1]["close"] = btc["latest"]["close"] = 101
    with pytest.raises(ValueError, match="Conflicting"):
        _cloud(trial, source=_local_feed(doc))
    assert trial.state() == winner


def test_cloud_obeys_notional_limit(cloud_trial):
    trial = cloud_trial
    trial.unpause()
    doc, _ = _snapshot(31)
    eth = doc["assets"]["ethereum"]
    eth["days"][-1]["close"] = eth["latest"]["close"] = 1500
    assert _cloud(trial, source=_local_feed(doc)) == "recorded"
    assert trial.receipt()["rejected"] == ["ETH/USD"]
    assert not trial.receipt()["fills"]


def test_cloud_seed_export_refuses_local_pause_or_corruption(tmp_path):
    from trader.benchmark import export_paper_seed
    import sqlite3
    from contextlib import closing

    path = tmp_path / "trial.sqlite"
    with pytest.raises(ValueError):
        export_paper_seed(path)
    assert not path.exists()
    _advance(tmp_path, init=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE days SET receipt='{}'")
    with pytest.raises(ValueError, match="checkpoint"):
        export_paper_seed(path)
    (tmp_path / "HALT").touch()
    with pytest.raises(ValueError, match="unpaused"):
        export_paper_seed(path)


@pytest.mark.parametrize("failure", [502, 503, 504, "timeout"])
def test_private_retry_checks_same_day_and_persists_once(cloud_trial, monkeypatch, failure):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark

    doc, now = _snapshot(31)
    retry = now + timedelta(seconds=2)
    cloud_trial.unpause()
    calls = []

    async def clock():
        return retry

    async def source(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            if failure == "timeout":
                raise TimeoutError("private observation")
            return await _local_feed(doc, failure)(url, **kwargs)
        return await _local_feed(doc)(url, **kwargs)

    monkeypatch.setattr(benchmark, "_retry_time", clock)
    env = SimpleNamespace(TRIAL_DB=cloud_trial)
    asyncio.run(benchmark.scheduled_paper(env, now, source))
    assert len(calls) == 2
    assert cloud_trial.receipt()["savedUTC"] == retry.isoformat()
    assert len(cloud_trial.receipt()["fills"]) == 1
    before = cloud_trial.state()
    asyncio.run(benchmark.scheduled_paper(env, retry, source))
    assert cloud_trial.state() == before


@pytest.mark.parametrize("case, attempts", [
    ("exhausted", 2), ("date", 1), ("backwards", 1), ("paused", 1),
    ("redirect", 1), ("rate", 1), ("delay", 1), ("denied", 1),
    ("malformed", 1), ("stale", 1), ("error", 1), ("missing", 0),
])
def test_private_retry_limits_and_redaction(cloud_trial, monkeypatch, case, attempts):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark

    doc, now = _snapshot(32 if case == "missing" else 31)
    cloud_trial.unpause()
    before = cloud_trial.state()
    calls = []

    async def clock():
        if case == "paused":
            cloud_trial.db.execute("UPDATE paper_trial SET paused=1")
        return now + timedelta(seconds={"date": 86400, "backwards": -1}.get(case, 2))

    async def source(url, **kwargs):
        calls.append(url)
        if case == "error":
            raise RuntimeError("sensitive")
        if case == "stale":
            return await _local_feed(_snapshot(30)[0])(url, **kwargs)
        if case == "malformed":
            return await _local_feed("sensitive")(url, **kwargs)
        status = {"rate": 429, "denied": 403}.get(case, 503)
        response = await _local_feed(doc, status, case == "redirect")(url, **kwargs)
        if case == "delay":
            response.headers = {"Retry-After": "120"}
        return response

    monkeypatch.setattr(benchmark, "_retry_time", clock)
    with pytest.raises(RuntimeError, match="crypto") as refused:
        asyncio.run(benchmark.scheduled_paper(SimpleNamespace(TRIAL_DB=cloud_trial), now, source))
    assert "sensitive" not in str(refused.value)
    if case == "missing":
        assert "2026-01-31" in str(refused.value)
    assert len(calls) == attempts
    assert cloud_trial.state()[:2] == before[:2]


def test_scheduler_does_not_retry_uncertain_writes(cloud_trial):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark

    doc, now = _snapshot(31)
    cloud_trial.unpause()
    cloud_trial.lose_response = True
    calls = []

    async def source(url, **opts):
        calls.append(url)
        return await _local_feed(doc)(url, **opts)

    with pytest.raises(RuntimeError, match="crypto"):
        asyncio.run(benchmark.scheduled_paper(SimpleNamespace(TRIAL_DB=cloud_trial), now, source))
    assert len(calls) == 1 and len(cloud_trial.receipt()["fills"]) == 1


def test_stock_hook_is_independent_and_only_uses_service(cloud_trial, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from trader.benchmark import scheduled_paper
    from trader.strategies import crossover
    stock_calls = []
    doc, now = _snapshot(31)

    async def stock(db, clock, fetch):
        stock_calls.append((db, clock, fetch))
        return "recorded"

    monkeypatch.setattr(crossover, "advance_stock_trial", stock, raising=False)
    env = SimpleNamespace(TRIAL_DB=cloud_trial, STOCK_DB=object(), STOCK_ENABLED="1",
                          STOCK_SOURCE=SimpleNamespace(fetch=object()))
    with pytest.raises(RuntimeError, match="review: crypto$"):
        asyncio.run(scheduled_paper(env, now, _local_feed(doc)))
    assert stock_calls == [(env.STOCK_DB, now, env.STOCK_SOURCE.fetch)]
    del env.STOCK_SOURCE
    cloud_trial.unpause()
    with pytest.raises(RuntimeError, match="review: stocks$"):
        asyncio.run(scheduled_paper(env, now, _local_feed(doc)))
    assert len(stock_calls) == 1 and len(cloud_trial.receipt()["fills"]) == 1
    env.STOCK_ENABLED = "0"
    asyncio.run(scheduled_paper(env, now, _local_feed(doc)))
    assert len(stock_calls) == 1


def test_private_packaging_is_isolated_and_importable(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    package = tmp_path / "worker"
    command = [sys.executable, "-B", "-S", str(repo/"scripts/run.py"), "paper-worker", str(package)]
    subprocess.run(command, check=True, cwd=tmp_path, timeout=15)
    assert {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()} == {
        "worker.py", "trader/__init__.py", "trader/benchmark.py", "trader/strategy.py",
        "trader/risk.py", "trader/adapters/__init__.py", "trader/adapters/base.py",
        "trader/adapters/paper.py", "trader/strategies/__init__.py", "trader/strategies/crossover.py",
        "trader/state.py", "trader/desk/__init__.py", "trader/desk/research.py", "trader/adapters/quotes.py",
    }
    smoke = """
import asyncio, sys, types
sys.modules["workers"] = types.SimpleNamespace(WorkerEntrypoint=object, fetch=object())
import worker
from trader.desk import research
from trader.adapters import quotes
assert not hasattr(research,"gather") and not hasattr(quotes,"YahooQuotes")
assert callable(research.audit_issuer_snapshot) and callable(quotes.crypto_research)
from trader.adapters.paper import PaperVenue
from trader.strategies.crossover import Crossover
assert not hasattr(worker.Default, "fetch")
assert not {"ccxt", "dotenv", "trader.venues", "trader.config", "sqlite3"} & set(sys.modules)
calls = []
async def schedule(env, now, fetch):
    calls.append((env, now, fetch))
worker.scheduled_paper = schedule
obj = worker.Default()
obj.env = object()
asyncio.run(obj.scheduled(None))
assert calls[0][0] is obj.env and calls[0][2] is worker.fetch
events = []
async def capture(env):
    events.append("capture")
    return 17
async def ledger(env, now, fetch):
    events.append("ledger")
    raise RuntimeError("market gap")
async def diagnostic(env, now, snapshot):
    events.append(("diagnostic",snapshot))
    raise ValueError("research failure")
worker.capture_disclosures = capture
worker.scheduled_paper = ledger
worker.record_research = diagnostic
obj.env = types.SimpleNamespace(PAPER_RESEARCH="1")
try:
    asyncio.run(obj.scheduled(None))
except RuntimeError as error:
    assert str(error) == "market gap"
else:
    raise AssertionError("Lost market failure")
assert events == ["capture","ledger",("diagnostic",17)]
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", smoke], check=True, cwd=package, timeout=15)
    assert subprocess.run(command, cwd=tmp_path, timeout=15, capture_output=True).returncode != 0


def _drawdown_feed(n, price):
    doc, now = _snapshot(n)
    for coin in ("ethereum", "bitcoin", "solana"):
        asset = doc["assets"][coin]
        for index, row in enumerate(asset["days"][30:]):
            row["close"] = (500 if not index else price) if coin == "ethereum" else 101
        asset["latest"] = asset["days"][-1].copy()
    return doc, now


@pytest.mark.parametrize("before_costs, expected_fills, halted", [
    (94999.99, 0, True), (95000, 0, True), (95001, 1, True), (95020, 2, False),
])
def test_crypto_account_stop_before_and_after_costs(cloud_trial, before_costs, expected_fills, halted):
    from trader.state import _crypto_book

    trial = cloud_trial
    trial.unpause()
    seed, original, _ = trial.state()
    assert _cloud(trial, 30) == "duplicate"
    assert trial.state() == (seed, original, 0)
    first, _ = _drawdown_feed(31, None)
    assert _cloud(trial, 31, source=_local_feed(first)) == "recorded"
    prior = trial.receipt()
    assert len(prior["pending"]) == 2
    price = (before_costs - prior["cash"]) / prior["holdings"]["ETH/USD"]
    doc, now = _drawdown_feed(32, price)
    result = _cloud(trial, 32, source=_local_feed(doc))
    assert result == ("halted" if halted else "recorded")
    receipt = trial.receipt()
    assert len(receipt["fills"]) == expected_fills
    if not expected_fills:
        assert receipt["equity"] == before_costs
    assert receipt["halted"] is halted
    assert not receipt["pending"]
    assert trial.state()[2] == int(halted)
    assert json.loads(trial.state()[1])[2][0] == json.loads(original)[2][0]
    saved = trial.state()
    report = _crypto_book(json.dumps(saved), now)
    assert report["status"] == ("halted" if halted else "active")
    assert report["equity"] == receipt["equity"]
    assert trial.state() == saved
    if halted:
        with pytest.raises(ValueError, match="paused"):
            _cloud(trial, 32, source=_local_feed(doc))
        # Clearing the operational pause alone must never resume this trial.
        trial.unpause()
        before = trial.state()
        with pytest.raises(ValueError, match="halt"):
            _cloud(trial, 33, source=_local_feed(_drawdown_feed(33, price)[0]))
        assert trial.state() == before
    else:
        assert _cloud(trial, 32, source=_local_feed(doc)) == "duplicate"
        assert trial.state() == saved


@pytest.mark.parametrize("problem", ["stale", "revised", "missing", "paused"])
def test_unverified_drawdown_cannot_commit_or_cancel_orders(cloud_trial, problem):
    trial = cloud_trial
    trial.unpause()
    first, _ = _drawdown_feed(31, None)
    assert _cloud(trial, 31, source=_local_feed(first)) == "recorded"
    doc, _ = _drawdown_feed(32, 1)
    if problem == "stale":
        doc = first
    elif problem == "revised":
        doc["assets"]["ethereum"]["days"][30]["close"] += 1
    elif problem == "missing":
        del doc["assets"]["bitcoin"]
    else:
        trial.db.execute("UPDATE paper_trial SET paused=1")
    before = trial.state()
    with pytest.raises(ValueError):
        _cloud(trial, 32, source=_local_feed(doc))
    assert trial.state() == before
    assert len(trial.receipt()["pending"]) == 2


def test_crypto_stop_uses_peak_and_keeps_stock_advance(cloud_trial, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark
    from trader.strategies import crossover

    trial = cloud_trial
    trial.unpause()
    for n in (31, 32):
        assert _cloud(trial, n, source=_local_feed(_drawdown_feed(n, 900)[0])) == "recorded"
    peak = trial.receipt()["equity"]
    assert peak > 105_000
    doc, now = _drawdown_feed(33, 900)
    eth = doc["assets"]["ethereum"]
    eth["days"][-1]["close"] = eth["latest"]["close"] = 500
    calls = []

    async def stocks(*args):
        calls.append(1)
        return "recorded"

    monkeypatch.setattr(crossover, "advance_stock_trial", stocks)
    env = SimpleNamespace(TRIAL_DB=trial, STOCK_ENABLED="1", STOCK_DB=object(),
                          STOCK_SOURCE=SimpleNamespace(fetch=object()))
    with pytest.raises(RuntimeError, match="review: crypto$"):
        asyncio.run(benchmark.scheduled_paper(env, now, _local_feed(doc)))
    assert calls == [1] and trial.state()[2] == 1
    assert 95_000 < trial.receipt()["equity"] < peak * .95
    assert not trial.receipt()["fills"] and not trial.receipt()["pending"]


def test_cloud_loss_stop_is_saved_with_the_receipt(cloud_trial):
    trial = cloud_trial
    trial.unpause()
    for n in range(31, 43):
        doc, _ = _snapshot(n)
        eth = doc["assets"]["ethereum"]
        eth["days"][30]["close"] = 500
        for row in eth["days"][31:]:
            row["close"] = 1
        eth["latest"] = eth["days"][-1].copy()
        if _cloud(trial, n, source=_local_feed(doc)) == "halted":
            assert trial.state()[2] == 1
            assert trial.receipt()["halted"] and not trial.receipt()["pending"]
            assert trial.receipt()["equity"] < 95000
            with pytest.raises(ValueError, match="paused"):
                _cloud(trial, n)
            return
    pytest.fail("Realized paper loss did not stop the trial")


def test_dashboard_build_isolated(tmp_path, monkeypatch):
    from scripts import run
    from pathlib import Path
    import shutil
    root = tmp_path / "repo"
    repo = Path(run.__file__).resolve().parents[1]
    for name in (*run._PAPER_MODULES, "trader/state.py"):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo/name, root/name)
    monkeypatch.setattr(run, "__file__", str(root/"scripts"/"run.py"))
    state = root/"trader/state.py"
    projection = state.read_bytes()
    state.write_text("# async def owner_report(env, now): pass")
    out = tmp_path/"outside"
    with pytest.raises(SystemExit):
        run.owner_workers([str(out)])
    assert not out.exists()
    state.write_text("async def owner_report(other): pass")
    with pytest.raises(SystemExit):
        run.owner_workers([str(out)])
    assert not out.exists()
    state.write_bytes(projection if b"async def owner_report(" in projection else
                      b"async def owner_report(env,now): return {}")
    with pytest.raises(SystemExit):
        run.owner_workers([str(root/"site")])
    assert run.owner_workers([str(out)]) == 0
    with pytest.raises(FileExistsError):
        run.owner_workers([str(out)])
    assert list((out/"owner").iterdir()) == [out/"owner/worker.mjs"]
    front = (out/"owner/worker.mjs").read_text("utf-8")
    assert not any(k in front for k in ("STOCK_DB", "TRIAL_DB", "owner_report", "XOSL_PAPER_ARCHIVE"))
    back = (out/"internal/worker.py").read_text("utf-8")
    assert "owner_report" in back and "scheduled" not in back
    assert not any((out/"internal").rglob("*.json"))
    assert not (out/"internal/trader/adapters/alpaca.py").exists()
    assert "https://paper.nordl.dev/" in (repo/"site/index.html").read_text("utf-8")


def test_owner_access_and_views(tmp_path):
    import subprocess
    from scripts import run
    worker = tmp_path / "owner.mjs"
    worker.write_bytes(run._owner_source().encode())
    check = tmp_path / "check.mjs"
    check.write_text(r"""
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import worker from './owner.mjs';
const host = "https://paper.nordl.dev/";
const email = "trial@example.invalid";
const ctx = {access:{aud:"owner",getIdentity:async()=>({email})}};
const row = {status:"active",currency:"USD",start:100000,equity:100128,cash:98000,
  session:"2026-12-28",observedAt:"2026-12-29T10:00:00Z",nextSession:"2026-12-29",fees:2,costs:4,
  drawdownPct:0,sessions:2,pending:[{side:"buy",symbol:"SOL/USD",day:"2026-12-28",quantity:3}],
  signals:[{symbol:"BTC/USD",action:"hold"}], holdings:[{symbol:"BTC/USD",quantity:0.05}],
  fills:[{side:"buy",symbol:"BTC/USD",quantity:0.05,day:"2026-12-28",fee:2}],
  history:[{day:"2026-12-27",equity:100000,basket:null,smallBasket:null},
           {day:"2026-12-28",equity:100128,basket:100200,smallBasket:100016}]};
let data={crypto:row,stocks:{status:"warming",currency:"NOK",session:"2026-12-28",
  observedAt:row.observedAt,readiness:["EQNR","DNB","MOWI","TEL","ORK"].map(symbol=>({symbol,sessions:12}))}};
let reads=0;
const env={OWNER_AUD:'owner',OWNER_EMAIL:email,REPORT:{async fetch(url,opt){
  assert.equal(url,"https://report.internal/books"); assert.deepEqual(opt,{redirect:'error'});
  reads++;return Response.json(data);
}}};
async function request(context,bindings=env,url=host,method="GET"){
  const response=await worker.fetch(new Request(url,{method}),bindings,context);
  assert.match(response.headers.get('cache-control'),/no-store/);
  assert.equal(response.headers.get("x-frame-options"),"DENY");
  return response;
}
for(const bad of [{},{access:{...ctx.access,aud:'other'}},
  {access:{...ctx.access,getIdentity:async()=>({email:"other@example.invalid"})}},
  {access:{aud:"owner",getIdentity(){throw Error("details")}}}])
  assert.equal((await request(bad)).status,403);
for (const key of ["OWNER_EMAIL","OWNER_AUD"])
  assert.equal((await request(ctx,{...env,[key]:undefined})).status,403);
assert.equal((await request(ctx,env,host+'data')).status,404);
assert.equal((await request(ctx,env,host,'POST')).status,404);
assert.equal(reads,0);
const response=await request(ctx), html=await response.text();
assert.equal(response.status,200);
assert.equal(reads,1);
const digest=createHash('sha256').update(html.match(/<style>([\s\S]*?)<\/style>/)[1]).digest('base64');
assert.ok(response.headers.get("content-security-policy").includes("sha256-"+digest));
for(const key of ["Buy SOL","Buy BTC","12 / 30","100,128.00","+0.128%","<svg","<circle","Full basket"])
  assert.ok(html.includes(key),key);
assert.ok(!html.includes(email) && !html.includes("<script"));
for(const label of ["+0.112 pp","-0.072 pp","Session history","18 more eligible sessions",
                    "Pending orders have not filled","Estimated slippage"])
  assert.ok(html.includes(label),label);
for(const label of ["Daily · Tracking","Hourly · Not connected","15 min · Not connected",
  "2026-12-29 10:00:00 UTC","Signal · 2026-12-28","2026-12-29 daily close","2026-12-30 00:00 UTC"])
  assert.ok(html.includes(label),label);
const now=Date.now();
const stamp=seconds=>new Date(now-seconds*1000).toISOString().replace("Z","000+00:00");
const cols=v=>Object.fromEntries(["BTC","ETH","SOL","XRP"].map(s=>[s+"/USD",v]));
const quarter={interval_minutes:15,rule:"sma_10_30",cash:98000,equity:100013.25,
 holdings:{"ETH/USD":0.5},readiness:cols(30),pending:[],outcomes:[],
 halted:false,reason:null,total_fills:1,total_fees:2,total_slippage:2};
const ticket={id:"sma_10_30:ETH/USD:2026-01-01T00:00:00+00:00",symbol:"ETH/USD",side:"buy",
 quantity:0.5,decision_at:stamp(450),expires_at:stamp(150)};
quarter.outcomes.push({...ticket,status:"filled",observed_at:stamp(412),resolved_at:stamp(401),
 price:4000,fee:2,slippage:2});
quarter.pending.push({...ticket,id:"sma_10_30:BTC/USD:2026-01-01T00:00:00+00:00",symbol:"BTC/USD",
 decision_at:stamp(20),expires_at:stamp(-280)});
const hourly={...quarter,interval_minutes:60,rule:"momentum_20",cash:100000,equity:100000,
 holdings:{},readiness:cols(12),pending:[],outcomes:[],total_fills:0,total_fees:0,total_slippage:0};
const payload={version:1,mode:"paper",currency:"USD",observed:cols(stamp(50)),as_of:stamp(15),books:[quarter,hourly]};
let fastReads=0;
const service={async fetch(url,opt){
  fastReads++;
  assert.equal(url,"https://intraday.internal/report");
  assert.equal(opt.method,"GET");assert.equal(opt.redirect,"error");
  return Response.json(payload);
}};
const fastEnv={...env,INTRADAY:service};
assert.equal((await request({},fastEnv)).status,403);
assert.equal((await request(ctx,fastEnv,host+"report")).status,404);
assert.equal(fastReads,0);
const pageFor=async(projection)=> (await request(ctx,{...env,
  INTRADAY:{fetch:async()=>Response.json(projection)}})).text();
const both=await (await request(ctx,fastEnv)).text();
for(const key of ["Hourly · Building history","15 min · Tracking","100,013.25","Filled at $4,000.00",
 "12 / 21","Orders expire after five minutes","Buy SOL","12 / 30"])assert.ok(both.includes(key),key);
assert.equal(fastReads,1);
assert.ok(!both.includes("Not connected")&&!both.includes(ticket.id));
const solo=await (await request(ctx,{...fastEnv,REPORT:null})).text();
assert.ok(solo.includes("100,013.25")&&solo.includes("Report unavailable")&&!solo.includes("Buy SOL"));
for(const change of [
 p=>p.as_of=stamp(-60), p=>p.observed["ETH/USD"]=stamp(150),p=>p.observed["BTC/USD"]=stamp(10),
 p=>p.books[1].rule="sma_10_30",p=>p.mode="live",p=>p.books.pop(),p=>p.books[1].readiness["BTC/USD"]=31,
 p=>p.books[0].holdings["<script>"]=1,p=>p.books[0].cash=-1,p=>p.books[0].total_fills=0,
 p=>p.books[0].outcomes[0].observed_at=stamp(460),p=>p.books[0].pending[0].expires_at=stamp(16),
 p=>p.books[0].reason="<script>",p=>p.books[0].halted=true,p=>p.debug="private-token",
 p=>{p.as_of=stamp(310);p.observed=cols(stamp(320))}
]){
  const bad=structuredClone(payload);change(bad);
  const broken=await pageFor(bad);
  assert.ok(!broken.includes("100,013.25")&&!broken.includes("<script>")&&!broken.includes("private-token"));
  assert.ok(broken.includes("Buy SOL")&&broken.includes("12 / 30"));
}
const stopped=structuredClone(payload);
Object.assign(stopped.books[0],{halted:true,pending:[],reason:"Daily loss limit"});
assert.ok((await pageFor(stopped)).includes("Daily loss limit. Orders stopped"));
const late=await (await request(ctx,{...env,INTRADAY:{fetch:()=>new Promise(()=>{})}})).text();
assert.ok(late.includes("Report unavailable")&&late.includes("Buy SOL"));
data.crypto={...row,status:"halted",pending:[],signals:[]};
assert.ok((await (await request(ctx)).text()).includes("Risk stop engaged"));
data.crypto={...row,pending:[],riskRejected:["ETH/USD"]};
assert.ok((await (await request(ctx)).text()).includes("Risk checks rejected ETH this session"));
for(const bad of [{riskRejected:["<script>"]},{nextSession:"2026-12-28"},{nextSession:"2026-12-30"},
  {pending:[{...row.pending[0],decisionAt:"2026-12-30T03:00:00Z"}]}]){
  data.crypto={...row,...bad};
  const result=await (await request(ctx)).text();
  assert.ok(result.includes("Report failed verification")&&!result.includes("<script>"));
}
data.crypto=row;
const warming=data.stocks;
data.stocks={...row,currency:"NOK",holdings:[],signals:[],fills:[],pending:[
  {symbol:"DNB",side:"buy",day:"2026-12-23",decisionAt:"2026-12-28T16:10:40+00:00",quantity:5}]};
const carried=await (await request(ctx)).text();
assert.ok(carried.includes("Next Oslo session · 2026-12-29")&&carried.includes("2026-12-28 16:10:40 UTC"));
data.stocks=warming;
const ready=data.stocks.readiness;
data.stocks.readiness=[ready[0],...ready.slice(0,4)];
assert.ok((await (await request(ctx)).text()).includes("Report failed verification"));
data.stocks.readiness=ready;
row.research={status:"active",session:row.session,timelyDays:16,
 trends:{through:row.session,assets:Object.fromEntries(["BTC","ETH","SOL","XRP"].map(k=>
 [k,{trend_pct:-0.7,relative_volume:0.81,turnover_pct:3.85}]))},comparison:{status:"insufficient",sessions:1}};
data.stocks.research={status:"warming",session:data.stocks.session,disclosures:{status:"verified",events:0,matched:0},
 comparison:{status:"unavailable",sessions:0}};
const details=await (await request(ctx)).text();
for(const text of ["Market activity","0.81×","3.85%","0 verified events","Building history. 1 comparison"])
 assert.ok(details.includes(text),text);
row.research.trends.assets.ETH.trend_pct="<script>";
const badResearch=await (await request(ctx)).text();
assert.ok(badResearch.includes("Waiting for verified research") && badResearch.includes("Buy BTC") && !badResearch.includes("<script>"));
data.crypto.fills[0].symbol="<b>secret</b>";
const failed=await (await request(ctx)).text();
assert.ok(failed.includes("failed verification") && !failed.includes("secret") && failed.includes("12 / 30"));
data={crypto:{status:"stale",currency:"USD"},stocks:{status:"inactive",currency:"NOK"}};
const empty=await (await request(ctx)).text();
assert.ok(empty.includes("Data overdue") && empty.includes("Awaiting activation") && !empty.includes("0.000%"));
assert.equal((await request(ctx,{...env,REPORT:null})).status,503);
""",encoding="utf-8")
    subprocess.run(["node", str(check)], check=True, timeout=20)


def test_offline_volume_module_has_no_external_clients():
    from pathlib import Path
    from scripts.run import _research_modules
    root = Path(__file__).resolve().parents[1]
    path = "trader/adapters/quotes.py"
    code = dict(_research_modules(root))[path]
    assert (b"def volume_confirmations(" in code) == (b"def volume_confirmations(" in (root/path).read_bytes())
    assert b"import ccxt" not in code and b"import alpaca" not in code


def test_close_requires_private_grant_and_never_retries(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from trader.benchmark import scheduled_paper, TemporaryPaperSource
    from trader.strategies import crossover
    calls = []
    _, now = _snapshot(31)

    async def stock(db, clock, fetch, *, official):
        calls.append(official)
        raise TemporaryPaperSource("stop")

    monkeypatch.setattr(crossover,"advance_stock_trial",stock)
    env = SimpleNamespace(TRIAL_DB=None, STOCK_DB=object(), STOCK_ENABLED="1",
                          STOCK_SOURCE=SimpleNamespace(fetch=object()), STOCK_BASIS="official_close")
    for grant in [None, "wrong", "xosl-five-private-paper-v1"]:
        env.STOCK_GRANT=grant
        with pytest.raises(RuntimeError,match="stocks"):
            asyncio.run(scheduled_paper(env, now, None))
    assert calls==[True]


def _daily_reports(trial, kind, book="crypto"):
    return [json.loads(row[0]) for row in trial.db.execute(
        "SELECT report FROM paper_daily_journal WHERE book=? AND kind=? ORDER BY event_key",
        (book, kind))]


def test_private_daily_journals_stay_separate(cloud_trial):
    import asyncio
    import sqlite3
    from types import SimpleNamespace
    from trader import benchmark as b
    stock = object.__new__(_PrivateD1)
    stock.before_write = None
    stock.lose_response = False
    stock.db = sqlite3.connect(":memory:", isolation_level=None)
    stock.db.execute(b.DAILY_JOURNAL_SCHEMA)
    stock.db.execute("CREATE TABLE stock_trial(id, envelope)")
    stock.db.execute("INSERT INTO stock_trial VALUES(1, '{}')")
    env = SimpleNamespace(TRIAL_DB=cloud_trial, STOCK_DB=stock, STOCK_ENABLED="1",
                          STOCK_SOURCE=SimpleNamespace(fetch=object()),
                          STOCK_BASIS="official_close", PAPER_RESEARCH="1")
    cloud_trial.db.execute(b.DAILY_JOURNAL_SCHEMA)
    cloud_trial.unpause()
    doc, now = _snapshot(31)
    with pytest.raises(RuntimeError, match="review: stocks$"):
        asyncio.run(b.scheduled_paper(env, now, _local_feed(doc)))
    assert not _daily_reports(cloud_trial, "attempt", "stocks")
    assert not _daily_reports(stock, "attempt", "crypto")
    assert _daily_reports(stock, "attempt", "stocks")[0]["status"] == "failed"
    assert len(_daily_reports(cloud_trial, "session")) == 2


def test_journal_recovery_duplicates_and_failures(cloud_trial):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark as b
    t = cloud_trial
    t.db.execute(b.DAILY_JOURNAL_SCHEMA)
    t.unpause()
    env = SimpleNamespace(TRIAL_DB=t, PAPER_RESEARCH="1")
    doc, now = _snapshot(31)
    asyncio.run(b.scheduled_paper(env, now, _local_feed(doc)))
    saved = t.state()
    seed, day = _daily_reports(t, "session")
    assert [seed["origin"], day["origin"]] == ["recovered", "forward"]
    assert seed["orders"][0]["status"] == "pending"
    fill, = day["orders"]
    assert fill["status"] == "filled" and fill["decisionAt"] == seed["decisionAt"]
    assert fill["price"] == pytest.approx(130 * 1.001)
    assert day["costs"] == pytest.approx(fill["fee"] + fill["slippage"])
    assert day["pnl"] == pytest.approx(-day["costs"])
    assert len(day["decisions"]) == 4 and "marks" not in day
    asyncio.run(b.scheduled_paper(env, now + timedelta(minutes=1), _local_feed(doc)))
    with pytest.raises(RuntimeError, match="crypto"):
        asyncio.run(b.scheduled_paper(env, now + timedelta(minutes=2), _local_feed("sensitive-feed")))
    attempts = _daily_reports(t, "attempt")
    assert sorted(x["status"] for x in attempts) == ["duplicate", "failed", "recorded"]
    assert "sensitive-feed" not in json.dumps(attempts)
    assert _daily_reports(t, "session") == [seed, day] and t.state() == saved
    t.db.execute("DELETE FROM paper_daily_journal WHERE kind='session' AND event_key=?", (day["session"],))
    asyncio.run(b.scheduled_paper(env, now + timedelta(minutes=3), _local_feed(doc)))
    recovered = _daily_reports(t, "session")
    assert len(recovered) == 2 and recovered[1]["origin"] == "recovered"
    assert recovered[1]["orders"] == day["orders"] and t.state() == saved
    with pytest.raises(RuntimeError, match="crypto missed"):
        asyncio.run(b.scheduled_paper(env, now + timedelta(days=2), _local_feed(doc)))
    assert _daily_reports(t, "attempt")[-1]["status"] == "missed"


def test_daily_journal_failure_does_not_repeat_market(cloud_trial):
    import asyncio
    from types import SimpleNamespace
    from trader import benchmark as b
    cloud_trial.unpause()
    doc, now = _snapshot(31)
    env = SimpleNamespace(TRIAL_DB=cloud_trial, PAPER_RESEARCH="1")
    calls = []

    async def source(url, **opts):
        calls.append(url)
        return await _local_feed(doc)(url, **opts)

    with pytest.raises(RuntimeError, match="journal incomplete"):
        asyncio.run(b.scheduled_paper(env, now, source))
    assert len(calls) == 1 and len(cloud_trial.receipt()["fills"]) == 1
    saved = cloud_trial.state()
    cloud_trial.db.execute(b.DAILY_JOURNAL_SCHEMA)
    asyncio.run(b.scheduled_paper(env, now+timedelta(minutes=1), source))
    assert cloud_trial.state() == saved
    assert [x["origin"] for x in _daily_reports(cloud_trial, "session")] == ["recovered"] * 2


@pytest.mark.parametrize("hour", [11, 18])
def test_daily_stock_simulation_and_historical_provenance(hour):
    from trader import benchmark as b
    from trader.strategies import crossover as c
    calendar = c._close_calendar()
    log, prior = [], {}
    for d in (29, 30):
        now = datetime(2026, 12, d, hour, tzinfo=timezone.utc)
        days = c._sessions(calendar, now.date())
        prices = {s: [dict(date=day, close=str(100+calendar["sessions"].index(day)))
                      for day in days] for s in c._OSLO}
        prior = c._paper_day(prior, prices, days, calendar, now, basis="official_close")
        prior["closeReceipt"] = "a" * 64
        log.append({k: v for k, v in prior.items() if k not in ("proofs", "calendar")})

    def project():
        raw = c._json(dict(version=1, state=prior, log=log, digest=c._digest([prior, log])))
        return list(b._daily_rows("stocks", raw, now))

    first, second = project()
    assert {x["reason"] for x in first["decisions"]} == {"fast_above_flat"}
    assert len(second["orders"]) == 5
    if hour == 18:
        assert all(o["status"] == "carried" and o["decisionAt"] == first["decisionAt"]
                   for o in second["orders"])
        return
    assert {x["reason"] for x in second["decisions"]} == {"already_held"}
    fill = second["orders"][0]
    assert fill["decisionAt"] == first["decisionAt"] and fill["priceSource"] == "simulated"
    assert fill["price"] == pytest.approx((100+calendar["sessions"].index(days[-1]))*1.001)
    assert "closeReceipt" not in second and "proofs" not in second
    prior["fills"][0]["price"] *= 2
    with pytest.raises(ValueError):
        project()
    for f in prior["fills"]:
        f.pop("price")
    prior.pop("reasons")
    log[-1].pop("reasons")
    _, older = project()
    assert older["orders"][0]["priceSource"] == "derived_from_charges"
    assert older["orders"][0]["price"] == pytest.approx(fill["price"])
    assert {x["reason"] for x in older["decisions"]} == {"not_recorded"}
