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
    for forbidden in ("state.json", "fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon",
                      "EventSource", "<form", "https://", "halt_reason", "venues", "order_id"):
        assert forbidden not in page
