"""What doing nothing would have earned.

Without this, every question about the desk is unanswerable. It held for a
week: was that discipline or timidity? It made three trades: did they beat
simply owning the same coins? "The strategy is up 2%" is not information -
up against what, over what period, versus what alternative?

The benchmark is an equal-weight basket of the symbols being watched, bought
once at inception and never touched. That is the honest thing to beat: it is
what you would have had if you had skipped all of this and pressed buy.

Three choices worth stating, because each one could have flattered the desk:

  - The basket pays the same entry slippage and fees the paper venue charges.
    A benchmark that enters at a perfect mid price is not one anyone could
    have had, and the difference compounds into a free head start.
  - The basket is fixed at inception. Adding a symbol later does not
    retroactively buy it, because a benchmark that changes when the watchlist
    changes can be tuned after the fact into whatever you want to beat.
  - Elapsed time is always reported alongside the number. Two days of
    outperformance is noise wearing a percentage sign, and the figure should
    arrive with the context needed to dismiss it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import json
from datetime import datetime, timezone
from pathlib import Path

# Below this, any comparison is noise. Reported anyway, but labelled.
MEANINGFUL_DAYS = 30


class Benchmark:
    """An equal-weight basket, bought once and held."""

    def __init__(self, path: Path, starting_cash: float,
                 slippage_bps: float = 10.0, fee_bps: float = 10.0) -> None:
        self.path = Path(path)
        self.starting_cash = float(starting_cash)
        self.slippage_bps = slippage_bps
        self.fee_bps = fee_bps
        self.started_at: str | None = None
        self.holdings: dict[str, float] = {}
        self.entry_prices: dict[str, float] = {}
        self.cash_left = 0.0
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            # A corrupt benchmark is not worth crashing over, but it must not
            # silently restart at today's prices either - that would erase a
            # drawdown and make the desk look better than it is. Left unstarted
            # so the next tick re-establishes it and the reset is visible in
            # started_at.
            return
        self.started_at = stored.get("started_at")
        self.holdings = {k: float(v) for k, v in (stored.get("holdings") or {}).items()}
        self.entry_prices = {k: float(v) for k, v in (stored.get("entry_prices") or {}).items()}
        self.cash_left = float(stored.get("cash_left", 0.0))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({
            "started_at": self.started_at,
            "holdings": self.holdings,
            "entry_prices": self.entry_prices,
            "cash_left": self.cash_left,
            "starting_cash": self.starting_cash,
        }, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    # -- lifecycle -----------------------------------------------------------

    @property
    def started(self) -> bool:
        return bool(self.holdings)

    def start(self, prices: dict[str, float]) -> None:
        """Buy the basket once, at the first tick where prices are available."""
        priceable = {s: p for s, p in prices.items() if p and p > 0}
        if not priceable or self.started:
            return

        per_symbol = self.starting_cash / len(priceable)
        spent = 0.0
        for symbol, price in priceable.items():
            # The same pessimistic entry the paper venue would have charged.
            entry = price * (1 + self.slippage_bps / 10_000)
            gross = per_symbol / (1 + self.fee_bps / 10_000)
            quantity = gross / entry
            self.holdings[symbol] = quantity
            self.entry_prices[symbol] = entry
            spent += per_symbol

        self.cash_left = self.starting_cash - spent
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._save()

    def value(self, prices: dict[str, float]) -> float:
        """Mark the basket to market, holding un-priceable legs at entry."""
        total = self.cash_left
        for symbol, quantity in self.holdings.items():
            price = prices.get(symbol) or self.entry_prices.get(symbol, 0.0)
            total += quantity * price
        return total

    def compare(self, strategy_equity: float, prices: dict[str, float]) -> dict:
        """The comparison, with enough context to be dismissed if it is noise."""
        if not self.started:
            return {"available": False, "reason": "not started yet"}

        held = self.value(prices)
        days = 0.0
        if self.started_at:
            try:
                elapsed = datetime.now(timezone.utc) - datetime.fromisoformat(self.started_at)
                days = round(elapsed.total_seconds() / 86400, 2)
            except (TypeError, ValueError):
                pass

        benchmark_return = (held / self.starting_cash - 1) * 100
        strategy_return = (strategy_equity / self.starting_cash - 1) * 100

        return {
            "available": True,
            "started_at": self.started_at,
            "days_running": days,
            "basket": sorted(self.holdings),
            "buy_and_hold_value": round(held, 2),
            "buy_and_hold_return_pct": round(benchmark_return, 2),
            "strategy_value": round(strategy_equity, 2),
            "strategy_return_pct": round(strategy_return, 2),
            # The only number that matters: did the work beat not working.
            "excess_return_pct": round(strategy_return - benchmark_return, 2),
            "meaningful": days >= MEANINGFUL_DAYS,
            "caveat": (
                ""
                if days >= MEANINGFUL_DAYS
                else f"only {days:.1f} days - too short to mean anything, "
                     f"treat any difference as noise until about {MEANINGFUL_DAYS}"
            ),
        }


@dataclass(frozen=True)
class Holdout:
    """One synthetic universe in one currency, with a predeclared marking schedule."""
    symbols: tuple[str, ...]
    training_end: datetime
    dates: tuple[datetime, ...]
    capital: float
    max_age_seconds: float
    fee_bps: float
    spread_bps: float
    slippage_bps: float
    max_drawdown_pct: float
    max_turnover_pct: float
    operating_cost_per_step: float = 0.0


@dataclass(frozen=True)
class Mark:
    symbol: str
    price: float
    observed: datetime
    available: datetime


@dataclass(frozen=True)
class EvaluationStep:
    """Already simulated long-only positions and an independent cash/equity ledger."""
    at: datetime
    marks: tuple[Mark, ...]
    decision_at: datetime
    status: str
    units: tuple[float, ...]  # Same fixed order as the symbols and marks.
    cash: float
    equity: float
    risk_ok: bool


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _utc(value):
    return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() == timezone.utc.utcoffset(None)


def evaluate_holdout(plan: Holdout, steps: tuple[EvaluationStep, ...]) -> dict:
    """Score a full synthetic holdout or raise a bounded stop reason.

    Decisions must precede each execution mark. Costs use mid notional,
    half the quoted spread on each side, and one fee and slippage charge.
    Terminal positions are marked, not liquidated. Turnover counts both
    buys and sells relative to starting capital. No persisted desk state.
    """
    if not isinstance(plan, Holdout):
        raise ValueError("invalid_plan")
    symbols, dates = plan.symbols, plan.dates
    if (not isinstance(symbols, tuple) or not symbols or
            any(not isinstance(s, str) or not s or s != s.strip() for s in symbols) or
            len(set(symbols)) != len(symbols)):
        raise ValueError("invalid_universe")
    if (not isinstance(dates, tuple) or len(dates) < 2 or not _utc(plan.training_end)
            or not all(map(_utc, dates)) or plan.training_end >= dates[0]
            or any(a >= b for a, b in zip(dates, dates[1:]))):
        raise ValueError("invalid_schedule")
    capital = plan.capital
    costs = (plan.fee_bps, plan.spread_bps, plan.slippage_bps)
    if (not all(_finite(x) and x >= 0 for x in (*costs, capital, plan.max_age_seconds,
            plan.operating_cost_per_step, plan.max_drawdown_pct, plan.max_turnover_pct))
            or capital <= 0 or plan.max_drawdown_pct > 100):
        raise ValueError("invalid_limits")
    if not isinstance(steps, tuple) or len(steps) != len(dates):
        raise ValueError("incomplete_window")
    rates = (plan.fee_bps / 10000, plan.spread_bps / 20000, plan.slippage_bps / 10000)
    rate = sum(rates)
    if rate >= 1:
        raise ValueError("invalid_costs")

    tolerance = min(1e-8, capital * 1e-12)
    previous = (0.0,) * len(symbols)
    cash = peak = basket_peak = capital
    turnover = drawdown = basket_drawdown = 0.0
    previous_time = plan.training_end
    for i, (date, step) in enumerate(zip(dates, steps)):
        if not isinstance(step, EvaluationStep) or not _utc(step.at) or step.at != date:
            raise ValueError("unexpected_step")
        if step.status not in ("hold", "rebalance") or step.risk_ok is not True:
            raise ValueError("decision_or_risk_failure")
        if (not _utc(step.decision_at) or not previous_time <= step.decision_at < date
                or (date - step.decision_at).total_seconds() > plan.max_age_seconds):
            raise ValueError("invalid_decision_time")
        if (not isinstance(step.marks, tuple) or not all(isinstance(q, Mark) for q in step.marks)
                or tuple(q.symbol for q in step.marks) != symbols):
            raise ValueError("universe_mismatch")
        for q in step.marks:
            if (not _finite(q.price) or q.price <= 0 or not _utc(q.observed) or not _utc(q.available)
                    or not step.decision_at < q.observed <= q.available <= date
                    or (date - q.observed).total_seconds() > plan.max_age_seconds):
                raise ValueError("invalid_mark")
        if (not isinstance(step.units, tuple) or len(step.units) != len(symbols)
                or any(not _finite(n) or n < 0 for n in step.units)
                or (step.status == "hold") != (step.units == previous)):
            raise ValueError("invalid_position")
        prices = [q.price for q in step.marks]
        if i == 0:
            basket_notional = capital / (1 + rate)
            basket = [basket_notional / len(symbols) / price for price in prices]
        held = sum(n*p for n, p in zip(basket, prices))
        delta = [(n-old)*p for n, old, p in zip(step.units, previous, prices)]
        traded = sum(map(abs, delta))
        turnover += traded
        cash -= sum(delta) + traded*rate + plan.operating_cost_per_step
        equity = cash + sum(n*p for n, p in zip(step.units, prices))
        if (not all(map(_finite, (cash, equity, held, turnover, step.cash, step.equity)))
                or cash < -tolerance or step.cash < 0 or equity <= 0 or held <= 0
                or not math.isclose(step.cash, cash, abs_tol=tolerance, rel_tol=1e-12)
                or not math.isclose(step.equity, equity, abs_tol=tolerance, rel_tol=1e-12)):
            raise ValueError("reconciliation_failed")
        peak, basket_peak = max(peak, equity), max(basket_peak, held)
        drawdown = max(drawdown, 100 * ((peak - equity) / peak))
        basket_drawdown = max(basket_drawdown, 100 * ((basket_peak - held) / basket_peak))
        if drawdown > plan.max_drawdown_pct or turnover / capital * 100 > plan.max_turnover_pct:
            raise ValueError("risk_limit")
        previous, previous_time = step.units, date

    def score(value, amount, loss, overhead=0.0):
        metrics = dict(value=value, return_pct=(value / capital - 1) * 100,
                       turnover_pct=amount / capital * 100, max_drawdown_pct=loss,
                       fees=amount*rates[0], spread=amount*rates[1],
                       slippage=amount*rates[2], operating_cost=overhead)
        if not all(map(_finite, metrics.values())):
            raise ValueError("invalid_result")
        return metrics

    days = (dates[-1] - dates[0]).total_seconds() / 86400
    return dict(samples=len(dates), excluded=0, days=days, start=dates[0], end=dates[-1],
                short_sample=days < MEANINGFUL_DAYS,
                caveat="Short sample, treat differences as noise" if days < MEANINGFUL_DAYS else "",
                strategy=score(equity, turnover, drawdown, len(steps)*plan.operating_cost_per_step),
                equal_weight=score(held, basket_notional, basket_drawdown),
                cash=score(capital, 0, 0),
                excess_vs_cash_pct=(equity / capital - 1) * 100,
                excess_vs_basket_pct=(equity - held) / capital * 100)
