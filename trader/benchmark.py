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


# Separate offline evaluation. A matching ledger proves accounting consistency,
# not that the operator kept the holdout unseen. Freeze rules before the run.
_FROZEN_RULES = ("sma_10_30", "momentum_20", "breakout_20_10")


def _session_check(plan, steps, currency):
    """Match normalized UTC closes or reviewed Oslo sessions to the frozen run."""
    from datetime import timedelta
    from .strategies.crossover import _CLOSED, _OSLO, _oslo_time

    crypto = {s+"/USD" for s in _TRIAL.values()}
    if not ((currency == "USD" and set(plan.symbols) <= crypto)
            or (currency == "NOK" and set(plan.symbols) == set(_OSLO))):
        raise ValueError("invalid_universe")
    # Pin the first observation to the cutoff rather than trusting the first
    # row of an external run. Without a prior last-trade receipt, an intraday
    # Oslo cutoff cannot establish that the rest of that session was empty.
    expected = plan.training_end.date() + timedelta(days=1)
    if currency == "NOK":
        local = _oslo_time(plan.training_end)
        if not "2026-12-01" <= str(local.date()) <= "2027-01-31":
            raise ValueError("unverified_session")
        expected = local.date() + timedelta(days=int((local.hour, local.minute) >= (16, 30)))
    for row in steps:
        day = None
        for mark in row.marks:
            at = mark.observed
            if currency == "USD":
                if any((at.hour, at.minute, at.second, at.microsecond)):
                    raise ValueError("unfinished_close")
            else:
                at = _oslo_time(at)
                if (not "2026-12-01" <= str(at.date()) <= "2027-01-31"
                        or at.weekday() >= 5 or str(at.date()) in _CLOSED
                        or not (9, 0, 0, 0) <= (at.hour, at.minute, at.second,
                                                at.microsecond) <= (16, 30, 0, 0)):
                    raise ValueError("unverified_session")
            if day and at.date() != day:
                raise ValueError("mixed_sessions")
            day = at.date()
        while currency == "NOK" and (expected.weekday() >= 5 or str(expected) in _CLOSED):
            expected += timedelta(days=1)
        if day != expected:
            raise ValueError("missing_session")
        expected = day + timedelta(days=1)


def _small_basket(plan, steps, currency, rate):
    """Once-only 2% allocation per name, including entry costs, balance in cash."""
    budget = plan.capital*.02
    quantities = [budget/(mark.price*(1+rate)) for mark in steps[0].marks]
    if currency == "NOK":
        quantities = [int(q) for q in quantities]
    entry = sum(q*m.price for q, m in zip(quantities, steps[0].marks))
    cash = plan.capital - entry*(1+rate)
    peak, drawdown = plan.capital, 0.
    for step in steps:
        value = cash + sum(q*m.price for q, m in zip(quantities, step.marks))
        if not _finite(value) or value <= 0:
            raise ValueError("invalid_passive")
        peak = max(peak, value)
        drawdown = max(drawdown, 100 * ((peak-value)/peak))
    return dict(value=value, return_pct=(value/plan.capital-1)*100, costs=entry*rate,
                turnover_pct=100*(entry/plan.capital), max_drawdown_pct=drawdown)


def _concentration(plan, steps, currency, rate):
    """Count completed round trips after execution costs, leaving open marks unrealised."""
    held = {}
    profits = []
    single = 0.
    for step in steps:
        for quantity, mark in zip(step.units, step.marks):
            key = mark.symbol
            if currency == "NOK" and quantity != int(quantity):
                raise ValueError("fractional_share")
            single = max(single, quantity*mark.price/step.equity)
            if key in held:
                count, cost = held[key]
                if not quantity:
                    profits.append(count*mark.price*(1-rate)-cost)
                    del held[key]
                elif quantity != count:
                    raise ValueError("unexpected_resize")
            elif quantity:
                held[key] = quantity, quantity*mark.price*(1+rate)
    wins = [value for value in profits if value > 0]
    best = max(wins) if wins else None
    # Simple attribution. Do not re-size subsequent trades or imply a re-run.
    return dict(round_trips=len(profits), winners=len(wins),
                best_trade_share_of_winning_pnl_pct=100*(best/sum(wins)) if best else None,
                without_best_trade_pct=((steps[-1].equity-best)/plan.capital-1)*100 if best else None,
                max_single_exposure_pct=100*single)


def _compare_case(plan, rows, currency, stress):
    from dataclasses import replace

    if stress:
        # Keep sealed positions fixed. Only variable execution friction doubles.
        plan = replace(plan, fee_bps=2*plan.fee_bps, spread_bps=2*plan.spread_bps,
                       slippage_bps=2*plan.slippage_bps)
    rate = (plan.fee_bps + plan.spread_bps/2 + plan.slippage_bps)/10000
    if stress:
        extra, previous, trial = 0., (0,)*len(plan.symbols), []
        for row in rows:
            extra += sum(abs(q-old)*m.price for q, old, m in
                         zip(row.units, previous, row.marks))*(rate/2)
            trial.append(replace(row, cash=row.cash-extra, equity=row.equity-extra))
            previous = row.units
        rows = tuple(trial)
    report = evaluate_holdout(plan, rows)
    passive = _small_basket(plan, rows, currency, rate)
    report["equal_weight"]["basis"] = "theoretical_fractional_units"
    passive["basis"] = "whole_shares" if currency == "NOK" else "fractional_units"
    report["small_basket"] = passive
    report["excess_vs_small_basket_pct"] = report["strategy"]["return_pct"] - passive["return_pct"]
    report["concentration"] = _concentration(plan, rows, currency, rate)
    return report


def evaluate_contenders(plan, ledgers, *, currency, as_of):
    """Score one complete, externally frozen offline comparison. Never select a rule.

    All contenders use exactly the same prices, availability, costs and decision
    clocks. A risk-limit violation or a failed stress replay invalidates the run.
    Cash and passive controls incur no active strategy overhead. The full
    reference uses theoretical fractional units, including for stocks.
    This checks supplied ledgers. It cannot prove who generated them,
    that they follow the named rules, or that the data were unseen.
    """
    if (not isinstance(plan, Holdout) or not _utc(as_of)
            or not isinstance(plan.dates, tuple) or not 2 <= len(plan.dates) <= 5000
            or not _utc(plan.dates[-1]) or plan.dates[-1] > as_of
            or not isinstance(ledgers, dict) or set(ledgers) != set(_FROZEN_RULES)):
        raise ValueError("incomplete_comparison")
    results = {}
    reference = ledgers[_FROZEN_RULES[0]]
    for name in _FROZEN_RULES:
        rows = ledgers[name]
        # Reconcile submitted equity, limits, costs and mark chronology first.
        evaluate_holdout(plan, rows)
        if not results:
            _session_check(plan, rows, currency)
        previous = plan.training_end
        for step, control in zip(rows, reference):
            if step.decision_at != previous or step.marks != control.marks:
                raise ValueError("mismatched_sample")
            previous = step.at
        results[name] = dict(base=_compare_case(plan, rows, currency, False),
                             stress=_compare_case(plan, rows, currency, True))
    return dict(currency=currency, mode="offline", promotion_allowed=False,
                evidence="supplied_ledgers", unseen_verified=False,
                strategy_provenance_verified=False,
                cost_model="simplified additive fee + half spread + slippage on mid notional",
                insufficient_history=(len(plan.dates) < MEANINGFUL_DAYS or
                                      results[_FROZEN_RULES[0]]["base"]["short_sample"]),
                strategies=results)


def evaluate_windows(windows, *, currency, as_of):
    """Ordered independent windows, each starting flat. Never compound across resets."""
    if not isinstance(windows, tuple) or not windows:
        raise ValueError("missing_windows")
    reports = []
    first = previous = None
    for plan, ledgers in windows:
        report = evaluate_contenders(plan, ledgers, currency=currency, as_of=as_of)
        terms = (plan.symbols, plan.capital, plan.fee_bps, plan.spread_bps, plan.slippage_bps,
                 plan.max_age_seconds, plan.operating_cost_per_step,
                 plan.max_drawdown_pct, plan.max_turnover_pct)
        if previous and (plan.training_end < previous or terms != first):
            raise ValueError("overlap_or_changed_terms")
        first, previous = terms, plan.dates[-1]
        reports.append(report)
    return tuple(reports)


# A private, append-only paper experiment. This path has no venue factory,
# credential loading, network client, publication hook or live-mode argument.
_TRIAL = {"bitcoin": "BTC", "ethereum": "ETH", "solana": "SOL", "xrp": "XRP"}


def _daily_closes(doc, today):
    from datetime import date, timedelta
    if (not isinstance(doc, dict) or doc.get("provider") != "Alchemy Prices API"
            or doc.get("currency") != "USD" or not isinstance(doc.get("assets"), dict)):
        raise ValueError("Expected Nordl daily USD observations")
    cutoff = today - timedelta(days=1)
    marks = {}
    for key, symbol in _TRIAL.items():
        asset = doc["assets"].get(key)
        if (not isinstance(asset, dict) or asset.get("symbol") != symbol
                or sum(isinstance(x, dict) and x.get("symbol") == symbol
                       for x in doc["assets"].values()) != 1):
            raise ValueError("Missing or ambiguous asset")
        rows = asset.get("days")
        if not isinstance(rows, list) or not rows or asset.get("latest") != rows[-1]:
            raise ValueError("Inconsistent latest observation")
        previous = None
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("day"), str):
                raise ValueError("Missing observation")
            d = date.fromisoformat(row["day"])
            value = row.get("close")
            if (d.isoformat() != row["day"] or d > cutoff or (previous and d <= previous)
                    or row.get("asOf") != (d + timedelta(days=1)).isoformat() + "T00:00:00Z"
                    or type(value) not in (float, int) or not 0 < value < 1e15):
                raise ValueError("Invalid or unfinished close")
            marks.setdefault(d, {})[symbol+"/USD"] = float(value)
            previous = d
        if previous != cutoff:
            raise ValueError("Stale close")
    window = [cutoff - timedelta(days=i) for i in reversed(range(30))]
    if any(len(marks.get(d, {})) != len(_TRIAL) for d in window):
        raise ValueError("Need 30 consecutive complete dates")
    return marks, window


def _unique_trial_fields(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Ambiguous fields in trial snapshot")
    return obj


def _compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _trial_rows(records, switch):
    """Replay each prior decision, then settle it only against the following close."""
    from dataclasses import replace
    from datetime import timedelta
    from .adapters.paper import PaperVenue
    from .risk import PaperDrawdown, RiskGuard, RiskLimits, RiskRejection
    from .strategies.crossover import Crossover
    from .strategy import Context, PriceHistory

    symbols = tuple(s+"/USD" for s in _TRIAL.values())
    initial = 100000.0
    limits = RiskLimits(max_order_notional=10000, max_daily_notional=30000,
                        max_open_positions=5, daily_loss_limit=5000,
                        symbol_allowlist=symbols, allow_short=False, slippage_bps=50)
    risk = RiskGuard(limits, switch)
    # The verified seed is all cash. Rebuild its high-water mark from the
    # sealed series, leaving the seed and prior decision bytes unchanged.
    drawdown = PaperDrawdown.start(initial)
    history = PriceHistory(maxlen=30)
    rule = Crossover(symbols, fast=10, slow=30, allocation=0.02)
    pending, marks, basket = [], {}, {}
    venue = PaperVenue(marks.__getitem__, initial, slippage_bps=10, fee_bps=10)
    previous = None
    for index, (day, observed, values) in enumerate(records):
        if switch.engaged or drawdown.halted:
            raise ValueError("Cannot advance a halted paper trial")
        if (previous and day != previous + timedelta(days=1)) or set(values) != set(symbols):
            raise ValueError("Missing close or unexpected symbol")
        if any(type(v) is not float or not 0 < v < 1e15 for v in values.values()):
            raise ValueError("Invalid stored mark")
        now = datetime.fromisoformat(observed)
        if now.tzinfo != timezone.utc or now.date() != day + timedelta(days=1):
            raise ValueError("Decision outside its window")
        fills, rejected = [], []
        marks.update(values)
        for s in symbols:
            history.record(s, marks[s])
        if index < 29:
            previous = day
            continue
        if index == 30:
            basket = {s: initial / len(symbols) / marks[s] / 1.001**2 for s in symbols}
        # Use this close before settling yesterday's instructions. Recheck
        # after every fill so the cost of one order can stop the next.
        marked, eligible = drawdown.mark(day, venue.equity(), pending)
        if marked.halted:
            switch.engage("Paper portfolio drawdown stop")
        for intent in eligible:
            symbol = intent.symbol
            positions = venue.positions()
            held = positions[symbol].quantity if symbol in positions else 0
            try:
                risk.check(replace(intent, reference_price=marks[symbol]), len(positions), held, now)
            except RiskRejection:
                rejected.append(symbol)
                continue
            before = venue.realised_pnl
            fill = venue.market_order(symbol, intent.side, intent.quantity)
            risk.record_fill(fill.quantity * fill.price, venue.realised_pnl - before)
            fills.append(dict(symbol=symbol, side=fill.side, quantity=fill.quantity,
                              price=fill.price, fee=fill.fee, decisionDay=str(previous)))
            # Each intraday check uses the same immutable prior checkpoint.
            # Only the final post-cost valuation advances the session peak.
            marked, _ = drawdown.mark(day, venue.equity())
            if marked.halted:
                switch.engage("Paper portfolio drawdown stop")
            if switch.engaged:
                break
        drawdown = marked
        context = Context(now, marks.copy(), venue.positions(), venue.cash(), "paper", history)
        pending = [] if switch.engaged else rule.decide(context)
        passive = sum(q * marks[s] for s, q in basket.items()) if basket else initial
        yield dict(day=str(day), savedUTC=observed, mode="paper", fills=fills, rejected=rejected,
                   pending=[[o.symbol, o.side, o.quantity] for o in pending],
                   holdings={k:v.quantity for k,v in venue.positions().items()},
                   equity=venue.equity(), cash=venue.cash(), cashBenchmark=initial,
                   basket=passive, smallBasket=initial*.92 + passive*.08,
                   halted=switch.engaged)
        previous = day


def _trial_seal(warm, days):
    import hashlib
    return hashlib.sha256(_compact([warm, days]).encode("utf-8")).hexdigest()


def _trial_transition(warm, old, marks, cutoff, now, switch):
    """Common replay path for local SQLite and the isolated cloud ledger."""
    from datetime import date, timedelta
    records = []
    for day, prices in warm:
        d = date.fromisoformat(day)
        stamp = datetime.combine(d + timedelta(days=1), datetime.min.time(), timezone.utc)
        records.append((d, stamp.isoformat(), json.loads(prices, object_pairs_hook=_unique_trial_fields)))
    records.extend((date.fromisoformat(d), stamp, json.loads(p, object_pairs_hook=_unique_trial_fields)) for d,stamp,p,_ in old)
    for d, stamp, prices in records:
        if d in marks and any(prices.get(s) != v for s,v in marks[d].items()):
            raise ValueError("Previously recorded price changed")
    if old and (records[-1][0] > cutoff or datetime.fromisoformat(old[-1][1]) > now):
        raise ValueError("Clock rollback")
    repeat = bool(old and records[-1][0] == cutoff)
    if not repeat:
        records.append((cutoff, now.isoformat(), marks[cutoff]))
    rows = list(_trial_rows(records, switch))
    if any(_compact(row) != stored[3] for row, stored in zip(rows, old)):
        raise ValueError("Prior paper decision failed replay")
    entry = None
    if not repeat:
        entry = (str(cutoff), now.isoformat(), _compact(marks[cutoff]), _compact(rows[-1]))
    return rows[-1], entry


def advance_trial(root: Path, doc, now: datetime, *, initialize=False):
    """Trusted clock supplied by CLI. Exactly one receipt per completed UTC day."""
    import sqlite3
    from contextlib import closing
    from .risk import KillSwitch

    if now.tzinfo != timezone.utc:
        raise ValueError("UTC clock required")
    marks, window = _daily_closes(doc, now.date())
    cutoff = window[-1]
    switch = KillSwitch(root/"HALT")
    if switch.engaged:
        raise ValueError("Paper trial halted")
    path = root/"trial.sqlite"
    if path.is_symlink() or initialize == path.exists():
        raise ValueError("Initialize exactly once, then resume the same ledger")
    if initialize:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if initialize:
            db.execute("CREATE TABLE checkpoint(id INTEGER PRIMARY KEY CHECK(id=1), digest TEXT)")
            db.execute("CREATE TABLE warmup(day TEXT PRIMARY KEY, prices TEXT NOT NULL)")
            db.execute("CREATE TABLE days(day TEXT PRIMARY KEY, saved TEXT, prices TEXT, receipt TEXT)")
            db.executemany("INSERT INTO warmup VALUES(?,?)",
                           [(str(d), _compact(marks[d])) for d in window[:-1]])
        warm = list(db.execute("SELECT day, prices FROM warmup ORDER BY day"))
        old = list(db.execute("SELECT day, saved, prices, receipt FROM days ORDER BY day"))
        if len(warm) != 29 or (not old and not initialize):
            raise ValueError("Incomplete trial")

        if not initialize and db.execute("SELECT digest FROM checkpoint").fetchall() != [(_trial_seal(warm, old),)]:
            raise ValueError("Trial ledger incomplete or modified")
        receipt, entry = _trial_transition(warm, old, marks, cutoff, now, switch)
        if entry is not None:
            db.execute("INSERT INTO days VALUES(?,?,?,?)", entry)
            db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?)", (_trial_seal(warm, old + [entry]),))
        return receipt

# Cloudflare paper trial. Only the offline packager can construct a seed.
# A single compare-and-swap updates both the private record and its pause state.
TRIAL_SCHEMA = """CREATE TABLE paper_trial (
    id INTEGER PRIMARY KEY CHECK (id=1),
    seed TEXT NOT NULL, ledger TEXT NOT NULL,
    paused INTEGER NOT NULL CHECK (paused IN (0,1))
)"""
TRIAL_IMPORT = "INSERT INTO paper_trial(id,seed,ledger,paused) VALUES(1,?,?,1)"
_TRIAL_READ = """SELECT json_array(seed,ledger) AS envelope
    FROM paper_trial WHERE id=1 AND paused=0"""
_TRIAL_WRITE = """UPDATE paper_trial SET ledger=?, paused=?
    WHERE id=1 AND seed=? AND ledger=? AND paused=0"""
_DAILY_URL = "https://crypto.nordl.dev/api/daily-prices"


class _TrialPause:
    """Replay losses without touching local files. Persist a stop with its receipt."""
    engaged = False

    def engage(self, reason):
        self.engaged = True

    def reason(self):
        return "Paper loss stop"


def _ledger_blob(warm, days):
    value = _compact([_trial_seal(warm, days), warm, days])
    # Cap work and storage. Stop for review instead of pruning any observations.
    if len(value) > 750_000 or len(days) > 400:
        raise ValueError("Paper ledger needs archival review")
    return value


def _open_ledger(seed, ledger):
    if not isinstance(ledger, str) or len(ledger) > 750_000:
        raise ValueError("Invalid paper ledger")
    digest, warm, days = json.loads(ledger, object_pairs_hook=_unique_trial_fields)
    if (not isinstance(warm, list) or len(warm) != 29
            or not isinstance(days, list) or not days or len(days) > 400
            or seed != _trial_seal(warm, days[:1]) or digest != _trial_seal(warm, days)
            or ledger != _ledger_blob(warm, days)):
        raise ValueError("Inconsistent ledger or original decision")
    first = json.loads(days[0][3], object_pairs_hook=_unique_trial_fields)
    if (first["fills"] or len(first["pending"]) != 1
            or first["pending"][0][:2] != ["ETH/USD", "buy"]
            or first["pending"][0][2] <= 0):
        raise ValueError("Expected the original pending ETH decision")
    return warm, days


def export_paper_seed(path):
    """Read-only export from TRADER6. No transfer, live binding or publication."""
    import sqlite3
    from contextlib import closing
    from datetime import date

    if path.is_symlink() or not path.is_file() or path.with_name("HALT").exists():
        raise ValueError("Need an existing, unpaused local trial")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        warm = list(db.execute("SELECT day, prices FROM warmup ORDER BY day"))
        days = list(db.execute("SELECT day, saved, prices, receipt FROM days ORDER BY day"))
        if db.execute("SELECT digest FROM checkpoint").fetchall() != [(_trial_seal(warm, days),)]:
            raise ValueError("Local checkpoint mismatch")
    seed = _trial_seal(warm, days[:1])
    ledger = _ledger_blob(warm, days)
    _open_ledger(seed, ledger)
    cutoff = date.fromisoformat(days[-1][0])
    receipt, _ = _trial_transition(warm, days, {}, cutoff,
                                   datetime.fromisoformat(days[-1][1]), _TrialPause())
    if receipt["halted"]:
        raise ValueError("Halted ledger cannot be seeded")
    return seed, ledger


async def _load_cloud_trial(db):
    envelope = await db.prepare(_TRIAL_READ).first("envelope")
    if not isinstance(envelope, str):
        raise ValueError("Paper ledger paused or missing")
    seed, ledger = json.loads(envelope)
    warm, days = _open_ledger(seed, ledger)
    if json.loads(days[-1][3], object_pairs_hook=_unique_trial_fields)["halted"]:
        raise ValueError("Cannot resume a halted paper trial")
    return seed, ledger, warm, days


class PaperGap(ValueError):
    """The next eligible decision window has already passed."""

    def __init__(self, missed):
        self.missed = missed
        super().__init__("Missed session " + missed.isoformat())


class TemporaryPaperSource(ValueError):
    """Only a read failed. There has been no attempt to write the ledger."""


async def read_paper_feed(fetch, url, limit, *, stock=False):
    import asyncio

    async def read():
        response = await fetch(url, redirect="error")
        if getattr(response, "redirected", False):
            raise ValueError("Redirect refused")
        # The private stock adapter uses 503 for policy and receipt refusals.
        temporary = (408, 502, 504) if stock else (408, 502, 503, 504)
        headers = getattr(response, "headers", None)
        if response.status in temporary and (headers is None or headers.get("Retry-After") is None):
            raise TemporaryPaperSource("Feed unavailable")
        if response.status != 200:
            raise ValueError("Feed unavailable")
        body = await response.text()
        if not isinstance(body, str) or len(body) > limit:
            raise ValueError("Invalid feed size")
        return body

    try:
        return await asyncio.wait_for(read(), timeout=15)
    except TimeoutError:
        raise TemporaryPaperSource("Read timed out") from None


async def _retry_time():
    import asyncio

    await asyncio.sleep(2)
    return datetime.now(timezone.utc)


async def _market_attempt(advance, db, now, fetch, session_day, *, audit=None):
    try:
        return await advance(db, now, fetch)
    except TemporaryPaperSource:
        again = await _retry_time()
        if (not _utc(again) or again < now or again.date() != now.date()
                or session_day(again) != session_day(now)):
            raise
        # Reload the ledger to honor intervening pauses and completed writes.
        if audit is not None:
            audit.update(retried=True, retryReason="temporary_source")
        return await advance(db, again, fetch)


async def advance_cloud_trial(db, now, fetch):
    """Only the fixed public daily snapshot is allowed. One commit per UTC day."""
    if not _utc(now):
        raise ValueError("Expected UTC clock")
    seed, ledger, warm, days = await _load_cloud_trial(db)
    from datetime import date, timedelta

    next_day = date.fromisoformat(days[-1][0]) + timedelta(days=1)
    if next_day < now.date() - timedelta(days=1):
        raise PaperGap(next_day)
    text = await read_paper_feed(fetch, _DAILY_URL, 8_000_000)
    doc = json.loads(text, object_pairs_hook=_unique_trial_fields)
    marks, window = _daily_closes(doc, now.date())
    receipt, entry = _trial_transition(warm, days, marks, window[-1], now, _TrialPause())
    if entry is None:
        if receipt["halted"]:
            raise ValueError("Paper loss stop")
        return "duplicate"
    updated = _ledger_blob(warm, days + [entry])
    write = db.prepare(_TRIAL_WRITE).bind(updated, int(receipt["halted"]), seed, ledger)
    # A retry may observe the first invocation's completed write. Accept it only
    # if that writer recorded identical marks and the same deterministic outcome.
    result = await write.run()
    if result.meta.changes == 1:
        return "halted" if receipt["halted"] else "recorded"
    other_seed, _, other_warm, other_days = await _load_cloud_trial(db)
    if (seed != other_seed or warm != other_warm or days != other_days[:-1]
            or entry[0] != other_days[-1][0] or entry[2] != other_days[-1][2]):
        raise ValueError("Conflicting paper write")
    saved = datetime.fromisoformat(other_days[-1][1])
    winner, _ = _trial_transition(other_warm, other_days, marks, window[-1], saved, _TrialPause())
    if winner["halted"]:
        raise ValueError("Paper loss stop")
    return "duplicate"


DAILY_JOURNAL_SCHEMA = """CREATE TABLE IF NOT EXISTS paper_daily_journal(
 book TEXT NOT NULL, kind TEXT NOT NULL, event_key TEXT NOT NULL,
 report TEXT NOT NULL CHECK(json_valid(report)), PRIMARY KEY(book,kind,event_key))"""


def _daily_rows(book, raw, checked_at):
    """Project verified paper facts only, never provider documents or proof histories."""
    from datetime import date, timedelta
    from .state import _crypto_book, _stock_book, _check
    from .strategies.crossover import _OSLO, _unique, _utc as stamp

    stocks = book == "stocks"
    if stocks:
        _check(isinstance(raw, str) and len(raw) <= 850000)
        data = json.loads(raw, object_pairs_hook=_unique)
        if data == {}:
            return
        last = stamp(data["state"]["decisionAt"])
        _check(last <= checked_at and _stock_book(raw, last)["status"] in
               ("warming", "active", "halted"))
        rows = data["log"]
        symbols = tuple(_OSLO)
    else:
        _check(book == "crypto")
        _crypto_book(raw, checked_at)  # includes sealed replay, even when paused
        _, encoded, _ = json.loads(raw)
        _, warm, days = json.loads(encoded)
        history = [json.loads(prices) for _, prices in warm]
        rows = [json.loads(day[3]) for day in days]
        symbols = tuple(s + "/USD" for s in _TRIAL.values())

    prior, equity, peak, costs = {}, 100000., 100000., 0.
    for index, row in enumerate(rows):
        day = row["session" if stocks else "day"]
        at = row["decisionAt" if stocks else "savedUTC"]
        if stocks:
            pending = row["pending"]
        else:
            history.append(json.loads(days[index][2]))
            history = history[-30:]
            pending = {s: dict(side=side, quantity=q, decisionAt=at)
                       for s, side, q in row["pending"]}
        orders, decisions, resolved = [], [], set()
        for fill in row["fills"]:
            s = fill["listingId" if stocks else "symbol"]
            order = prior[s]
            q = fill["quantity"]
            if stocks:
                slip = fill["slippage"]
                gross = slip * (1001 if fill["side"] == "buy" else 999)
                price = fill.get("price", gross / q)
                _check(type(price) in (float, int) and math.isclose(price * q, gross))
                source = "simulated" if "price" in fill else "derived_from_charges"
                traded = fill["tradeAt"]
            else:
                price = fill["price"]
                slip = abs(price - history[-1][s]) * q
                source = "simulated"
                traded = (date.fromisoformat(day) + timedelta(days=1)).isoformat() + "T00:00:00Z"
            costs += slip + fill["fee"]
            orders.append(dict(symbol=s, status="filled", side=fill["side"], quantity=q,
                               decisionAt=order["decisionAt"], price=price, priceSource=source,
                               tradeAt=traded, fee=fill["fee"], slippage=slip))
            resolved.add(s)
        for s, order in prior.items():
            if s in resolved:
                continue
            status = ("rejected" if not stocks and s in row["rejected"] else
                      "cancelled" if row["halted"] else "carried")
            _check(status != "carried" or (stocks and pending.get(s) == order))
            reason = {"rejected": "risk_gate", "cancelled": "loss_stop",
                      "carried": "awaiting_eligible_mark"}[status]
            orders.append(dict(symbol=s, status=status, side=order["side"],
                               quantity=order["quantity"], decisionAt=order["decisionAt"], reason=reason))

        for s in symbols:
            order = pending.get(s)
            new = bool(order and order["decisionAt"] == at)
            held = row["holdings"].get(s, 0)
            action = order["side"] if new else "hold"
            if row["halted"]:
                action, reason = "stopped", "loss_stop"
            elif stocks and not row["signals"]:
                action, reason = "waiting", "warmup"
            elif stocks:
                reason = row.get("reasons", {}).get(s)
                if reason is None:
                    reason = ("awaiting_eligible_mark" if order and not new else
                              "fast_above_flat" if action == "buy" else
                              "fast_below_held" if action == "sell" else "not_recorded")
                _check(reason in {"awaiting_eligible_mark", "fast_above_flat", "fast_below_held",
                                  "averages_equal", "already_held", "already_flat",
                                  "below_one_share", "not_recorded"})
            else:
                fast = sum(mark[s] for mark in history[-10:]) / 10
                slow = sum(mark[s] for mark in history) / 30
                reason = ("fast_above_flat" if action == "buy" else
                          "fast_below_held" if action == "sell" else
                          "averages_equal" if fast == slow else "already_held" if held else
                          "no_order_size" if fast > slow else "already_flat")
            decisions.append(dict(symbol=s, action=action, reason=reason, held=held,
                                  observations=row["readiness"][s] if stocks else 30))
            if new:
                orders.append(dict(symbol=s, status="pending", side=action,
                                   quantity=order["quantity"], decisionAt=at, reason=reason))
        value = row["equity"]
        peak = max(peak, value)
        basket = ((row["benchmark"] or {}).get("equity") if stocks else
                  row["basket"] if index else None)
        yield dict(session=day, decisionAt=at, mode="paper", strategy="sma_10_30",
                   currency="NOK" if stocks else "USD", basis=row["basis"] if stocks else "daily_close",
                   halted=row["halted"], decisions=decisions, orders=orders,
                   equity=value, cash=row["cash"], costs=costs, cashBenchmark=100000,
                   basket=basket, smallBasket=row["smallBasket"] if index and not stocks else None,
                   pnl=value-equity, netPnl=value-100000, returnPct=(value/100000-1)*100,
                   drawdownPct=(peak-value)*100/peak,
                   excessVsBasket=None if basket is None else value-basket)
        prior, equity = pending, value


async def _journal_daily(env, book, started, outcome):
    from .state import _OWNER_SQL
    db = env.STOCK_DB if book == "stocks" else env.TRIAL_DB
    checked = max(started, datetime.now(timezone.utc))
    attempt = dict(mode="paper", startedAt=started.isoformat(), checkedAt=checked.isoformat(),
                   book=book, **outcome)
    await db.prepare("""INSERT INTO paper_daily_journal(book,kind,event_key,report)
        VALUES(?,'attempt',?,?) ON CONFLICT(book,kind,event_key) DO NOTHING""").bind(
            book, started.isoformat(), _compact(attempt)).run()
    if book == "stocks" and (getattr(env, "STOCK_BASIS", None) != "official_close"
                             or getattr(env, "STOCK_GRANT", None) != "xosl-five-private-paper-v1"):
        return
    raw = await db.prepare(_OWNER_SQL[book]).first("envelope")
    known = await db.prepare("""SELECT json_group_array(event_key) AS envelope
        FROM paper_daily_journal WHERE book=? AND kind='session' """).bind(book).first("envelope")
    seen = set(json.loads(known))
    rows = list(_daily_rows(book, raw, checked))
    missing = []
    for row in rows:
        if row["session"] in seen:
            continue
        fresh = (row is rows[-1] and outcome["status"] in ("recorded", "halted")
                 and datetime.fromisoformat(row["decisionAt"]) >= started)
        missing.append(dict(row, book=book, capturedAt=checked.isoformat(),
                            origin="forward" if fresh else "recovered"))
    # Rebuild missing sessions from the original ledger without replaying trades.
    for i in range(0, len(missing), 10):
        await db.prepare("""INSERT INTO paper_daily_journal(book,kind,event_key,report)
            SELECT ?, 'session', json_extract(value,'$.session'), value
            FROM json_each(?) WHERE 1 ON CONFLICT(book,kind,event_key) DO NOTHING""").bind(
                book, _compact(missing[i:i+10])).run()


async def scheduled_paper(env, now, fetch):
    """No public handler. Each trial fails independently, without logging positions."""
    failed = []
    audit = {"crypto": dict(status="failed")}
    try:
        result = await _market_attempt(advance_cloud_trial, env.TRIAL_DB, now, fetch, datetime.date, audit=audit["crypto"])
        audit["crypto"]["status"] = result
        if result == "halted":
            failed.append("crypto")
    except PaperGap as gap:
        audit["crypto"].update(status="missed", missed=gap.missed.isoformat())
        failed.append("crypto missed " + gap.missed.isoformat())
    except TemporaryPaperSource:
        audit["crypto"]["status"] = "source_unavailable"
        failed.append("crypto")
    except Exception:
        failed.append("crypto")
    if getattr(env, "STOCK_ENABLED", None) == "1":
        audit["stocks"] = dict(status="failed")
        try:
            from .strategies.crossover import advance_stock_trial, _oslo_day
            source = getattr(env, "STOCK_SOURCE", None)
            stock_fetch = getattr(source, "fetch", None)
            if stock_fetch is None:
                raise ValueError("Stock service unavailable")
            basis = getattr(env, "STOCK_BASIS", None)
            if basis == "official_close":
                if getattr(env, "STOCK_GRANT", None) != "xosl-five-private-paper-v1":
                    raise ValueError("Missing private close grant")
                result = await advance_stock_trial(env.STOCK_DB, now, stock_fetch, official=True)
            elif basis is None:
                result = await _market_attempt(advance_stock_trial, env.STOCK_DB, now, stock_fetch, _oslo_day, audit=audit["stocks"])
            else:
                raise ValueError("Unknown stock basis")
            audit["stocks"]["status"] = result
            if result == "halted":
                failed.append("stocks")
        except PaperGap as gap:
            audit["stocks"].update(status="missed", missed=gap.missed.isoformat())
            failed.append("stocks missed " + gap.missed.isoformat())
        except TemporaryPaperSource:
            audit["stocks"]["status"] = "source_unavailable"
            failed.append("stocks")
        except Exception:
            failed.append("stocks")
    if getattr(env, "PAPER_RESEARCH", None) == "1":
        journal_failed = False
        for book, outcome in audit.items():
            try:
                await _journal_daily(env, book, now, outcome)
            except Exception:
                journal_failed = True
        if journal_failed:
            failed.append("private daily journal incomplete")
    if failed:
        raise RuntimeError("Paper trial needs review: " + ", ".join(failed)) from None


def score_volume_shadow(plan, reference, shadow):
    """Score an additional research rule only against an identical USD sample."""
    evaluate_holdout(plan, reference)
    evaluate_holdout(plan, shadow)
    _session_check(plan, reference, "USD")
    decision = plan.training_end
    for control, row in zip(reference, shadow, strict=True):
        if (control.decision_at != decision or row.decision_at != decision
                or row.at != control.at or row.marks != control.marks):
            raise ValueError("mismatched_sample")
        decision = control.at
    return dict(base=_compare_case(plan, shadow, "USD", False),
                stress=_compare_case(plan, shadow, "USD", True))
