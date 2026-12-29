"""What a strategy is, and what it is allowed to see.

A strategy is a pure-ish function: given prices, positions and cash, return a
list of OrderIntents. It does not place orders, it does not know which venue
is real, and it cannot see a credential. Everything it returns still has to
survive the risk gate, so a strategy bug costs at most one capped order.

Keeping it this narrow is deliberate. The moment a strategy can call a venue
directly there are two paths to a live order, and only one of them has the
caps on it.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

from .adapters.base import Position
from .risk import OrderIntent


@dataclass(frozen=True)
class Context:
    """Everything a strategy gets to look at on one tick."""

    now: datetime
    prices: dict[str, float]
    positions: dict[str, Position]
    cash: float
    venue: str
    history: "PriceHistory"

    def held(self, symbol: str) -> float:
        position = self.positions.get(symbol)
        return position.quantity if position else 0.0


class PriceHistory:
    """A bounded ring of recent prices per symbol.

    Bounded on purpose: a long-running process that accumulates every tick
    forever eventually dies of memory, and no indicator here needs more than
    the last few hundred points. Old points fall off silently.
    """

    def __init__(self, maxlen: int = 500) -> None:
        self.maxlen = maxlen
        self._series: dict[str, deque[float]] = {}

    def record(self, symbol: str, price: float) -> None:
        if price <= 0:
            # A dead feed reporting zero would drag every average down and
            # look like a crash. Drop it rather than poison the series.
            return
        series = self._series.setdefault(symbol, deque(maxlen=self.maxlen))
        series.append(float(price))

    def series(self, symbol: str) -> list[float]:
        return list(self._series.get(symbol, ()))

    def mean(self, symbol: str, window: int) -> float | None:
        """Mean of the last `window` points, or None if there are not enough.

        None rather than a partial average: an indicator computed over three
        points when it wants thirty is not a weaker signal, it is a different
        and meaningless one.
        """
        if window <= 0:
            raise ValueError("window must be positive")
        series = self._series.get(symbol)
        if series is None or len(series) < window:
            return None
        recent = list(series)[-window:]
        return sum(recent) / window

    def __len__(self) -> int:
        return len(self._series)

    # -- persistence ---------------------------------------------------------
    #
    # History has to outlive the process. The desk's technical seat is told to
    # stay silent below ~20 observations, and at a five minute tick that is
    # over an hour of collecting. Without this, every deploy or restart blinds
    # it for the rest of the morning - and restarts are the one thing that is
    # certain to happen.

    def to_dict(self) -> dict:
        return {symbol: list(series) for symbol, series in self._series.items()}

    def save(self, path) -> None:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename, so a crash mid-write leaves the previous file
        # intact rather than a truncated one that fails to parse on boot.
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path, maxlen: int = 500) -> "PriceHistory":
        from pathlib import Path

        history = cls(maxlen=maxlen)
        path = Path(path)
        if not path.exists():
            return history
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            # A corrupt history file must not stop the engine starting. An
            # empty history costs an hour of silence; a crash loop costs more.
            return history
        for symbol, series in (stored or {}).items():
            for price in series:
                try:
                    history.record(symbol, float(price))
                except (TypeError, ValueError):
                    continue
        return history


@runtime_checkable
class Strategy(Protocol):
    name: str

    def decide(self, context: Context) -> list[OrderIntent]:
        """Return the orders this strategy wants placed on this tick.

        An empty list is the normal, expected answer most of the time. A
        strategy that always wants to trade is usually a strategy that has
        confused activity with edge.
        """


def _research_utc(value):
    from datetime import timedelta

    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected a timestamp")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("Expected UTC")
    return stamp


def _research_public(record):
    # Mirror Stockwatch's independent review flags. No positive identity tag
    # can override a separate restriction in the source document or row.
    blocked = ("reviewRequired requiresReview reviewOnly candidate private privateOnly restricted "
               "pendingReview needsReview blocked privateLead pending unverified reviewCandidate "
               "requiresApproval rejected duplicate routine").split()
    return (isinstance(record, dict)
            and all(record.get(k, False) is False for k in blocked)
            and not record.get("duplicateOf")
            and all(record.get(k, True) is True for k in ("public", "publishable", "approved", "reviewed"))
            and record.get("visibility", "public") == "public"
            and (record.get("review", True) is True or record.get("review") in ("approved", "verified", "reviewed"))
            and all(record.get(k, "public") in ("approved", "verified", "reviewed", "public", "published")
                    for k in ("status", "reviewStatus", "publicationStatus", "reviewState")))


def _research_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Ambiguous evidence")
    return fields


def _issuer_counts(directory, feed, sources, captured, cutoff, signals):
    import hashlib
    import re
    from datetime import timedelta
    from urllib.parse import urlsplit

    seen = _research_utc(captured)
    start = cutoff.date() - timedelta(days=6)
    if (seen > cutoff or seen.date() != cutoff.date()
            or not _research_public(feed) or not _research_public(directory)
            or feed["schema"] != 1 or feed["truncated"] is not False
            or not isinstance(feed["items"], list) or feed["eligible"] != len(feed["items"])
            or feed["throughDate"] != cutoff.date().isoformat() or feed["fromDate"] != start.isoformat()
            or type(feed["generation"]) is not int or type(directory["generation"]) is not int
            or feed["generation"] != directory["generation"]
            or not re.fullmatch("[0-9a-f]{64}", feed["payloadHash"])
            or feed["payloadHash"] != directory["payloadHash"]):
        return {}

    issuers, companies = {}, set()
    for company in directory["companies"]:
        key, listings = company["id"], company["listingIds"]
        if (not isinstance(key, str) or not key or key in companies or not isinstance(listings, list)
                or company["kind"] not in ("listed", "unlisted")
                or (company["kind"] == "listed") != bool(listings)
                or (listings and (key not in listings or key.startswith("unlisted:")))):
            return {}
        companies.add(key)
        for listing in listings:
            if not isinstance(listing, str) or not listing or listing in issuers:
                return {}
            issuers[listing] = key if _research_public(company) else None

    counts, documents, ids = {}, {}, set()
    for entry in feed["items"]:
        uid = entry["id"]
        if uid in ids:
            return {}
        ids.add(uid)
        if entry["kind"] != "issuer_disclosure" or not _research_public(entry):
            continue
        rel, idx = entry["file"], entry["row"]
        if not re.fullmatch(r"news-(store|universe)/[0-9]{4}-[0-9]{2}\.json", rel):
            continue
        if rel not in documents:
            meta, raw = feed["inputs"][rel], sources.get(rel)
            if (meta["status"] != "available" or not isinstance(raw, bytes)
                    or not _research_public({k: v for k, v in meta.items() if k != "status"})
                    or hashlib.sha256(raw).hexdigest() != meta["sha256"]):
                continue
            doc = json.loads(raw, object_pairs_hook=_research_fields)
            if not _research_public(doc) or not isinstance(doc["items"], list):
                continue
            documents[rel] = doc["items"]
        rows = documents[rel]
        if type(idx) is not int or not 0 <= idx < len(rows):
            continue
        row = rows[idx]
        if (not _research_public(row) or row.get("identityTier") != "issuer_verified"
                or row.get("type") != "disclosure"):
            continue
        listing = row["ticker"]
        issuer = issuers.get(listing)
        if not issuer or listing not in signals or issuer != entry["companyId"]:
            continue
        published = _research_utc(entry["published"])
        if (published != _research_utc(row["published"]) or published > seen
                or published.date() < start):
            continue
        link = urlsplit(row["url"])
        if link.scheme != "https" or not link.hostname or link.netloc.lower() != link.hostname:
            continue
        canonical = link._replace(netloc=link.hostname, fragment="").geturl()
        key = json.dumps((issuer, canonical), separators=(",", ":")).encode()
        if hashlib.sha256(key).hexdigest()[:32] == uid:
            counts[listing] = counts.get(listing, 0) + 1
    return counts


def compare_issuer_evidence(control, directory, feed, sources, captured_at):
    """Offline paired entry filter. Never generates orders or predicts direction.

    Provide a trusted Stockwatch directory and immutable public snapshot, original
    source bytes by file and the UTC time the complete snapshot first arrived.
    Never substitute publication time for capture time. Missing evidence leaves
    entries unpaired. This comparison does not simulate a second portfolio.
    """
    if not isinstance(control, dict) or control.get("mode") != "paper":
        raise ValueError("Expected paper control")
    cutoff = _research_utc(control.get("decisionAt"))
    signals = control.get("signals")
    if not isinstance(signals, dict) or any(
            not isinstance(k, str) or not k.strip() or v not in ("buy", "sell", "hold")
            for k, v in signals.items()):
        raise ValueError("Invalid control signals")
    try:
        counts = _issuer_counts(directory, feed, sources, captured_at, cutoff, signals)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        counts = {}
    result = []
    for key, signal in sorted(signals.items()):
        events = counts.get(key, 0)
        if signal == "buy":
            action = "include" if events else "insufficient_evidence"
        else:
            action = "keep_exit" if signal == "sell" else "hold"
        result.append(dict(listingId=key, priceOnly=signal, research=action, events=events))
    return dict(mode="research_only", decisionAt=cutoff.isoformat(), comparison=result)


# Fixed, offline controls. There is deliberately no venue, persistence,
# provider, tuning parameter or call from the scheduled trading path.
_PAPER_RULES = ("sma_10_30", "momentum_20", "breakout_20_10")


def _contest_dates(plan, rows, currency):
    """Check the already authorized marks before calculating any results."""
    from datetime import timedelta
    from .benchmark import Mark, _finite, _utc, _TRIAL
    from .strategies.crossover import _CLOSED, _OSLO, _oslo_time

    crypto = {s+"/USD" for s in _TRIAL.values()}
    if (not isinstance(plan.symbols, tuple) or not plan.symbols
            or not all(isinstance(s, str) for s in plan.symbols)
            or len(set(plan.symbols)) != len(plan.symbols)
            or not ((currency == "USD" and set(plan.symbols) <= crypto)
                    or (currency == "NOK" and set(plan.symbols) == set(_OSLO)))):
        raise ValueError("invalid_universe")
    previous, last_ready = None, None
    for i, marks in enumerate(rows):
        if (not isinstance(marks, tuple) or not all(isinstance(m, Mark) for m in marks)
                or tuple(m.symbol for m in marks) != plan.symbols):
            raise ValueError("incomplete_mark_set")
        day = None
        for j, m in enumerate(marks):
            if (not _finite(m.price) or not 0 < m.price < 1e15
                    or not _utc(m.observed) or not _utc(m.available)
                    or m.observed > m.available
                    or (m.available - m.observed).total_seconds() > plan.max_age_seconds
                    or (last_ready and m.observed <= last_ready)):
                raise ValueError("invalid_mark")
            if currency == "USD":
                clock = m.observed
                if any((clock.hour, clock.minute, clock.second, clock.microsecond)):
                    raise ValueError("unfinished_close")
            else:
                clock = _oslo_time(m.observed)
                if (not "2026-12-01" <= str(clock.date()) <= "2027-01-31"
                        or clock.weekday() >= 5 or str(clock.date()) in _CLOSED
                        or not (9, 0, 0, 0) <= (clock.hour, clock.minute,
                                                clock.second, clock.microsecond) <= (16, 30, 0, 0)
                        or (i and abs(m.price - rows[i-1][j].price) >= rows[i-1][j].price*.25)):
                    raise ValueError("unverified_oslo_mark")
            if day and day != clock.date():
                raise ValueError("mixed_sessions")
            day = clock.date()
        if previous:
            expected = previous + timedelta(days=1)
            while currency == "NOK" and (expected.weekday() >= 5 or str(expected) in _CLOSED):
                expected += timedelta(days=1)
            if day != expected:
                raise ValueError("nonconsecutive_session")
        previous = day
        last_ready = max(m.available for m in marks)
        if i < 30 and last_ready > plan.training_end:
            raise ValueError("future_warmup")
        if i == 29 and any((plan.training_end-m.observed).total_seconds() > plan.max_age_seconds
                           for m in marks):
            raise ValueError("stale_warmup")


def _contest_target(rule, series, owned, cash, whole):
    latest = series[-1]
    if rule == "sma_10_30":
        fast, slow = sum(series[-10:])/10, sum(series)/30
        enter, leave = fast > slow, fast < slow
    elif rule == "momentum_20":
        enter, leave = latest > series[-21], latest < series[-21]
    else:
        enter, leave = latest > max(series[-21:-1]), latest < min(series[-11:-1])
    if owned:
        return 0 if leave else owned
    size = .02 * cash / latest if enter else 0
    if size == float("inf"):
        raise ValueError("invalid_size")
    return int(size) if whole else round(size, 8)


def simulate_contenders(plan, warmup, marks, *, currency):
    return _simulate_rules(plan, warmup, marks, currency=currency)


def _simulate_rules(plan, warmup, marks, *, currency, confirmations=None):
    """Reproduce three fixed long-only rules using the same offline inputs.

    Provide 30 complete warm-up tuples of Mark followed by one tuple per
    predeclared Holdout date. USD timestamps denote the midnight immediately
    after the price day. NOK uses the reviewed Oslo calendar and whole shares.
    Each order is sized at the decision, before seeing its execution price.
    The evaluator's linear costs apply to each side, including entries.
    Return the three ledgers together or refuse the entire comparison.
    """
    from .benchmark import Holdout, EvaluationStep, _finite, _utc, evaluate_holdout

    if (not isinstance(plan, Holdout) or not _utc(plan.training_end)
            or not isinstance(plan.dates, tuple) or not 2 <= len(plan.dates) <= 5000
            or not all(_utc(at) for at in plan.dates)
            or not isinstance(warmup, tuple) or len(warmup) != 30
            or not isinstance(marks, tuple) or len(marks) != len(plan.dates)):
        raise ValueError("invalid_window")
    if (not all(_finite(v) and v >= 0 for v in (plan.fee_bps, plan.spread_bps,
                plan.slippage_bps, plan.operating_cost_per_step, plan.capital, plan.max_age_seconds))
            or plan.capital <= 0):
        raise ValueError("invalid_terms")
    _contest_dates(plan, warmup + marks, currency)
    rate = (plan.fee_bps + plan.spread_bps/2 + plan.slippage_bps) / 10000
    results = {}
    from datetime import timedelta
    for rule in (_PAPER_RULES if confirmations is None else ("sma_10_30",)):
        history = [deque((m.price for m in series), maxlen=30) for series in zip(*warmup)]
        decision, cash = plan.training_end, plan.capital
        units = (0,) * len(plan.symbols)
        steps = []
        for at, batch in zip(plan.dates, marks):
            target = tuple(_contest_target(rule, tuple(series), held, cash, currency == "NOK")
                           for series, held in zip(history, units))
            if confirmations is not None:
                # The signal was known at the preceding decision, never at fill time.
                source = steps[-1].marks if steps else warmup[-1]
                key = str(source[0].observed.date() - timedelta(days=1))
                flags = confirmations.get(key)
                if (currency != "USD" or decision.date() != source[0].observed.date()
                        or type(flags) is not dict or set(flags) != set(plan.symbols)
                        or any(type(v) is not bool for v in flags.values())):
                    raise ValueError("Incomplete volume evidence")
                target = tuple(q if held or flags[s] else 0
                               for q, held, s in zip(target, units, plan.symbols))
            changes = [(qty-old)*m.price for qty, old, m in zip(target, units, batch)]
            cash -= sum(changes) + sum(map(abs, changes))*rate + plan.operating_cost_per_step
            equity = cash + sum(qty*m.price for qty, m in zip(target, batch))
            if not _finite(cash) or not _finite(equity) or cash < 0:
                raise ValueError("infeasible_fill")
            steps.append(EvaluationStep(at, batch, decision,
                                        "hold" if target == units else "rebalance",
                                        target, cash, equity, True))
            decision, units = at, target
            for series, m in zip(history, batch):
                series.append(m.price)
        results[rule] = tuple(steps)
        evaluate_holdout(plan, results[rule])
    return results


def _comparison_status(status="unavailable"):
    return dict(status=status, sessions=0, insufficient_history=True, rules={})


def _research_comparison(timely, symbols, now, *, ledger=None, rows=()):
    from .benchmark import Holdout, evaluate_contenders

    if len(timely) < 32:
        return _comparison_status("insufficient")
    # The ledger has exactly 29 seed observations. After a gap, accumulate
    # another full 30-mark warm-up before evaluating any new decision.
    warm = tuple(batch for _, batch in timely[:30])
    dates, marks = zip(*timely[30:])
    plan = Holdout(symbols, timely[29][0], dates, 100000, 2*86400, 10, 0, 10, 100, 10000)
    runs = simulate_contenders(plan, warm, marks, currency="USD")
    report = evaluate_contenders(plan, runs, currency="USD", as_of=now)
    rules = {}
    def summary(result):
        base = result["base"]
        score = base["strategy"]
        return dict(net_pct=score["return_pct"],
                           stress_pct=result["stress"]["strategy"]["return_pct"],
                           drawdown_pct=score["max_drawdown_pct"],
                           turnover_pct=score["turnover_pct"],
                           passive_pct=base["small_basket"]["return_pct"],
                           round_trips=base["concentration"]["round_trips"])
    rules = {name: summary(item) for name, item in report["strategies"].items()}
    experiment = dict(status="unavailable")
    try:
        from .adapters.quotes import volume_confirmations
        from .benchmark import score_volume_shadow
        flags = volume_confirmations(ledger, rows, now)
        if type(flags) is not dict:
            raise ValueError('Missing volume comparison')
        shadow = _simulate_rules(plan, warm, marks, currency="USD",
                                 confirmations=flags)["sma_10_30"]
        metrics = summary(score_volume_shadow(plan, runs["sma_10_30"], shadow))
        json.dumps(metrics, allow_nan=False)
        experiment = dict(status="ready", **metrics)
    except (ImportError, KeyError, TypeError, ValueError, ArithmeticError):
        # Research evidence is optional. Keep the independently scored controls.
        pass
    return dict(status="ready", sessions=len(marks), volume_shadow=experiment,
                insufficient_history=report["insufficient_history"], rules=rules)


def _crypto_diagnostics(envelope, rows, now):
    from .state import _crypto_book

    result = dict(status="waiting", session=None, dataStatus="unavailable",
                  readyDays=0, timelyDays=0, trends=None, comparison=_comparison_status())
    if envelope is None:
        return result
    try:
        book = _crypto_book(envelope, now)
    except Exception:
        return dict(result, status="invalid")
    result.update(status=book["status"], session=book.get("session"))
    if book["status"] != "active":
        return result
    try:
        from .adapters.quotes import committed_crypto_inputs
        ledger = json.loads(envelope)[1]
        trends, count, timely, symbols = committed_crypto_inputs(ledger, rows, now)
        json.dumps(trends, allow_nan=False)
    except Exception:
        return dict(result, dataStatus="invalid")
    result.update(readyDays=count, timelyDays=len(timely), trends=trends,
                  dataStatus="ready" if count >= 30 else "incomplete" if rows else "unavailable")
    try:
        comparison = _research_comparison(timely, symbols, now, ledger=ledger, rows=rows)
        json.dumps(comparison, allow_nan=False)
        result["comparison"] = comparison
    except Exception:
        result["comparison"] = _comparison_status("invalid")
    return result


def _stock_diagnostics(envelope, snapshot, now):
    from .state import _stock_book

    # Oslo stores observation fingerprints and account receipts, not raw
    # price history. Never reconstruct contender marks from holdings or fees.
    result = dict(status="inactive", session=None, comparison=_comparison_status(),
                  disclosures=dict(status="unavailable", matched=None, events=None))
    if envelope is None:
        return result
    try:
        book = _stock_book(envelope, now)
    except Exception:
        return dict(result, status="invalid")
    result.update(status=book["status"], session=book.get("session"))
    if book["status"] == "active" and snapshot is not None:
        try:
            from .desk.research import committed_issuer_counts
            control = json.loads(envelope)["log"][-1]
            result["disclosures"] = committed_issuer_counts(control, snapshot)
        except Exception:
            # A missing or mismatched receipt says nothing about issuer activity.
            pass
    return result


def private_research_pass(*, as_of, crypto_rows, crypto_envelope=None,
                          stock_envelope=None, issuer_snapshot=None):
    """Read-only diagnostics of previously committed paper sessions.

    Pass the archived Alchemy rows and the two owner SQL result strings.
    Issuer evidence must be pinned independently against the stock log tail.
    Rule comparisons are offline, with additive costs and reset positions.
    A timely input alone cannot establish an unseen performance record.
    Nothing here can change the strategy or place a trade.
    """
    from .benchmark import _utc
    if not _utc(as_of):
        raise ValueError("Expected an explicit UTC cutoff")
    return dict(mode="research_only", asOf=as_of.isoformat(),
                crypto=_crypto_diagnostics(crypto_envelope, crypto_rows, as_of),
                stocks=_stock_diagnostics(stock_envelope, issuer_snapshot, as_of))


def _intraday_time(value):
    import re
    from datetime import timezone

    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value
    ):
        raise ValueError("Expected UTC timestamp")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


class _IntradayReplay:
    """One private trial. Quote processing and decision intervals are independent."""

    def __init__(self, interval):
        from .adapters.paper import IntradayAccount

        self.account = IntradayAccount()
        self.interval = interval
        self.rule = "momentum_20" if interval == 60 else "sma_10_30"
        self.history = {s: deque(maxlen=30) for s in self.account.symbols}
        self.observed = {}
        self.raw_prices = {}
        self.requests = {}
        self.pending = {}
        self.outcomes = []
        self.now = None

    def finish(self, symbol, status, **details):
        order = self.pending.pop(symbol)
        self.outcomes.append(dict(order, status=status, resolved_at=self.now.isoformat(), **details))

    def submit(self, key, symbol, side, quantity):
        from datetime import timedelta

        if self.account.engaged or symbol in self.pending:
            raise ValueError("Halted or already pending")
        self.pending[symbol] = dict(id=key, symbol=symbol, side=side, quantity=quantity,
                                    decision_at=self.now.isoformat(),
                                    expires_at=(self.now + timedelta(minutes=5)).isoformat())

    def decide(self, symbol, observed, prior):
        # The first new observation confirms that the preceding interval ended.
        # Only the last observation from that completed interval enters the rule.
        from datetime import timedelta

        old = self.observed.get(symbol)
        if old is None:
            return
        start = observed.replace(minute=observed.minute // self.interval * self.interval,
                                 second=0, microsecond=0)
        if old >= start:
            return
        history = self.history[symbol]
        if start - old > timedelta(seconds=120) or self.now - start > timedelta(seconds=120):
            history.clear()
            return
        history.append(prior)
        if len(history) < (21 if self.interval == 60 else 30) or symbol in self.pending:
            return
        venue = self.account.venue
        position = venue.positions().get(symbol)
        held = position.quantity if position else 0
        target = _contest_target(self.rule, tuple(history), held, venue.cash(), False)
        if target != held:
            key = f"{self.rule}:{symbol}:{start.isoformat()}"
            self.submit(key, symbol, "buy" if target > held else "sell", abs(target - held))

    def quote(self, row):
        import re
        from datetime import timedelta
        from decimal import Decimal
        from .risk import RiskRejection

        if (type(row) is not dict or set(row) != {"source", "symbol", "price", "observed_at", "received_at"}
                or row["source"] != "alchemy" or row["symbol"] not in self.account.symbols
                or not isinstance(row["price"], str)
                or not re.fullmatch(r"(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,18})?", row["price"])):
            raise ValueError("Invalid crypto observation")
        symbol, price = row["symbol"], float(row["price"])
        observed = _intraday_time(row["observed_at"])
        received = _intraday_time(row["received_at"])
        ttl = timedelta(seconds=120)
        if price <= 0 or not (self.now - ttl <= observed <= received <= self.now):
            raise ValueError("Stale or invalid observation")
        account = self.account
        prior = account.prices.get(symbol)
        if symbol in self.observed and observed <= self.observed[symbol]:
            if observed == self.observed[symbol] and Decimal(row["price"]) == self.raw_prices[symbol]:
                return
            raise ValueError("Revised or out-of-order observation")
        self.raw_prices[symbol] = Decimal(row["price"])
        account.prices[symbol] = price
        account.mark()
        order = self.pending.get(symbol)
        if order and not account.engaged and observed > _intraday_time(order["decision_at"]):
            # Missing marks on other holdings must never make the book look safer.
            if all(s == symbol or self.now - self.observed[s] <= ttl for s in account.venue.positions()):
                try:
                    fill = account.execute(order, self.now)
                except RiskRejection as exc:
                    self.finish(symbol, "rejected", reason=str(exc))
                else:
                    self.finish(symbol, "filled", observed_at=observed.isoformat(), **fill)
        if account.engaged:
            for s in tuple(self.pending):
                self.finish(s, "halted", reason=account.halt)
        else:
            self.decide(symbol, observed, prior)
        self.observed[symbol] = observed

    def apply(self, event):
        import math
        import re

        fields = {"clock": set(), "cancel": {"id"}, "quote": {"quote"},
                  "order": {"id", "symbol", "side", "quantity"}}
        kind = event.get("type") if type(event) is dict else None
        if not isinstance(kind, str) or kind not in fields or set(event) != fields[kind] | {"type", "at"}:
            raise ValueError("Invalid replay event")
        now = _intraday_time(event["at"])
        if self.now and now < self.now:
            raise ValueError("Replay time moved backwards")
        self.now = now
        for symbol, order in tuple(self.pending.items()):
            if now >= _intraday_time(order["expires_at"]):
                self.finish(symbol, "expired")
        if kind == "quote":
            self.quote(event["quote"])
        elif kind == "order":
            key, symbol, side, qty = (event[k] for k in ("id", "symbol", "side", "quantity"))
            if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
                    or symbol not in self.account.symbols or side not in ("buy", "sell")
                    or type(qty) not in (float, int) or not 0 < qty <= 1e12 or not math.isfinite(qty)):
                raise ValueError("Invalid paper order")
            if key in self.requests:
                if self.requests[key] != event:
                    raise ValueError("Conflicting paper order")
                return
            self.submit(key, symbol, side, qty)
            self.requests[key] = event.copy()
        elif kind == "cancel":
            for symbol, order in tuple(self.pending.items()):
                if order["id"] == event["id"]:
                    self.finish(symbol, "cancelled")
                    return
            raise ValueError("Unknown pending order")


def replay_intraday(interval_minutes, events):
    """Replay a complete chronological private input log into a new paper book.

    UTC event timestamps are processing times. No IO, shared
    balance, scheduling, or order route. Replaying the same log on restart gives
    identical results. Keep the original inputs to resume, never a summary.
    """
    if type(interval_minutes) is not int or interval_minutes not in (15, 60):
        raise ValueError("Expected a 15 or 60 minute decision interval")
    book = _IntradayReplay(interval_minutes)
    for event in events:
        book.apply(event)
    account = book.account
    stale = [s for s in book.observed if (book.now - book.observed[s]).total_seconds() > 120]
    return dict(mode="paper", stale_marks=stale, currency="USD", interval_minutes=interval_minutes,
                rule=book.rule, cash=account.venue.cash(), equity=account.venue.equity(),
                holdings={s: p.quantity for s, p in account.venue.positions().items()},
                pending=list(book.pending.values()), outcomes=book.outcomes,
                readiness={s: len(history) for s, history in book.history.items()},
                halted=account.engaged, reason=account.halt)
