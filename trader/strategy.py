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
        self.decisions = None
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

        def record(reason, action="skip", **details):
            if self.decisions is not None:
                self.decisions.append(dict(symbol=symbol, bar_end=start.isoformat(),
                                           decision_at=self.now.isoformat(), action=action,
                                           reason=reason, **details))

        if self.account.engaged:
            record("halted")
            return
        if start - old > timedelta(seconds=120) or self.now - start > timedelta(seconds=120):
            history.clear()
            record("gap-reset")
            return
        history.append(prior)
        if len(history) < (21 if self.interval == 60 else 30) or symbol in self.pending:
            record("pending" if symbol in self.pending else "warmup")
            return
        venue = self.account.venue
        position = venue.positions().get(symbol)
        held = position.quantity if position else 0
        target = _contest_target(self.rule, tuple(history), held, venue.cash(), False)
        if target != held:
            key = f"{self.rule}:{symbol}:{start.isoformat()}"
            self.submit(key, symbol, "buy" if target > held else "sell", abs(target - held))
        if self.decisions is not None:
            window = tuple(history)
            left, right = ((window[-1], window[-21]) if self.interval == 60 else
                           (sum(window[-10:]) / 10, sum(window) / 30))
            order = self.pending.get(symbol)
            record("above" if left > right else "below" if left < right else "equal",
                   order["side"] if order else "hold" if held else "flat",
                   held=held, target=target, order_id=order["id"] if order else None)

    def quote(self, row):
        import re
        from datetime import timedelta
        from decimal import Decimal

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
        self.settle(symbol, observed, prior, batch=False)

    def settle(self, symbol, observed, prior, *, batch):
        from datetime import timedelta
        from .risk import RiskRejection

        account = self.account
        order = self.pending.get(symbol)
        if order and not account.engaged and observed > _intraday_time(order["decision_at"]):
            # Missing marks on other holdings must never make the book look safer.
            if batch or all(s == symbol or self.now - self.observed[s] <= timedelta(seconds=120)
                            for s in account.venue.positions()):
                try:
                    fill = account.execute(order, self.now)
                except RiskRejection as exc:
                    self.finish(symbol, "rejected", reason=str(exc))
                else:
                    self.finish(symbol, "filled", observed_at=observed.isoformat(), **fill)
        if account.engaged:
            for s in tuple(self.pending):
                self.finish(s, "halted", reason=account.halt)
        if not account.engaged or self.decisions is not None:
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


# Private paper checkpoints are intentionally independent of the daily ledger.
# The checksum detects accidental changes. Access control belongs to the caller.
def _checkpoint_digest(value):
    import hashlib

    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > 120_000:
        raise ValueError("Oversized intraday checkpoint")
    return hashlib.sha256(data).hexdigest()


def _valid_tick(condition):
    if not condition:
        raise ValueError("Invalid intraday checkpoint or observation")


def _tick_number(value, low=0, high=1e18):
    _valid_tick(type(value) in (int, float) and low <= value <= high)
    return value


def _check_auto_order(order, book, *, resolved):
    from datetime import timedelta

    symbol = order["symbol"]
    keys = {"id", "symbol", "quantity", "side", "decision_at", "expires_at"}
    start = _intraday_time(order["decision_at"])
    end = _intraday_time(order["expires_at"])
    bar = start.replace(minute=start.minute // book.interval * book.interval, second=0, microsecond=0)
    _valid_tick(symbol in book.account.symbols and order["side"] in ("buy", "sell")
                and order["id"] == f"{book.rule}:{symbol}:{bar.isoformat()}"
                and _tick_number(order["quantity"]) > 0 and start <= book.now
                and end == start + timedelta(minutes=5))
    if resolved:
        keys.update(("status", "resolved_at"))
        at = _intraday_time(order["resolved_at"])
        status = order["status"]
        _valid_tick(start <= at <= book.now and (at >= end) == (status == "expired"))
        if status == "filled":
            keys.update(("observed_at", "price", "fee", "slippage"))
            observed = _intraday_time(order["observed_at"])
            _valid_tick(start < observed <= at and at - observed <= timedelta(seconds=120))
            for key in ("price", "fee", "slippage"):
                _valid_tick(_tick_number(order[key]) > 0)
        elif status in ("halted", "rejected"):
            keys.add("reason")
            _valid_tick(order["reason"] == ("Risk limit" if status == "rejected" else book.account.halt))
        else:
            _valid_tick(status == "expired")
    else:
        held = book.account.venue.positions().get(symbol)
        _valid_tick(not book.account.engaged and book.now < end and
                    len(book.history[symbol]) >= (21 if book.interval == 60 else 30) and
                    ((order["side"] == "buy" and not held) or
                     (order["side"] == "sell" and held and held.quantity == order["quantity"])))
    _valid_tick(set(order) == keys)


def _freeze_book(book):
    account = book.account
    venue, risk = account.venue, account.guard.state
    return dict(history={s: list(history) for s, history in book.history.items()},
                averages={s: p.average_price for s, p in venue.positions().items()},
                realised=venue.realised_pnl, peak=account.peak,
                daily=dict(notional=risk.notional_traded, orders=risk.orders, pnl=risk.realised_pnl))


def _book_report(book, prior):
    account = book.account
    venue = account.venue
    filled = [o for o in book.outcomes if o["status"] == "filled"]
    for order in book.outcomes:
        if order["status"] == "rejected":
            order["reason"] = "Risk limit"
        elif order["status"] == "halted":
            order["reason"] = account.halt
    return dict(interval_minutes=book.interval, rule=book.rule,
                cash=venue.cash(), equity=venue.equity(),
                holdings={s: p.quantity for s, p in venue.positions().items()},
                pending=list(book.pending.values()), outcomes=(prior.get("outcomes", []) + book.outcomes)[-20:],
                readiness={s: len(history) for s, history in book.history.items()},
                halted=account.engaged, reason=account.halt,
                total_fills=prior.get("total_fills", 0) + len(filled),
                total_fees=prior.get("total_fees", 0) + sum(o["fee"] for o in filled),
                total_slippage=prior.get("total_slippage", 0) + sum(o["slippage"] for o in filled))


def _resume_book(interval, saved, report, now, marks):
    import math
    from .risk import DayState

    book = _IntradayReplay(interval)
    account = book.account
    venue = account.venue
    book.now = now
    book.observed = marks.observed.copy()
    book.raw_prices = marks.raw_prices.copy()
    account.prices.update(marks.account.prices)
    for s in account.symbols:
        history = saved["history"][s]
        _valid_tick(type(history) is list and len(history) <= 30)
        for price in history:
            _valid_tick(_tick_number(price, high=1e12) > 0)
        book.history[s].extend(history)
    account.peak = _tick_number(saved["peak"], 100_000)
    account.halt = report["reason"]
    _valid_tick(account.halt in (None, "5% peak drawdown", "Daily loss limit"))
    venue._cash = _tick_number(report["cash"])
    venue.realised_pnl = _tick_number(saved["realised"], -1e18)
    for s, amount in sorted(report["holdings"].items()):
        average = saved["averages"][s]
        _valid_tick(s in account.symbols and _tick_number(amount) > 0 and _tick_number(average) > 0)
        venue._positions[s] = Position(s, amount, average)
    risk = saved["daily"]
    _valid_tick(type(risk["orders"]) is int and 0 <= risk["orders"] <= 384)
    account.guard.state = DayState(now.date(), _tick_number(risk["notional"], high=30_000),
                                   _tick_number(risk["pnl"], -1e18), risk["orders"])
    _valid_tick(venue.equity() <= account.peak and
                (account.engaged or (venue.equity() > account.peak * .95 and risk["pnl"] > -5000)))
    outcomes = report["outcomes"]
    _valid_tick(type(outcomes) is list and len(outcomes) <= 20)
    for order in outcomes:
        _check_auto_order(order, book, resolved=True)
    for order in report["pending"]:
        _check_auto_order(order, book, resolved=False)
        book.pending[order["symbol"]] = order.copy()
    orders = outcomes + report["pending"]
    _valid_tick(len({o["id"] for o in orders}) == len(orders))
    filled = [o for o in outcomes if o["status"] == "filled"]
    count = report["total_fills"]
    _valid_tick(type(count) is int and max(len(filled), risk["orders"]) <= count <= 10**10)
    for field in ("fee", "slippage"):
        total = _tick_number(report["total_fees" if field == "fee" else "total_slippage"])
        _valid_tick(total + 1e-8 >= sum(o[field] for o in filled))
    basis = sum(p.notional for p in venue.positions().values())
    _valid_tick(math.isclose(venue.cash() + basis + report["total_fees"],
                             venue.starting_cash + venue.realised_pnl, abs_tol=1.e-6)
                and risk["notional"] <= report["total_fees"] * 1000 + 1e-6)
    _valid_tick(_checkpoint_digest(_freeze_book(book)) == _checkpoint_digest(saved)
                and _checkpoint_digest(_book_report(book, report)) == _checkpoint_digest(report))
    return book


def _validated_marks(quotes, now):
    from datetime import timezone

    marks = _IntradayReplay(15)
    _valid_tick(type(now) is datetime and now.tzinfo == timezone.utc and
                type(quotes) is tuple and len(quotes) == 4)
    marks.now = now
    for symbol, row in zip(marks.account.symbols, quotes):
        _valid_tick(type(row) is dict and row.get("symbol") == symbol)
        marks.quote(row)
    return marks


def _load_intraday(state):
    from .adapters.paper import IntradayAccount

    try:
        _valid_tick(type(state) is dict and set(state) == {"version", "observed", "prices", "books", "report", "digest"}
                    and type(state["version"]) is int and state["version"] == 1
                    and _checkpoint_digest({k: v for k, v in state.items() if k != "digest"}) == state["digest"])
        report = state["report"]
        at = report["as_of"]
        now = _intraday_time(at)
        _valid_tick(type(report) is dict and set(report) == {"version", "mode", "currency", "as_of", "observed", "books"}
                    and type(report["version"]) is int and report["version"] == 1
                    and report["mode"] == "paper" and report["currency"] == "USD"
                    and report["observed"] == state["observed"] and at == now.isoformat()
                    and set(state["observed"]) == set(state["prices"]) == set(IntradayAccount.symbols)
                    and set(state["books"]) == {"15", "60"}
                    and type(report["books"]) is list and len(report["books"]) == 2)
        marks = _validated_marks(tuple(dict(symbol=s, source="alchemy", price=state["prices"][s],
                                            received_at=at, observed_at=state["observed"][s])
                                       for s in IntradayAccount.symbols), now)
        return [_resume_book(interval, state["books"][str(interval)], row, now, marks)
                for interval, row in zip((15, 60), report["books"])]
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError, RecursionError):
        raise ValueError("Invalid intraday checkpoint") from None


def intraday_report(state):
    """Return the bounded owner projection only after validating both books."""
    from copy import deepcopy

    _load_intraday(state)
    return deepcopy(state["report"])


def intraday_step(previous, quotes, now, *, journal=None):
    """Apply one complete batch to both isolated private books before one CAS.

    An exact duplicate never changes the report clock. No partial advances or
    stale substitutions. Missing intervals reset the affected signal history.
    """
    from copy import deepcopy

    marks = _validated_marks(quotes, now)
    if previous is None:
        books = [_IntradayReplay(n) for n in (15, 60)]
        reports = [{}, {}]
    else:
        books = _load_intraday(previous)
        reports = previous["report"]["books"]
        last = books[0]
        _valid_tick(now >= last.now)
        if marks.observed == last.observed:
            _valid_tick(marks.raw_prices == last.raw_prices)
            return deepcopy(previous)
        _valid_tick(now > last.now and all(t > last.observed[s] for s, t in marks.observed.items()))

    summaries = []
    for book, prior in zip(books, reports):
        if journal is not None:
            book.decisions = []
        account = book.account
        account.guard.state.roll_if_stale(now)
        book.apply(dict(type="clock", at=now.isoformat()))
        # Mark the entire batch before settling anything. A loss on the
        # fourth symbol must stop even an order for the first.
        prices = account.prices.copy()
        account.prices.update(marks.account.prices)
        account.mark()
        book.raw_prices.update(marks.raw_prices)
        for s, t in marks.observed.items():
            book.settle(s, t, prices.get(s), batch=True)
        # Canonical position iteration makes D1 JSON key order irrelevant.
        account.venue._positions = dict(sorted(account.venue.positions().items()))
        account.mark()
        if account.engaged and account.halt != "5% peak drawdown":
            account.halt = "Daily loss limit"
        summaries.append(_book_report(book, prior))

    observed = {s: t.isoformat() for s, t in marks.observed.items()}
    report = dict(version=1, mode="paper", currency="USD", as_of=now.isoformat(),
                  observed=observed.copy(), books=summaries)
    state = dict(version=1, observed=observed,
                 prices={s: format(p, "f") for s, p in marks.raw_prices.items()},
                 books={str(b.interval): _freeze_book(b) for b in books}, report=report)
    state["digest"] = _checkpoint_digest(state)
    _load_intraday(state)
    if journal is not None:
        # Keep only new, normalized events. The checkpoint has a rolling tail.
        snapshots = [dict(summary, outcomes=book.outcomes, decisions=book.decisions,
                          realised=book.account.venue.realised_pnl, peak=book.account.peak)
                     for book, summary in zip(books, summaries)]
        # Chain individual returns before averaging for a buy-and-hold comparison.
        relatives = ({s: p / float(previous["prices"][s])
                      for s, p in marks.account.prices.items()} if previous else None)
        journal.update(deepcopy(dict(report, books=snapshots, mark_relatives=relatives,
                                     previous_as_of=previous["report"]["as_of"] if previous else None)))
    return state
