"""Routes an order intent from a strategy to a venue, through the risk gate.

The whole design rests on one rule: a strategy never touches a venue. It
produces an OrderIntent and hands it here. That way there is exactly one code
path to a live order, and exactly one place the caps are enforced. Adding a
second path is the bug this structure exists to prevent.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from .adapters.base import Fill, Venue
from .adapters.paper import PaperVenue
from .journal import Journal
from .risk import DayState, OrderIntent, RiskGuard, RiskRejection


class PaperRecoveryError(RuntimeError):
    """Stop the runner rather than treat uncertain state as an ordinary refusal."""


def _unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("ambiguous journal entry")
    return row


class _PaperLedger:
    """The journal is authoritative. A local receipt detects missing tail fills.

    The receipt lives beside the local journal and binds the opening balance,
    currency, count and ordered fill bytes. Never infer these from a dashboard
    or silently adopt legacy fills with unknown starting capital.
    """

    def __init__(self, journal, paper):
        self.journal = journal
        self.paper = paper
        self.receipt = journal.path.with_name(journal.path.name + ".paper-state")
        self.pending = journal.path.with_name(journal.path.name + ".paper-pending")
        self.digest = hashlib.sha256()
        self.count = 0

    def _expected(self):
        return json.dumps([1, self.paper.starting_cash, self.paper.quote_currency,
                           self.count, self.digest.hexdigest()], allow_nan=False)

    def _record(self, row, line):
        if row.get("venue") != "paper" or row.get("order_id") != f"paper-{self.count + 1}":
            raise ValueError("unexpected paper order sequence")
        self.count += 1
        self.digest.update(line.encode("utf-8"))

    def replay(self):
        if self.pending.exists():
            raise ValueError("interrupted paper checkpoint")
        now = datetime.now(timezone.utc)
        today = DayState(now.date())
        low_water = 0.0
        last = None
        if self.journal.path.exists():
            # Journal.entries deliberately skips malformed lines for display.
            # Recovery cannot skip even one potential fill.
            with self.journal.path.open(encoding="utf-8", newline="") as handle:
                for line in handle:
                    # Only normalize complete CRLF pairs. Universal newlines
                    # would also accept the torn CR of a half-written pair.
                    line = line.replace("\r\n", "\n")
                    row = json.loads(line, object_pairs_hook=_unique_fields)
                    if not line.endswith("\n") or not isinstance(row, dict):
                        raise ValueError("incomplete paper journal")
                    if row.get("kind") in ("rejected", "note") and "order_id" not in row:
                        continue
                    if row.get("kind") != "fill":
                        raise ValueError("unknown journal entry")
                    self._record(row, line)
                    at = datetime.fromisoformat(row["at"])
                    if at.tzinfo is None or at > now or (last and at < last):
                        raise ValueError("invalid paper timestamp")
                    last = at
                    prior = self.paper.realised_pnl
                    self.paper.apply_execution(row["symbol"], row["side"], row["quantity"],
                                               row["price"], row["fee"])
                    if at.astimezone(timezone.utc).date() == today.day:
                        today.notional_traded += row["price"] * row["quantity"]
                        today.realised_pnl += self.paper.realised_pnl - prior
                        today.orders += 1
                        low_water = min(low_water, today.realised_pnl)
        if not self.count and not self.receipt.exists():
            with self.receipt.open("x", encoding="utf-8") as out:
                out.write(self._expected())
        if self.receipt.read_text(encoding="utf-8") != self._expected():
            raise ValueError("paper receipt mismatch")
        self.paper.resume_ids(self.count)
        return today, low_water

    def append(self, fill, strategy):
        # Exclusive marker remains on interruption, forcing reconciliation.
        if self.receipt.read_text(encoding="utf-8") != self._expected():
            raise ValueError("stale paper writer")
        with self.pending.open("x", encoding="utf-8") as out:
            if self.receipt.read_text(encoding="utf-8") != self._expected():
                raise ValueError("concurrent paper writer")
            path = self.journal.path
            offset = path.stat().st_size if path.exists() else 0
            self.journal.fill(fill, strategy=strategy)
            with path.open("rb") as handle:
                handle.seek(offset)
                line = handle.read().decode("utf-8").replace("\r\n", "\n")
            row = json.loads(line)
            if not line.endswith("\n") or row.get("order_id") != fill.order_id:
                raise ValueError("unconfirmed paper write")
            self._record(row, line)
            out.write(self._expected())
        self.pending.replace(self.receipt)
        return datetime.fromisoformat(row["at"])


class Engine:
    def __init__(
        self,
        venues: dict[str, Venue],
        guard: RiskGuard,
        journal: Journal,
        benchmark=None,
    ) -> None:
        if not venues:
            raise ValueError("no venues configured")
        self.venues = venues
        self.guard = guard
        self.journal = journal
        # What doing nothing would have earned. Optional, so the engine still
        # runs for anyone who has not set one up.
        self.benchmark = benchmark
        self._last_prices: dict[str, float] = {}
        self._ledger = None
        self._uncertain = False

    def restore_paper(self) -> None:
        """For a fresh paper runner only. Preserve all aliases of the simulator."""
        paper = self.venues.get("paper")
        if (self._uncertain or self._ledger or not isinstance(paper, PaperVenue)
                or any(v is not paper for v in self.venues.values())
                or paper.positions() or paper.cash() != paper.starting_cash
                or self.guard.state.orders):
            raise PaperRecoveryError("expected a fresh paper engine")
        self._uncertain = True
        try:
            # Do not expose a partially replayed portfolio on validation failure.
            restored = paper.empty_copy()
            ledger = _PaperLedger(self.journal, restored)
            self.guard.state, low_water = ledger.replay()
            self.guard.enforce_loss_limit(low_water)
            self.venues = dict.fromkeys(self.venues, restored)
            self._realised_seen = {restored.name: restored.realised_pnl}
            self._ledger = ledger
        except Exception:
            raise PaperRecoveryError("cannot reconcile local paper history") from None
        self._uncertain = False

    def submit(self, intent: OrderIntent) -> Fill | None:
        """Send an order, or record why it was refused.

        Returns the Fill on success, None on refusal. Refusals are the normal
        case rather than an exception, because a strategy hitting its cap
        should keep running rather than crash the process.
        """
        if self._uncertain:
            raise PaperRecoveryError("paper recovery required")
        venue = self.venues.get(intent.venue)
        if venue is None:
            self.journal.rejection(
                intent.symbol,
                intent.side,
                intent.quantity,
                f"unknown venue {intent.venue!r}; configured: {sorted(self.venues)}",
            )
            return None

        positions = venue.positions()
        held = positions.get(intent.symbol)

        try:
            self.guard.check(
                intent,
                open_positions=len(positions),
                position_qty=held.quantity if held else 0.0,
                now=datetime.now(timezone.utc),
            )
        except RiskRejection as rejection:
            self.journal.rejection(
                intent.symbol, intent.side, intent.quantity, str(rejection)
            )
            return None

        try:
            fill = venue.market_order(intent.symbol, intent.side, intent.quantity)
        except Exception as error:
            # A venue refusing is information, not a crash. Record it and let
            # the caller decide whether to retry.
            self.journal.rejection(
                intent.symbol,
                intent.side,
                intent.quantity,
                f"venue {intent.venue} rejected: {error}",
            )
            return None

        realised = self._realised_since(venue)
        if self._ledger is None:
            self.guard.record_fill(notional=fill.notional, realised_pnl=realised)
            self.journal.fill(fill, strategy=intent.strategy)
        else:
            self._uncertain = True
            try:
                at = self._ledger.append(fill, intent.strategy)
                self.guard.state.roll_if_stale(at.astimezone(timezone.utc))
                self.guard.record_fill(notional=fill.notional, realised_pnl=realised)
            except Exception:
                try:
                    self.guard.kill_switch.engage("paper ledger needs reconciliation")
                finally:
                    raise PaperRecoveryError("cannot confirm paper execution") from None
            self._uncertain = False
        return fill

    def _realised_since(self, venue: Venue) -> float:
        """Realised P&L booked by the venue on the order just placed.

        Only the venue knows the average price a sale closed out against, so
        the delta is read from it rather than recomputed here. Venues that do
        not track it contribute nothing, which keeps the loss limit
        conservative instead of optimistic.
        """
        total = getattr(venue, "realised_pnl", None)
        if total is None:
            return 0.0
        seen = getattr(self, "_realised_seen", {})
        previous = seen.get(venue.name, 0.0)
        seen[venue.name] = total
        self._realised_seen = seen
        return total - previous

    def snapshot(self) -> dict:
        """Everything the dashboard needs. No credentials, by construction."""
        venues: dict[str, dict] = {}
        for name, venue in self.venues.items():
            try:
                positions = {
                    symbol: {
                        "quantity": position.quantity,
                        "average_price": round(position.average_price, 6),
                    }
                    for symbol, position in venue.positions().items()
                }
                equity = getattr(venue, "equity", None)
                venues[name] = {
                    "reachable": True,
                    "cash": round(venue.cash(), 2),
                    "equity": round(equity(), 2) if callable(equity) else None,
                    "positions": positions,
                }
            except Exception as error:
                # A venue being down must show as down, not as flat.
                venues[name] = {"reachable": False, "error": str(error)}

        snapshot = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "risk": self.guard.snapshot(),
            "venues": venues,
            "recent": self.journal.entries(limit=50),
        }

        if self.benchmark is not None:
            # Compared against the venue the strategy actually trades on.
            traded = self.venues.get("paper") or next(iter(self.venues.values()))
            equity = getattr(traded, "equity", None)
            if callable(equity):
                try:
                    snapshot["benchmark"] = self.benchmark.compare(
                        equity(), self._last_prices
                    )
                except Exception as error:
                    snapshot["benchmark"] = {"available": False, "reason": str(error)}
        return snapshot

    def observe_prices(self, prices: dict) -> None:
        """Latest marks, used to value the benchmark at publish time."""
        self._last_prices = dict(prices or {})
