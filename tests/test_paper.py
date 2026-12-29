"""Tests for the simulated venue.

The point of these is that the simulation must never flatter the strategy.
Where there is a choice, the paper broker has to take the worse side of it.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

from trader.adapters.paper import PaperVenue
from trader.engine import Engine, PaperRecoveryError
from trader.journal import Journal
from trader.risk import KillSwitch, OrderIntent, RiskGuard, RiskLimits


def venue(price=100.0, **overrides) -> PaperVenue:
    prices = {"AAPL": price}
    base = dict(
        price_source=lambda symbol: prices[symbol],
        starting_cash=10_000.0,
        slippage_bps=10.0,
        fee_bps=10.0,
    )
    base.update(overrides)
    return PaperVenue(**base)


class TestFillsArePessimistic:
    def test_buys_fill_above_the_quote(self):
        fill = venue().market_order("AAPL", "buy", 1)
        assert fill.price == pytest.approx(100.10)

    def test_sells_fill_below_the_quote(self):
        v = venue()
        v.market_order("AAPL", "buy", 1)
        fill = v.market_order("AAPL", "sell", 1)
        assert fill.price == pytest.approx(99.90)

    def test_a_round_trip_at_a_flat_price_loses_money(self):
        # Spread plus fees both ways. If this ever passes at breakeven the
        # simulation has stopped charging for something real.
        v = venue()
        v.market_order("AAPL", "buy", 10)
        v.market_order("AAPL", "sell", 10)
        assert v.cash() < 10_000.0
        assert v.realised_pnl < 0

    def test_fees_are_charged_on_both_sides(self):
        v = venue(fee_bps=0.0)
        v.market_order("AAPL", "buy", 10)
        without_fees = v.cash()

        v2 = venue(fee_bps=25.0)
        v2.market_order("AAPL", "buy", 10)
        assert v2.cash() < without_fees


class TestAccounting:
    def test_average_price_is_weighted_across_buys(self):
        prices = {"AAPL": 100.0}
        v = PaperVenue(price_source=lambda s: prices[s], starting_cash=10_000.0,
                       slippage_bps=0.0, fee_bps=0.0)
        v.market_order("AAPL", "buy", 1)
        prices["AAPL"] = 200.0
        v.market_order("AAPL", "buy", 1)
        assert v.positions()["AAPL"].average_price == pytest.approx(150.0)

    def test_partial_sale_keeps_the_average_and_books_pnl(self):
        prices = {"AAPL": 100.0}
        v = PaperVenue(price_source=lambda s: prices[s], starting_cash=10_000.0,
                       slippage_bps=0.0, fee_bps=0.0)
        v.market_order("AAPL", "buy", 10)
        prices["AAPL"] = 120.0
        v.market_order("AAPL", "sell", 4)

        position = v.positions()["AAPL"]
        assert position.quantity == pytest.approx(6)
        assert position.average_price == pytest.approx(100.0)
        assert v.realised_pnl == pytest.approx(80.0)

    def test_closing_out_removes_the_position(self):
        v = venue()
        v.market_order("AAPL", "buy", 3)
        v.market_order("AAPL", "sell", 3)
        assert "AAPL" not in v.positions()

    def test_equity_marks_holdings_at_the_live_price(self):
        prices = {"AAPL": 100.0}
        v = PaperVenue(price_source=lambda s: prices[s], starting_cash=10_000.0,
                       slippage_bps=0.0, fee_bps=0.0)
        v.market_order("AAPL", "buy", 10)
        prices["AAPL"] = 150.0
        assert v.equity() == pytest.approx(10_500.0)

    def test_equity_survives_a_dead_price_feed(self):
        # A feed outage must not make the account look like it went to zero.
        prices = {"AAPL": 100.0}
        v = PaperVenue(price_source=lambda s: prices[s], starting_cash=10_000.0,
                       slippage_bps=0.0, fee_bps=0.0)
        v.market_order("AAPL", "buy", 10)
        prices.clear()
        assert v.equity() == pytest.approx(10_000.0)


class TestRefusals:
    def test_cannot_spend_cash_it_does_not_have(self):
        with pytest.raises(ValueError, match="insufficient paper cash"):
            venue().market_order("AAPL", "buy", 1_000)

    def test_cannot_sell_what_is_not_held(self):
        with pytest.raises(ValueError, match="does not simulate shorting"):
            venue().market_order("AAPL", "sell", 1)

    def test_cannot_oversell_a_holding(self):
        v = venue()
        v.market_order("AAPL", "buy", 2)
        with pytest.raises(ValueError, match="only 2"):
            v.market_order("AAPL", "sell", 5)

    def test_a_zero_price_is_an_error_not_a_free_share(self):
        v = venue(price=0.0)
        with pytest.raises(ValueError, match="price source returned"):
            v.market_order("AAPL", "buy", 1)

    @pytest.mark.parametrize("quantity", [0, -1])
    def test_non_positive_quantity(self, quantity):
        with pytest.raises(ValueError, match="quantity must be positive"):
            venue().market_order("AAPL", "buy", quantity)

    def test_unknown_side(self):
        with pytest.raises(ValueError, match="unknown side"):
            venue().market_order("AAPL", "yolo", 1)


def desk(tmp_path, prices, *, starting=10000, loss=500, limit=5000):
    paper = PaperVenue(lambda symbol: prices[symbol], starting, slippage_bps=0, fee_bps=10)
    limits = RiskLimits(1000, limit, 3, loss, ("AAPL",))
    return Engine({"paper": paper, "crypto": paper, "alpaca": paper},
                  RiskGuard(limits, KillSwitch(tmp_path / "HALT")),
                  Journal(tmp_path / "synthetic.jsonl"))


def boot(tmp_path, prices, **options):
    engine = desk(tmp_path, prices, **options)
    engine.restore_paper()
    return engine


def simulate(engine, side, quantity, price, route="paper"):
    return engine.submit(OrderIntent("AAPL", side, quantity, price, route))


def test_repeated_recovery_uses_execution_prices_and_preserves_counters(tmp_path):
    prices = {"AAPL": 100}
    first = boot(tmp_path, prices)
    simulate(first, "buy", 2, 100, "alpaca")
    prices["AAPL"] = 160
    simulate(first, "buy", 1, 160)
    prices["AAPL"] = 150
    simulate(first, "sell", 2, 150, "crypto")
    for _ in range(2):
        restored = boot(tmp_path, {})  # no quotes available at restart
        paper = restored.venues["paper"]
        assert paper is restored.venues["crypto"]
        assert paper.positions()["AAPL"].quantity == 1
        assert paper.positions()["AAPL"].average_price == 120
        assert paper.cash() == pytest.approx(9939.34)
        assert paper.realised_pnl == 60
        assert restored.guard.state == first.guard.state
        assert restored.guard.state.notional_traded == 660
    restored = boot(tmp_path, prices, limit=800)
    assert simulate(restored, "sell", 1, 150) is None
    restored = boot(tmp_path, prices)
    assert simulate(restored, "sell", 1, 150).order_id == "paper-4"
    assert restored.guard.state.realised_pnl == 90
    assert boot(tmp_path, {}).venues["paper"].positions() == {}


def test_rollover_retains_positions_not_yesterdays_risk(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant
    instant = datetime(2026, 2, 2, 23, 58, tzinfo=timezone.utc)
    for module in ("trader.engine", "trader.risk", "trader.journal", "trader.adapters.paper"):
        monkeypatch.setattr(module + ".datetime", Clock)
    prices = {"AAPL": 100}
    old = boot(tmp_path, prices)
    simulate(old, "buy", 2, 100)
    prices["AAPL"] = 120
    simulate(old, "sell", 1, 120)
    instant += timedelta(minutes=5)
    new = boot(tmp_path, prices)
    assert new.guard.state.day == instant.date()
    assert new.guard.state.orders == new.guard.state.notional_traded == new.guard.state.realised_pnl == 0
    simulate(new, "sell", 1, 120)
    assert boot(tmp_path, {}).guard.state.realised_pnl == 20


def test_loss_stop_persists_and_is_restored_from_fills(tmp_path):
    prices = {"AAPL": 100}
    e = boot(tmp_path, prices, loss=10)
    simulate(e, "buy", 1, 100)
    prices["AAPL"] = 90
    e = boot(tmp_path, prices, loss=10)
    simulate(e, "sell", 1, 90)
    assert e.guard.kill_switch.engaged
    assert boot(tmp_path, {}, loss=10).guard.kill_switch.engaged
    (tmp_path / "HALT").unlink()  # synthetic loss evidence still blocks restart
    restored = boot(tmp_path, prices, loss=10)
    assert restored.guard.kill_switch.engaged
    assert simulate(restored, "buy", 1, 90) is None


@pytest.mark.parametrize("damage", ["duplicate", "cut", "lost", "mixed", "tampered", "bad_date",
                                    "nan", "wrong_cash", "legacy", "bad_checkpoint", "oversell"])
def test_damage_refuses_without_rewriting(tmp_path, damage):
    first = boot(tmp_path, {"AAPL": 100})
    simulate(first, "buy", 1, 100)
    path = first.journal.path
    raw = path.read_bytes()
    marker = path.with_name(path.name + ".paper-state")
    if damage == "duplicate":
        path.write_bytes(raw + raw)
    elif damage == "cut":
        path.write_bytes(raw[:-1])
    elif damage == "lost":
        path.write_bytes(b"")
    elif damage == "legacy":
        marker.unlink()
    elif damage == "bad_checkpoint":
        marker.write_bytes(b"")
    elif damage != "wrong_cash":
        row = json.loads(raw)
        row.update({"mixed": {"venue": "crypto"}, "bad_date": {"at": "2026-01-01"},
                    "tampered": {"fee": 0}, "nan": {"price": float("nan")},
                    "oversell": {"side": "sell"}}[damage])
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    before = path.read_bytes()
    candidate = desk(tmp_path, {}, starting=9000 if damage == "wrong_cash" else 10000)
    with pytest.raises(PaperRecoveryError):
        candidate.restore_paper()
    assert not candidate.venues["paper"].positions()
    with pytest.raises(PaperRecoveryError):
        simulate(candidate, "buy", 1, 100)
    assert path.read_bytes() == before


def test_stale_writer_cannot_append_duplicate(tmp_path):
    prices = {"AAPL": 100}
    a, b = boot(tmp_path, prices), boot(tmp_path, prices)
    simulate(a, "buy", 1, 100)
    with pytest.raises(PaperRecoveryError):
        simulate(b, "buy", 1, 100)
    assert boot(tmp_path, {}).guard.state.orders == 1


def test_journal_failure_stops_engine(tmp_path, monkeypatch):
    e = boot(tmp_path, {"AAPL": 100})

    def fail(*args, **kwargs):
        raise OSError("test")

    monkeypatch.setattr(e.journal, "fill", fail)
    with pytest.raises(PaperRecoveryError):
        simulate(e, "buy", 1, 100)
    with pytest.raises(PaperRecoveryError):
        simulate(e, "buy", 1, 100)
    assert e.guard.kill_switch.engaged


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r", b""])
def test_complete_lines_only(tmp_path, ending):
    e = boot(tmp_path, {"AAPL": 100})
    simulate(e, "buy", 1, 100)
    path = e.journal.path
    path.write_bytes(path.read_bytes().rstrip(b"\r\n") + ending)
    if ending.endswith(b"\n"):
        assert boot(tmp_path, {}).guard.state.orders == 1
    else:
        with pytest.raises(PaperRecoveryError):
            boot(tmp_path, {})


def test_torn_checkpoint_cannot_restart(tmp_path, monkeypatch):
    e = boot(tmp_path, {"AAPL": 100})

    def interrupted(*args, **kwargs):
        raise OSError("simulated interruption")

    monkeypatch.setattr(e.journal, "fill", interrupted)
    with pytest.raises(PaperRecoveryError):
        simulate(e, "buy", 1, 100)
    with pytest.raises(PaperRecoveryError):
        boot(tmp_path, {})


def test_recovery_refuses_nonpaper_venues(tmp_path):
    e = desk(tmp_path, {})
    e.venues["other"] = object()
    with pytest.raises(PaperRecoveryError):
        e.restore_paper()
    assert not list(tmp_path.iterdir())


def test_notes_rejections_and_halt_survive(tmp_path):
    e = desk(tmp_path, {})
    e.journal.note("synthetic strategy note")
    e.guard.kill_switch.engage("operator halt")
    e.restore_paper()
    assert simulate(e, "buy", 1, 100) is None
    again = boot(tmp_path, {})
    assert again.guard.state.orders == 0
    assert again.guard.kill_switch.reason() == "operator halt"


def test_prior_intraday_breach_survives_subsequent_gain(tmp_path):
    prices = {"AAPL": 100}
    e = boot(tmp_path, prices, loss=100)
    simulate(e, "buy", 2, 100)
    prices["AAPL"] = 80
    simulate(e, "sell", 1, 80)
    prices["AAPL"] = 130
    simulate(e, "sell", 1, 130)
    restored = boot(tmp_path, {}, loss=20)
    assert restored.guard.state.realised_pnl == 10
    assert restored.guard.kill_switch.engaged


def test_precommit_crash_cannot_be_mistaken_for_a_new_ledger(tmp_path, monkeypatch):
    e = boot(tmp_path, {"AAPL": 100})
    state = e._ledger.receipt
    before = state.read_bytes()

    def interrupt(path, target):
        assert target == state
        path.write_bytes(b"[1,10")
        raise OSError("interrupted paper checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(PaperRecoveryError):
            simulate(e, "buy", 1, 100)
    assert state.read_bytes() == before
    assert len(list(e.journal.fills())) == 1
    with pytest.raises(PaperRecoveryError):
        boot(tmp_path, {})
    assert state.read_bytes() == before


def test_reordered_or_missing_tail_refuses_restart(tmp_path):
    e = boot(tmp_path, {"AAPL": 100})
    simulate(e, "buy", 1, 100)
    simulate(e, "buy", 1, 100)
    path = e.journal.path
    a, b = path.read_bytes().splitlines(keepends=True)
    for data in (b + a, a):
        path.write_bytes(data)
        with pytest.raises(PaperRecoveryError):
            boot(tmp_path, {})
        assert path.read_bytes() == data


def test_runner_recovery_guard_precedes_first_tick():
    # Inspect startup without invoking the real service or importing its providers.
    runner = Path(__file__).resolve().parents[1] / "scripts" / "run.py"
    tree = ast.parse(runner.read_text(encoding="utf-8"))
    main = next(fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == "main")
    branch, = [node for node in main.body if isinstance(node, ast.If)
               and ast.unparse(node.test) == "not config.is_live"]
    assert ast.unparse(branch.body[0]) == "engine.restore_paper()"
    assert not branch.orelse
    ticks = [call.lineno for call in ast.walk(main) if isinstance(call, ast.Call)
             and ast.unparse(call.func) == "tick"]
    assert ticks and min(ticks) > branch.lineno


@pytest.fixture
def legacy_snapshot(tmp_path, monkeypatch):
    import subprocess
    from scripts import run
    from trader import config

    def forbidden(*args, **kwargs):
        pytest.fail("snapshot code started a subprocess")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    return run, config, tmp_path / "var" / "state.json"


def test_public_marker_and_local_default():
    from trader import config

    public = config.ROOT / "site/data/state.json"
    assert json.loads(public.read_text(encoding="utf-8")) == {}
    assert config.load().paths.publish == config.ROOT / "var/state.json"


@pytest.mark.parametrize("old", ["site/data/state.json", "/tmp/state.json",
                                 "../state.json", "var/../site/state.json",
                                 "var/other.json", "var/state.json:stream", None])
def test_legacy_snapshot_rejects_unsafe_config(legacy_snapshot, tmp_path, old):
    run, config, target = legacy_snapshot
    settings = tmp_path / "config.yaml"
    partial = {"symbols": {"test": ["TEST"]}, "risk": {"max_open_positions": 1}}
    settings.write_text(json.dumps(partial), encoding="utf-8")
    assert config.load(settings).paths.publish == target
    partial["paths"] = {"publish": old}
    settings.write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ValueError):
        config.load(settings)
    with pytest.raises(ValueError):
        run.publish(None, tmp_path / (old or "bad"), True)
    assert not target.parent.exists()


@pytest.mark.parametrize("push", [True, False])
def test_legacy_snapshot_stays_private(legacy_snapshot, tmp_path, push):
    from types import SimpleNamespace

    run, _, target = legacy_snapshot
    account = SimpleNamespace(snapshot=lambda: {"synthetic": 1})
    run.publish(account, target, push)
    run.publish(account, target, push)
    assert json.loads(target.read_text(encoding="utf-8")) == {"synthetic": 1}
    assert list(target.parent.iterdir()) == [target]
    assert not (tmp_path / "site").exists()


def test_snapshot_rejects_linked_files(legacy_snapshot, tmp_path):
    run, _, target = legacy_snapshot
    target.parent.mkdir()
    public = tmp_path / "public.json"
    public.write_text("{}", encoding="utf-8")
    target.hardlink_to(public)
    with pytest.raises(ValueError):
        run.publish(None, target, True)
    assert public.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("directory", [True, False])
def test_snapshot_refuses_redirects(legacy_snapshot, tmp_path, directory, monkeypatch):
    import stat
    from types import SimpleNamespace

    run, _, target = legacy_snapshot
    target.parent.mkdir()
    link = target.parent if directory else target
    original = Path.lstat

    def redirected(path):
        if path == link:
            return SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0x400)
        return original(path)

    monkeypatch.setattr(Path, "lstat", redirected)
    with pytest.raises(ValueError):
        run.publish(None, target, True)
    assert not target.exists()


def test_failed_snapshot_preserves_previous(legacy_snapshot, monkeypatch):
    from types import SimpleNamespace

    run, _, target = legacy_snapshot
    target.parent.mkdir()
    target.write_text("{}", encoding="utf-8")

    def interrupt(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        run.publish(SimpleNamespace(snapshot=lambda: {"synthetic": 2}), target, True)
    assert list(target.parent.iterdir()) == [target]
    assert target.read_text(encoding="utf-8") == "{}"


def test_push_cli_refuses_public_legacy_config_before_engine_start(
        legacy_snapshot, monkeypatch, tmp_path):
    import sys

    run, _, _ = legacy_snapshot
    monkeypatch.setattr(sys, "argv", ["run.py", "--once", "--push"])
    monkeypatch.setattr(run, "load_dotenv", lambda: None)
    settings = {"mode": "paper", "symbols": {"test": ["TEST"]},
                "risk": {"max_open_positions": 1},
                "paths": {"publish": "site/data/state.json"}}
    (tmp_path / "config.yaml").write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="var/state.json"):
        run.main()
    assert not (tmp_path / "site").exists()
    assert not (tmp_path / "var").exists()


@pytest.mark.parametrize("flags", [[], ["--push"]])
def test_legacy_cli_uses_only_local_snapshot(legacy_snapshot, monkeypatch, tmp_path, flags):
    from types import SimpleNamespace
    import sys
    import trader

    run, _, target = legacy_snapshot
    settings = Path(__file__).resolve().parents[1] / "config.yaml"
    (tmp_path / "config.yaml").write_bytes(settings.read_bytes())
    monkeypatch.setattr(sys, "argv", ["run.py", "--once", *flags])
    monkeypatch.setattr(run, "load_dotenv", lambda: None)
    monkeypatch.setattr(trader, "venues", SimpleNamespace(build=lambda cfg: {}), raising=False)
    stop = SimpleNamespace(engaged=True, reason=lambda: "synthetic")
    engine = SimpleNamespace(venues={}, guard=SimpleNamespace(kill_switch=stop),
                             restore_paper=lambda: None, snapshot=lambda: {"synthetic": 1})
    monkeypatch.setattr(run, "Engine", lambda **kwargs: engine)
    assert run.main() == 0
    assert json.loads(target.read_text(encoding="utf-8")) == {"synthetic": 1}
    assert not (tmp_path / "site").exists()


def test_intraday_caps_are_checked_at_the_fill_and_roll_in_utc():
    from trader.adapters.paper import IntradayAccount
    from trader.risk import RiskRejection

    account = IntradayAccount()
    stamp = datetime(2027, 1, 2, 23, 59, tzinfo=timezone.utc)
    for symbol in account.symbols:
        account.prices[symbol] = 100
    order = dict(symbol="BTC/USD", side="buy", quantity=90)
    fill = account.execute(order, stamp)
    assert fill["price"] == pytest.approx(100.1)
    assert fill["fee"] == pytest.approx(9.009)
    assert fill["slippage"] == pytest.approx(9.0)
    with pytest.raises(RiskRejection, match="exposure"):
        account.execute(order, stamp)
    with pytest.raises(RiskRejection):
        account.execute(dict(order, side="sell", quantity=91), stamp)
    for symbol in ("ETH/USD", "SOL/USD"):
        account.execute(dict(order, symbol=symbol), stamp)
    with pytest.raises(RiskRejection, match="daily"):
        account.execute(dict(order, symbol="XRP/USD"), stamp)
    account.execute(dict(order, symbol="XRP/USD"), stamp + timedelta(minutes=1))
    assert len(account.venue.positions()) == 4


def test_intraday_unrealised_drawdown_is_sticky():
    from trader.adapters.paper import IntradayAccount
    from trader.risk import RiskRejection

    account = IntradayAccount()
    stamp = datetime(2027, 1, 2, tzinfo=timezone.utc)
    order = dict(symbol="BTC/USD", side="buy", quantity=90)
    account.prices["BTC/USD"] = 100
    account.execute(order, stamp)
    account.prices["BTC/USD"] = 40
    account.mark()
    account.prices["BTC/USD"] = 100
    account.mark()
    with pytest.raises(RiskRejection, match="drawdown"):
        account.execute(dict(order, side="sell"), stamp + timedelta(days=1))
