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
