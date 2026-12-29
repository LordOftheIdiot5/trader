"""Tests for the multi-agent desk. No API calls, no key required.

The behaviours worth pinning down are the ones that cost money when wrong:
the budget actually stopping runs, a veto actually removing a trade, and a
model outage producing no trades rather than a guessed one.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from trader.desk.desk import DeskBudget, DeskError, TradingDesk
from trader.desk.schema import AnalystReport, ChairDecision, Decision, RiskRuling, View
from trader.strategies.desk import DeskStrategy
from trader.strategy import Context, PriceHistory

NOW = datetime(2026, 8, 25, 12, 0, tzinfo=timezone.utc)


class FakeClient:
    """Returns canned parsed_output by schema, recording every call."""

    def __init__(self, answers=None, error=None):
        self.answers = answers or {}
        self.error = error
        self.calls = []
        self.messages = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        schema = kwargs["output_format"]
        answer = self.answers.get(schema.__name__)
        if answer is None:
            raise AssertionError(f"no canned answer for {schema.__name__}")
        return SimpleNamespace(
            parsed_output=answer,
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=100, output_tokens=50, cache_read_input_tokens=900
            ),
        )


def view(symbol="BTC/USD", stance="buy", conviction=4):
    return View(
        symbol=symbol, stance=stance, conviction=conviction,
        rationale="10-period mean above 30-period for four observations.",
        key_risk="The move is three ticks of noise.",
    )


def answers(decisions=None, approved=None, vetoed=None):
    decisions = decisions if decisions is not None else [
        Decision(symbol="BTC/USD", action="buy", fraction_of_cash=0.05,
                 rationale="Both seats agree, sized small.")
    ]
    return {
        "AnalystReport": AnalystReport(views=[view()]),
        "ChairDecision": ChairDecision(decisions=decisions, summary="Desk summary."),
        "RiskRuling": RiskRuling(
            approved=approved if approved is not None else ["BTC/USD"],
            vetoed=vetoed or [],
            reasoning="Checked sizing against conviction.",
        ),
    }


def context(cash=10_000.0, prices=None, positions=None) -> Context:
    history = PriceHistory()
    for price in range(100, 140):
        history.record("BTC/USD", float(price))
    return Context(
        now=NOW,
        prices=prices if prices is not None else {"BTC/USD": 139.0},
        positions=positions or {},
        cash=cash,
        venue="paper",
        history=history,
    )


class TestBudget:
    def test_first_run_is_allowed(self):
        assert DeskBudget().may_run(now=1000.0)[0]

    def test_a_second_run_too_soon_is_refused(self):
        budget = DeskBudget(min_seconds_between_runs=3600)
        budget.record_run(now=1000.0)
        allowed, why = budget.may_run(now=1100.0)
        assert not allowed and "next in" in why

    def test_a_run_after_the_gap_is_allowed(self):
        budget = DeskBudget(min_seconds_between_runs=3600)
        budget.record_run(now=1000.0)
        assert budget.may_run(now=4700.0)[0]

    def test_the_daily_ceiling_stops_everything(self):
        # The expensive failure: a loop that keeps convening all night.
        budget = DeskBudget(min_seconds_between_runs=0, max_runs_per_day=3)
        for _ in range(3):
            budget.record_run(now=1000.0)
        allowed, why = budget.may_run(now=9999.0)
        assert not allowed and "runs for today" in why

    def test_budget_is_checked_before_any_api_call(self):
        client = FakeClient(answers())
        desk = TradingDesk(client, budget=DeskBudget(max_runs_per_day=0))
        assert desk.run({"symbols": {}}) is None
        assert client.calls == [], "budget must gate before spending anything"


class TestDeskRun:
    def test_a_full_run_returns_the_approved_decisions(self):
        desk = TradingDesk(FakeClient(answers()), budget=DeskBudget(min_seconds_between_runs=0))
        result = desk.run({"symbols": {"BTC/USD": {}}})
        assert [d.symbol for d in result.decisions] == ["BTC/USD"]
        assert result.summary == "risk_approved"
        assert result.vetoed == {}

    def test_a_veto_removes_the_trade(self):
        desk = TradingDesk(
            FakeClient(answers(approved=[], vetoed=["BTC/USD"])),
            budget=DeskBudget(min_seconds_between_runs=0),
        )
        result = desk.run({"symbols": {"BTC/USD": {}}})
        assert result.decisions == []
        assert "BTC/USD" in result.vetoed
        assert result.summary == "risk_veto"

    def test_silence_from_the_risk_seat_is_not_approval(self):
        # A symbol the risk seat never mentions must not slip through.
        desk = TradingDesk(
            FakeClient(answers(approved=["ETH/USD"])),
            budget=DeskBudget(min_seconds_between_runs=0),
        )
        result = desk.run({"symbols": {"BTC/USD": {}}})
        assert result.decisions == []
        assert "BTC/USD" in result.vetoed

    def test_an_empty_chair_list_skips_the_risk_call(self):
        client = FakeClient(answers(decisions=[]))
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        result = desk.run({"symbols": {"BTC/USD": {}}})
        assert result.decisions == []
        schemas = [c["output_format"].__name__ for c in client.calls]
        assert "RiskRuling" not in schemas, "no decisions means nothing to review"

    def test_the_system_prompt_is_cached_and_prices_are_not_in_it(self):
        client = FakeClient(answers())
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {"price": 12345.67}}})

        for call in client.calls:
            system = call["system"][0]
            assert system["cache_control"] == {"type": "ephemeral"}
            # A price in the cached prefix would invalidate it every run.
            assert "12345.67" not in system["text"]

    def test_a_refusal_is_not_treated_as_a_decision(self):
        class Refusing(FakeClient):
            def parse(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(
                    parsed_output=None, stop_reason="refusal",
                    stop_details=SimpleNamespace(category="other"), usage=None,
                )

        desk = TradingDesk(Refusing(), budget=DeskBudget(min_seconds_between_runs=0))
        with pytest.raises(DeskError, match="every analyst seat failed"):
            desk.run({"symbols": {"BTC/USD": {}}})


class TestAnalystDiagnostics:
    marker = "synthetic-private-prompt-key-request-id"

    def run_pair(self, first, second, *, with_view=False):
        from trader.desk import roles

        class Synthetic(FakeClient):
            def parse(client, **kwargs):
                client.calls.append(kwargs["output_format"])
                if kwargs["output_format"] is ChairDecision:
                    return SimpleNamespace(parsed_output=ChairDecision(decisions=[], summary=self.marker))
                assert kwargs["output_format"] is AnalystReport
                answer = first if kwargs["system"][0]["text"] == roles.TECHNICAL_ANALYST else second
                if isinstance(answer, Exception):
                    raise answer
                if answer == "valid":
                    return SimpleNamespace(parsed_output=AnalystReport(views=[view()] if with_view else []))
                return answer

        self.client = Synthetic()
        desk = TradingDesk(self.client, use_research=False)
        return desk.run({"note": self.marker}, memory=self.marker)

    @pytest.mark.parametrize("status,code", [
        (401, "denied"), (403, "denied"), (408, "timeout"), (429, "rate_limited"),
        (400, "request_rejected"), (503, "provider_error"), ("secret-status", "unknown"),
    ])
    def test_same_category_failure(self, status, code, capsys):
        def error():
            exc = RuntimeError(self.marker)
            exc.status_code = status
            return exc

        with pytest.raises(DeskError) as caught:
            self.run_pair(error(), error())
        assert str(caught.value) == f"every analyst seat failed [same_category: {code},{code}]"
        assert self.client.calls == [AnalystReport, AnalystReport]
        assert capsys.readouterr() == ("", "")

    def test_mixed_failure_does_not_log_provider_details(self, capsys):
        refusal = SimpleNamespace(stop_reason="refusal", stop_details=self.marker)
        with pytest.raises(DeskError) as caught:
            self.run_pair(TimeoutError(self.marker), refusal)
        assert str(caught.value) == "every analyst seat failed [mixed_categories: refusal,timeout]"
        assert capsys.readouterr() == ("", "")

    @pytest.mark.parametrize("bad", [
        SimpleNamespace(parsed_output=None), SimpleNamespace(parsed_output={"views": []}),
        SimpleNamespace(), SimpleNamespace(parsed_output="synthetic-private-prompt-key-request-id"),
    ])
    def test_malformed_is_not_a_valid_empty_report(self, bad):
        result = self.run_pair(bad, "valid")
        assert result.summary == "analysts_partial [malformed] no_views"
        assert result.decisions == []
        assert self.client.calls == [AnalystReport, AnalystReport]

    @pytest.mark.parametrize("first_fails", [True, False])
    def test_partial_with_view_is_bounded(self, first_fails, capsys):
        pair = (PermissionError(self.marker), "valid")
        result = self.run_pair(*(pair if first_fails else pair[::-1]), with_view=True)
        assert result.summary == "analysts_partial [denied] chair_no_trade"
        assert result.decisions == []
        assert self.client.calls == [AnalystReport, AnalystReport, ChairDecision]
        assert capsys.readouterr() == ("", "")

    def test_valid_no_views_is_not_a_failure(self):
        result = self.run_pair("valid", "valid")
        assert result.summary == "no_views"
        assert result.decisions == []
        assert self.client.calls == [AnalystReport, AnalystReport]

    def test_valid_chair_no_trade_does_not_echo_free_text(self):
        result = self.run_pair("valid", "valid", with_view=True)
        assert result.summary == "chair_no_trade"
        assert result.decisions == []


class TestDeskStrategy:
    def _strategy(self, client_answers=None, **kwargs):
        desk = TradingDesk(
            FakeClient(client_answers if client_answers is not None else answers()),
            budget=DeskBudget(min_seconds_between_runs=0),
            **kwargs,
        )
        return DeskStrategy(desk, symbols=("BTC/USD",))

    def test_a_buy_is_sized_as_a_fraction_of_cash(self):
        [intent] = self._strategy().decide(context(cash=10_000.0))
        assert intent.side == "buy"
        # 5% of 10,000 at 139.
        assert intent.quantity == pytest.approx(500 / 139, rel=1e-6)
        assert intent.strategy == "desk"

    def test_a_sell_closes_the_whole_position(self):
        from trader.adapters.base import Position

        strategy = self._strategy(answers(
            decisions=[Decision(symbol="BTC/USD", action="sell",
                                fraction_of_cash=0, rationale="Thesis gone.")]
        ))
        held = {"BTC/USD": Position("BTC/USD", 2.5, 100.0)}
        [intent] = strategy.decide(context(positions=held))
        assert intent.side == "sell" and intent.quantity == 2.5

    def test_a_sell_with_nothing_held_is_dropped(self):
        strategy = self._strategy(answers(
            decisions=[Decision(symbol="BTC/USD", action="sell",
                                fraction_of_cash=0, rationale="Misread the book.")]
        ))
        assert strategy.decide(context()) == []

    def test_hold_produces_no_order(self):
        strategy = self._strategy(answers(
            decisions=[Decision(symbol="BTC/USD", action="hold",
                                fraction_of_cash=0, rationale="Waiting.")]
        ))
        assert strategy.decide(context()) == []

    def test_an_api_outage_produces_no_trades(self):
        # The important one: unavailable must mean no action, never a guess.
        desk = TradingDesk(
            FakeClient(error=RuntimeError("connection reset")),
            budget=DeskBudget(min_seconds_between_runs=0),
        )
        strategy = DeskStrategy(desk, symbols=("BTC/USD",))
        assert strategy.decide(context()) == []

    def test_no_prices_means_no_desk_call(self):
        strategy = self._strategy()
        assert strategy.decide(context(prices={})) == []
        assert strategy.desk.client.calls == []

    def test_a_symbol_with_no_price_is_skipped_not_guessed(self):
        strategy = self._strategy(answers(
            decisions=[Decision(symbol="DOGE/USD", action="buy",
                                fraction_of_cash=0.05, rationale="Hallucinated.")]
        ))
        assert strategy.decide(context()) == []

    def test_the_snapshot_carries_no_credentials(self):
        strategy = self._strategy()
        snapshot = repr(strategy._snapshot(context())).lower()
        for leak in ("key", "secret", "token", "password"):
            assert leak not in snapshot


class TestModelCompatibility:
    """Swapping the model for cost is the main tuning knob, so the parameters
    that only some models accept have to follow the model automatically."""

    def _params_for(self, model):
        client = FakeClient(answers())
        desk = TradingDesk(client, model=model, budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {}}})
        return client.calls[0]

    def test_modern_models_get_adaptive_thinking_and_effort(self):
        call = self._params_for("claude-opus-5")
        assert call["thinking"] == {"type": "adaptive"}
        assert call["output_config"]["effort"] == "low"

    def test_haiku_gets_neither(self):
        # Haiku 4.5 rejects output_config.effort outright; sending the modern
        # shape would fail every call instead of just costing less.
        call = self._params_for("claude-haiku-4-5")
        assert "thinking" not in call
        assert "output_config" not in call

    def test_sonnet_5_is_modern(self):
        assert "thinking" in self._params_for("claude-sonnet-5")

    def test_the_model_reaches_the_api_call(self):
        assert self._params_for("claude-haiku-4-5")["model"] == "claude-haiku-4-5"


class TestNoLengthConstraints:
    """A max_length on a response field is validated after the model has been
    paid for. Two live runs were discarded over a summary one character long,
    so these guard against reintroducing the constraint."""

    def test_no_response_field_caps_length(self):
        from trader.desk import schema as s
        for model in (s.View, s.Decision, s.ChairDecision, s.RiskRuling):
            for name, field in model.model_fields.items():
                caps = [m for m in field.metadata if hasattr(m, "max_length")]
                assert not caps, f"{model.__name__}.{name} caps length"

    def test_a_long_summary_parses(self):
        from trader.desk.schema import ChairDecision
        decision = ChairDecision(decisions=[], summary="x" * 5000)
        assert len(decision.summary) == 5000

    def test_a_long_rationale_parses(self):
        from trader.desk.schema import Decision
        d = Decision(symbol="BTC/USD", action="buy", fraction_of_cash=0.05,
                     rationale="y" * 3000)
        assert len(d.rationale) == 3000


class TestUsageIsPerRun:
    def test_a_second_run_does_not_inherit_the_first_run_count(self):
        # A lifetime counter in the journal reads like a runaway loop.
        client = FakeClient(answers())
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        first = desk.run({"symbols": {"BTC/USD": {}}}).usage["calls"]
        second = desk.run({"symbols": {"BTC/USD": {}}}).usage["calls"]
        assert first == second, "usage must be per-run, not cumulative"

    def test_lifetime_still_accumulates(self):
        client = FakeClient(answers())
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {}}})
        desk.run({"symbols": {"BTC/USD": {}}})
        assert desk.lifetime["calls"] == 2 * desk.usage["calls"]


class TestResearchSeat:
    """Research is an input, never a dependency. Every failure mode has to
    leave the desk working exactly as it did before the seat existed."""

    def _client_with_research(self, research_text="BTC: nothing material found."):
        client = FakeClient(answers())
        def create(**kwargs):
            client.calls.append(kwargs)
            return SimpleNamespace(
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text=research_text)],
            )
        client.create = create
        return client

    def test_the_brief_reaches_every_seat(self):
        client = self._client_with_research("XRP: court ruling published 2026-08-25.")
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {}}})

        seat_calls = [c for c in client.calls if "output_format" in c]
        assert seat_calls, "seats should still have run"
        for call in seat_calls:
            assert "court ruling published" in call["messages"][0]["content"]

    def test_a_failing_search_does_not_stop_the_desk(self):
        client = FakeClient(answers())
        def boom(**kwargs):
            raise RuntimeError("search backend down")
        client.create = boom
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        result = desk.run({"symbols": {"BTC/USD": {}}})
        assert result is not None and [d.symbol for d in result.decisions] == ["BTC/USD"]

    def test_an_empty_brief_is_not_pasted_in(self):
        client = self._client_with_research("")
        desk = TradingDesk(client, budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {}}})
        for call in [c for c in client.calls if "output_format" in c]:
            assert "research seat reports" not in call["messages"][0]["content"]

    def test_research_can_be_switched_off(self):
        client = self._client_with_research()
        desk = TradingDesk(client, use_research=False,
                           budget=DeskBudget(min_seconds_between_runs=0))
        desk.run({"symbols": {"BTC/USD": {}}})
        assert all("output_format" in c for c in client.calls), "no search call expected"

    def test_the_search_tool_variant_follows_the_model(self):
        from trader.desk.research import BASIC_SEARCH, MODERN_SEARCH, search_tool
        # Sending the modern variant to Haiku is a hard error, not a downgrade.
        assert search_tool("claude-haiku-4-5")["type"] == BASIC_SEARCH
        assert search_tool("claude-opus-5")["type"] == MODERN_SEARCH

    def test_searches_are_capped(self):
        from trader.desk.research import search_tool
        assert search_tool("claude-haiku-4-5")["max_uses"] <= 5


class TestPerpContext:
    """Positioning data is a bonus. Every failure has to leave the desk
    working exactly as it did without it."""

    def test_a_stock_ticker_has_no_perp(self):
        from trader.adapters.perps import to_perp
        assert to_perp("AAPL") is None
        assert to_perp("EQNR.OL") is None

    def test_a_pair_maps_to_the_perp_symbol(self):
        from trader.adapters.perps import to_perp
        assert to_perp("BTC/USD") == "BTC/USDC:USDC"
        assert to_perp("doge/usd") == "DOGE/USDC:USDC"

    def test_a_failing_feed_returns_nothing_rather_than_raising(self):
        from trader.adapters.perps import PerpContext
        p = PerpContext()
        p._fetch = lambda perp: (_ for _ in ()).throw(RuntimeError("down"))
        assert p.for_symbol("BTC/USD") == {}

    def test_results_are_cached(self):
        from trader.adapters.perps import PerpContext
        p = PerpContext(cache_seconds=600)
        calls = []
        p._fetch = lambda perp: calls.append(perp) or {"funding_rate": 1e-5}
        p.for_symbol("BTC/USD")
        p.for_symbol("BTC/USD")
        assert len(calls) == 1, "funding settles hourly; do not refetch every tick"

    def test_the_snapshot_survives_a_dead_perp_feed(self):
        from trader.adapters.perps import PerpContext
        p = PerpContext()
        p._fetch = lambda perp: {}
        strategy = DeskStrategy(TradingDesk(client=None), symbols=("BTC/USD",), perps=p)
        snap = strategy._snapshot(context())
        assert "BTC/USD" in snap["symbols"]
        assert "perp_context" not in snap["symbols"]["BTC/USD"]


class TestSizingFitsUnderTheRiskCap:
    """The failure that cost a day: the desk's largest sensible order was ten
    times the per-order cap, so every decision it made was refused and it
    looked like a strategy with no opinions."""

    def test_an_oversized_fraction_is_clamped_not_discarded(self):
        # The chair regularly asks for more than the ceiling. Validating it
        # away would throw out a whole run of reasoning over one number.
        from trader.strategies.desk import MAX_FRACTION
        strategy = DeskStrategy(
            TradingDesk(FakeClient(answers(decisions=[
                Decision(symbol="BTC/USD", action="buy", fraction_of_cash=0.50,
                         rationale="conviction 5"),
            ])), budget=DeskBudget(min_seconds_between_runs=0)),
            symbols=("BTC/USD",),
        )
        [intent] = strategy.decide(context(cash=10_000.0))
        assert intent.quantity == pytest.approx(10_000 * MAX_FRACTION / 139, rel=1e-6)

    def test_the_schema_does_not_cap_the_fraction(self):
        # An le= here would discard the response instead of reducing the size.
        from trader.desk.schema import Decision
        big = Decision(symbol="BTC/USD", action="buy", fraction_of_cash=0.9,
                       rationale="parses fine, gets clamped later")
        assert big.fraction_of_cash == 0.9

    def test_the_clamp_fits_under_the_risk_cap(self):
        from trader import config as config_module
        from trader.strategies.desk import MAX_FRACTION

        cfg = config_module.load()
        largest = (cfg.paper_starting_cash * MAX_FRACTION
                   * (1 + cfg.limits.slippage_bps / 10_000))
        assert largest <= cfg.limits.max_order_notional


def _research_case():
    import hashlib
    import json

    key = "ref:XOSL:EQNR"
    rel = "news-store/2026-08.json"
    at = "2026-08-25T11:00:00Z"
    url = "https://example.org/disclosure"
    uid = hashlib.sha256(json.dumps([key, url], separators=(",", ":")).encode()).hexdigest()[:32]
    row = dict(ticker=key, identityTier="issuer_verified", type="disclosure", published=at, url=url)
    directory = dict(generation=4, payloadHash="f"*64,
                     companies=[dict(id=key, kind="listed", listingIds=[key])])
    item = dict(id=uid, companyId=key, file=rel, row=0, kind="issuer_disclosure", published=at)
    feed = dict(schema=1, generation=4, payloadHash="f"*64, eligible=1, truncated=False,
                fromDate="2026-08-19", throughDate="2026-08-25", items=[item], inputs={})
    trial = dict(mode="paper", decisionAt=NOW.isoformat(), signals={key: "buy"})
    return trial, directory, feed, {"items": [row]}


def _compare_case(case, seen="2026-08-25T11:30:00Z", corrupt=False, flags=None):
    import hashlib
    import json
    from trader.strategy import compare_issuer_evidence

    trial, directory, feed, doc = case
    rel = "news-store/2026-08.json"
    raw = json.dumps(doc).encode()
    feed["inputs"][rel] = dict(status="available", sha256=hashlib.sha256(raw).hexdigest())
    feed["inputs"][rel].update(flags or {})
    return compare_issuer_evidence(trial, directory, feed, {rel: raw if not corrupt else raw+b" "}, seen)


@pytest.mark.parametrize("flags", [{"private": True}, {"reviewRequired": True}, {"public": False},
                                   {"review": "rejected"}, {"status": "unavailable"}])
def test_issuer_research_blocks_flagged_source_metadata(flags):
    assert _compare_case(_research_case(), flags=flags)["comparison"][0]["events"] == 0


def test_issuer_research_is_offline_and_keeps_control_untouched():
    case = _research_case()
    result = _compare_case(case)
    row, = result["comparison"]
    assert row["priceOnly"] == "buy" and row["research"] == "include"
    assert row["events"] == 1 and result["mode"] == "research_only"
    assert case[0]["signals"] == {"ref:XOSL:EQNR": "buy"}
    assert "url" not in str(result)
    case[0]["mode"] = "live"
    with pytest.raises(ValueError):
        _compare_case(case)


@pytest.mark.parametrize("change", [
    {"identityTier": "review_candidate"}, {"reviewRequired": True}, {"review": "rejected"},
    {"public": False}, {"visibility": "private"}, {"type": "article"}, {"duplicate": True},
    {"routine": True}, {"ticker": "EQNR"}, {"url": "https://example.org/other"},
    {"published": "2026-08-25T12:00:01Z"}, {"reviewed": False}, {"reviewState": "pending"},
])
def test_issuer_research_refuses_ambiguous_evidence(change):
    case = _research_case()
    case[3]["items"][0].update(change)
    assert _compare_case(case)["comparison"][0]["research"] == "insufficient_evidence"


@pytest.mark.parametrize("seen", [None, "2026-08-25", "2026-08-25T12:00:01Z",
                                  "2026-08-25T10:00:00Z", "2026-08-25T11:48:00"])
def test_issuer_research_no_backdating(seen):
    assert _compare_case(_research_case(), seen)["comparison"][0]["events"] == 0


@pytest.mark.parametrize("fault", ["other_class", "wrong_issuer", "ambiguous", "revised",
                                   "source", "feed", "duplicate", "mention", "digest", "late", "stale"])
def test_issuer_research_rejects_inconsistent_snapshot(fault):
    case = _research_case()
    trial, directory, feed, doc = case
    item = feed["items"][0]
    if fault == "other_class":
        directory["companies"][0]["listingIds"].append("ref:XOSL:OTHER")
        doc["items"][0]["ticker"] = "ref:XOSL:OTHER"
    elif fault == "wrong_issuer":
        item["companyId"] = "other"
    elif fault == "ambiguous":
        directory["companies"] *= 2
    elif fault == "revised":
        directory["generation"] += 1
    elif fault == "source":
        doc["private"] = True
    elif fault == "feed":
        feed["reviewOnly"] = True
    elif fault == "duplicate":
        feed["items"] *= 2
        feed["eligible"] = 2
    elif fault == "mention":
        item["kind"] = "named_mention"
    elif fault == "late":
        item["published"] = doc["items"][0]["published"] = "2026-08-25T11:45:00Z"
    elif fault == "stale":
        item["published"] = doc["items"][0]["published"] = "2026-08-18T11:45:00Z"
    assert _compare_case(case, corrupt=fault == "digest")["comparison"][0]["events"] == 0


def test_issuer_research_missing_never_suppresses_exits_or_invents_returns():
    case = _research_case()
    case[0]["signals"] = {"ref:XOSL:DNB": "buy", "ref:XOSL:EQNR": "sell", "ref:XOSL:TEL": "hold"}
    rows = _compare_case(case, None)["comparison"]
    assert [row["research"] for row in rows] == ["insufficient_evidence", "keep_exit", "hold"]
    case[0]["signals"] = {}
    assert not _compare_case(case)["comparison"]


def _audit_fixture(mutate=None, seen="2026-08-25T11:30:00Z"):
    import hashlib
    import json
    from trader.desk.research import IssuerReceipt

    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    control, directory, feed, doc = _research_case()
    docs = {"news-store/2026-08.json": doc, "news-universe/2026-08.json": {"items": []}}
    if mutate:
        mutate(control, directory, feed, docs)
    raw = {key: json.dumps(value).encode() for key, value in docs.items()}
    for rel, content in raw.items():
        feed["inputs"][rel] = dict(status="available", sha256=hashlib.sha256(content).hexdigest())
    receipt = IssuerReceipt(digest(control), seen, digest([seen, directory, feed]))
    return (control, directory, feed, raw), receipt


def _audit_first(args, receipt):
    from trader.desk.research import audit_issuer_snapshot
    result = audit_issuer_snapshot(*args, receipt=receipt)
    assert result["mode"] == "research_only"
    return result["comparison"][0]


def test_issuer_audit_preserves_frozen_control_and_checks_source_bytes():
    import copy
    args, pin = _audit_fixture()
    before = copy.deepcopy(args)
    assert _audit_first(args, pin) == dict(listingId="ref:XOSL:EQNR", priceOnly="buy",
                                          coverage="matched", events=1, research="include")
    assert args == before
    args[3]["news-store/2026-08.json"] += b" "
    assert _audit_first(args, pin)["events"] is None
    args[0]["signals"]["ref:XOSL:EQNR"] = "sell"
    with pytest.raises(ValueError):
        _audit_first(args, pin)


def test_issuer_audit_zero_requires_all_sources_even_across_months():
    def change(control, directory, feed, docs):
        control["decisionAt"] = "2026-09-02T12:00:00Z"
        feed.update(items=[], eligible=0, fromDate="2026-08-27", throughDate="2026-09-02")
        for prefix in ("news-store", "news-universe"):
            docs[prefix + "/2026-09.json"] = dict(items=[])

    args, pin = _audit_fixture(change, seen="2026-09-02T11:30:00Z")
    assert _audit_first(args, pin)["coverage"] == "no_match"
    assert _audit_first(args, pin)["events"] == 0
    del args[3]["news-universe/2026-08.json"]
    assert _audit_first(args, pin)["coverage"] == "unavailable"
    assert _audit_first(args, pin)["events"] is None


@pytest.mark.parametrize("change", [
    lambda c, d, f, r: d.update(generation=5),
    lambda c, d, f, r: d.update(private=True),
    lambda c, d, f, r: d["companies"][0].update(approved=False),
    lambda c, d, f, r: d["companies"].append(d["companies"][0]),
    lambda c, d, f, r: f.update(truncated=True),
    lambda c, d, f, r: f.update(eligible=True),
    lambda c, d, f, r: f.update(items=[], eligible=0),
    lambda c, d, f, r: f.update(items=f["items"] * 2, eligible=2),
    lambda c, d, f, r: f["items"][0].update(id="a"*32),
    lambda c, d, f, r: f["items"][0].update(row=False),
    lambda c, d, f, r: f["items"][0].update(companyId="ref:XOSL:DNB"),
    lambda c, d, f, r: f["items"][0].update(private=True),
    lambda c, d, f, r: f["items"][0].update(published="2026-08-25T11:10:00Z"),
    lambda c, d, f, r: r["news-store/2026-08.json"]["items"][0].update(ticker="ref:XOSL:DNB"),
    lambda c, d, f, r: r["news-store/2026-08.json"]["items"][0].update(requiresReview=True),
    lambda c, d, f, r: r["news-store/2026-08.json"]["items"][0].update(url="https://other.example"),
    lambda c, d, f, r: r["news-universe/2026-08.json"].update(truncated=True),
])
def test_issuer_audit_rejects_bad_evidence_even_with_matching_pins(change):
    row = _audit_first(*_audit_fixture(change))
    assert row["coverage"] == "unavailable" and row["events"] is None
    assert row["research"] == "insufficient_evidence"


@pytest.mark.parametrize("seen", ["2026-08-26T11:30:00Z", "2026-08-25T10:59:00Z",
                                  "2026-08-25T13:00:00Z", "2026-08-25T11:00:00"])
def test_issuer_audit_rejects_bad_capture_but_preserves_exits(seen):
    def change(c, d, f, r):
        c["signals"]["ref:XOSL:EQNR"] = "sell"
    row = _audit_first(*_audit_fixture(change, seen))
    assert row["events"] is None and row["research"] == "keep_exit"


def test_issuer_audit_requires_independent_capture_and_snapshot():
    from dataclasses import replace
    args, pin = _audit_fixture()
    assert _audit_first(args, replace(pin, captured_at="2026-08-25T11:31:00Z"))["events"] is None
    args[1]["generation"] = args[2]["generation"] = 6
    assert _audit_first(args, pin)["events"] is None
    with pytest.raises(ValueError):
        _audit_first(args, None)

@pytest.mark.parametrize("changes", [{"signals": {}}, {"mode": "live"}, {"currency": "USD"},
                                     {"halted": True}, {"signals": {"EQNR": "buy"}}])
def test_issuer_audit_requires_an_eligible_stock_decision(changes):
    with pytest.raises(ValueError):
        _audit_first(*_audit_fixture(lambda c, d, f, r: c.update(changes)))


def test_issuer_audit_compares_each_listing_and_skips_unrelated_private_company_news():
    def change(c, d, f, r):
        key = "ref:XOSL:DNB"
        c["signals"][key] = "hold"
        d["companies"].extend([dict(id=key, listingIds=[key], kind="listed"),
                               dict(id="unlisted:1x", listingIds=[], kind="unlisted")])
        f["items"].append(dict(id="a"*32, companyId="unlisted:1x", file="unlisted-news-reviewed-n41.json",
                               kind="issuer_disclosure", row=0))
        f["eligible"] = 2

    from trader.desk.research import audit_issuer_snapshot
    args, pin = _audit_fixture(change)
    rows = audit_issuer_snapshot(*args, receipt=pin)["comparison"]
    assert [(row["coverage"], row["research"]) for row in rows] == [("no_match", "hold"),
                                                                     ("matched", "include")]


def test_private_pass_checks_oslo_decision_and_capture_independently():
    import json
    from tests.test_state import _private_stocks
    from trader.strategy import private_research_pass
    db, now = _private_stocks()
    control = db.stored()["log"][-1]
    seen = now.date().isoformat() + "T06:00:00Z"

    def align(decision, directory, feed, docs):
        from datetime import timedelta
        decision.clear()
        decision.update(control)
        directory["companies"] = [dict(id=k, listingIds=[k], kind="listed")
                                  for k in control["signals"]]
        feed.update(fromDate=str(now.date()-timedelta(days=6)), throughDate=str(now.date()))
        member = feed["items"][0]
        doc = docs.pop(member["file"])
        docs.clear()
        member.update(published=seen, file="news-store/2027-01.json")
        doc["items"][0].update(published=seen)
        docs.update({member["file"]: doc, "news-universe/2027-01.json": {"items":[]}})

    (_, directory, feed, raw), receipt = _audit_fixture(align, seen)
    case = dict(as_of=now, crypto_rows=[], crypto_envelope="bad",
                stock_envelope=json.dumps(db.stored()))
    empty = private_research_pass(**case)
    assert empty["stocks"]["disclosures"] == dict(status="unavailable", matched=None, events=None)
    case["issuer_snapshot"] = dict(directory=directory, feed=feed, sources=raw, receipt=receipt)
    result = private_research_pass(**case)
    assert result["crypto"]["status"] == "invalid"
    stock = result["stocks"]
    assert stock["status"] == "active" and stock["session"] == control["session"]
    assert stock["disclosures"] == dict(status="verified", matched=1, events=1)
    assert stock["comparison"]["status"] == "unavailable"
    assert "ref:XOSL" not in json.dumps(result)
    raw["news-store/2027-01.json"] += b" "
    assert private_research_pass(**case)["stocks"]["disclosures"]["events"] is None
