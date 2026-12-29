# Nordl Trader

## Static paper lab at trader.nordl.dev

This local preview is an offline teaching experiment. The browser needs only
`site/index.html` and `site/style.css`. It uses no VPS, account, live quote or
runner heartbeat. A request to the site or a successful build proves nothing
about the runner's status.

The 28 fictional daily marks, fixed positions and three cost scenarios are
embedded in the page. Each schedule begins on January 1 of a simulated year.
The strategy changes quantities every seven days. The comparison basket buys
equal values of A and B at the first mark, with costs paid from its budget.
Cash earns no interest. The strategy pays a daily operating cost. All
positions use end-of-day marks without exit charges. The page calculates
returns and drawdowns relative to $10,000 and the running high. Its rounded
chart data comes from the offline evaluator. To check the fixture against the
benchmark, run `python -m pytest tests/test_benchmark.py` from the repository
root in the test environment. Review any change to the fictional inputs and
recompute the embedded profiles with the test helper `paper_preview`.

### Static asset selection and rollback

For an isolated Cloudflare preview, create a new empty staging directory
outside the repository and copy only the two named regular files into its
root. Verify the resulting allowlist is exactly `index.html` and `style.css`.
Never publish the entire site directory, the raw data subdirectory, CNAME,
engine, journals, configuration or tests. The existing GitHub Pages workflow
uploads the entire site directory and is unsuitable for this preview. Leave it
idle. No Worker, scheduled execution, credentials or domain changes are
needed to review the two files locally.

Test in both themes and narrow and wide viewports. Check that missing paths,
including `/data/state.json`, cannot serve any stored state. Confirm that the
only browser resource beyond the document is the local stylesheet. Do not
point the public domain at a preview. If a separate release is approved,
retain the last verified two-file version. Roll back to that version if a
check fails, or withdraw the preview if there is no verified baseline.

## Private forward trial

The offline command uses a local copy of the approved Nordl daily USD snapshot.
It reads no exchange keys, places no external orders and runs no scheduler.
Keep both the input and the SQLite ledger outside the public site.

```sh
# Start once with yesterday's finalized UTC closes.
python scripts/run.py paper-trial /private/daily-prices.json --initialize
# Advance with each subsequent daily snapshot, in order.
python scripts/run.py paper-trial /private/daily-prices.json
```

The trial fixes BTC, ETH, SOL and XRP. It uses 30 consecutive closes to form
the first 10/30 moving-average decision. No historical fills are imported.
Each entry sizes 2% of available simulated cash at the signal price. The next
daily close settles the pending quantities after risk checks. Fees and adverse
slippage are each 10 basis points per side. Unfilled risk refusals appear
under `rejected`. There are no short sales. The simulated USD 100,000 account
limits orders to USD 10,000, daily gross trades to USD 30,000 and positions
to five. The realized daily loss stop is USD 5,000.

Compare equity with cash, an equal-dollar passive basket, and a passive basket
investing 2% per asset and leaving 92% in cash. Both baskets pay entry costs
at the first eligible fill date. Open holdings use closing marks without
hypothetical exit charges. This is a simplified simulation without order book
depth or guaranteed fills. No result establishes future performance.

The private file `var/forward-paper/trial.sqlite` stores the warm-up and the
dated decisions in transactions. Preserve the same ledger across runs. A
duplicate date returns the saved receipt. Missing days, revisions to retained
prices and failed replays stop processing. Preserve the database and investigate
before continuing. Never reset a failed trial to improve the result. Place
`var/forward-paper/HALT` to pause. Keep independent backups, since a local
database cannot detect replacement of the entire ledger with an older copy.

### Cloudflare option for later review

Keep the static page independent. A future scheduled Worker could validate
completed observations and serialize each day's transition in one Durable
Object with SQLite storage. Compare against this evaluator on the same
fixtures before activation. Keep the journal private, expose only reviewed
aggregates and never bind exchange credentials. The local command does not
provision that service or publish any results.

## Separate Python engine

The remaining notes describe the existing independent engine and venue
adapters. They are outside the scope of this static page. The lab never
loads the engine or its published state.

## Trade but not withdraw

Three separate locks, in order of how much they actually protect you:

**1. The exchange key scope.** The strongest one, and it lives outside this
repo. Create the API key with trading enabled and withdrawals disabled, then
bind it to the VPS's static IP. Worst case if the key leaks: someone trades
your balance badly. They cannot move it out. See `.env.example` for the exact
per-exchange settings.

**2. The interface has no withdraw method.** `trader/adapters/base.py` defines
what a venue can be asked to do: quote, read positions, place an order. There
is no `withdraw`, no `transfer`. No strategy and no bug in this codebase can
express moving funds off a venue, because the vocabulary does not contain it.

**3. The risk gate.** Every order goes through `RiskGuard.check` before it can
reach a venue. Caps on order size, daily notional, open positions, plus a
symbol allowlist and a kill switch.

### If you later want on-chain DEX trading

A raw private key cannot be made trade-only. If a key can sign a Uniswap swap
it can sign `transfer(attacker, everything)` — there is no permission flag on
an EOA. The real answer is to put the funds where the bot key does not own
them: a **Safe** with a **Zodiac Roles Modifier**, where the bot key is a role
member permitted to call only specific selectors on specific contracts. Not
built here yet.

## The kill switch

```bash
touch var/HALT
```

The next order is refused, and every one after it. It is a file rather than a
flag because a process that has lost its mind cannot be trusted to honour its
own in-memory state, and because a human can trip it from any shell while the
bot is running. Nothing in the bot removes it — clearing it is a deliberate
act.

It also trips itself when the day's realised loss passes `daily_loss_limit`,
and that halt survives both the daily counter reset and a process restart.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt      # Linux VPS
cp .env.example .env    # then fill it in, read the comments first
```

Run the tests:

```bash
.venv/Scripts/python -m pytest tests/ -q
```

## Going from paper to live

Deliberately more than one switch, so it cannot happen by accident:

1. `mode: live` in `config.yaml`
2. `ALPACA_BASE_URL` to `https://api.alpaca.markets` in `.env`
3. Real exchange keys in `.env`, scoped as above

Do 1 without 2 and 3 and it will fail loudly rather than trade something
unexpected.

## The multi-agent desk

`--strategy desk` convenes four Claude seats per run: a technical analyst and
a portfolio analyst in parallel (they do not see each other's work, so their
opinions stay independent), then a chair who decides, then a risk officer who
can veto. Silence from the risk seat is not approval - a symbol it does not
explicitly list is treated as vetoed.

Be clear about what this does and does not buy:

  - It does NOT predict prices. No language model does. Nothing about the
    arrangement creates an edge, and a well-argued rationale is not evidence
    of one - fluency reads as confidence, which is exactly the trap.
  - It DOES force a position to survive contradiction before it becomes an
    order, and it leaves an auditable record of why every trade was placed.
    That is the real product.

The desk is not privileged. It emits OrderIntents like any other strategy and
they pass through the same RiskGuard, so a model that talks itself into a
maximum-conviction bet meets the same per-order cap as a buggy moving average.

Cost is cadence. Four calls a run at Opus 5 rates is roughly $0.10-0.20, so:

    hourly          ~24 runs/day    a few dollars a day
    every 5 min    ~288 runs/day    emphatically not that

`config.yaml` enforces both a minimum gap between runs and a hard daily
ceiling, checked before the first call rather than after the fourth.

## What this is not

It has no strategy of its own. The engine routes and constrains orders; deciding
*what* to trade is yours. It also does not model partial fills, queue
position, or market impact — a good paper result says the plumbing works, not
that the strategy does.
