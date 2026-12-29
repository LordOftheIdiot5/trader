"""The process that runs on the VPS.

Builds the venues, runs whichever strategy was asked for, and publishes state
for the dashboard. With --strategy none it is a heartbeat: it proves the engine
is alive, the venues are reachable, and the dashboard has fresh data.

    .venv/bin/python scripts/run.py --once                     # one tick
    .venv/bin/python scripts/run.py --interval 300             # every 5 min
    .venv/bin/python scripts/run.py --interval 300 --strategy crossover --push

--push commits the published state back to the repo so GitHub Pages serves it.
Without it the state is written locally only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# This source is the only Worker entry point. scripts/run.py is never bundled.
_PAPER_WORKER = """from datetime import datetime, timezone
from workers import WorkerEntrypoint, fetch
from trader.benchmark import scheduled_paper


class Default(WorkerEntrypoint):
    async def scheduled(self, controller, *args):
        await scheduled_paper(self.env, datetime.now(timezone.utc), fetch)
"""

_PAPER_MODULES = (
    "trader/__init__.py", "trader/benchmark.py", "trader/risk.py",
    "trader/strategy.py", "trader/adapters/__init__.py", "trader/adapters/base.py",
    "trader/adapters/paper.py", "trader/strategies/__init__.py",
    "trader/strategies/crossover.py",
)


def paper_worker(argv):
    """Create a fresh source directory offline. No cloud access or live adapters."""
    parser = argparse.ArgumentParser(prog="run.py paper-worker", allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args(argv).destination.resolve()
    repo = Path(__file__).resolve().parent.parent
    if target == repo or repo in target.parents:
        parser.error("Use a new directory outside this repository")
    sources = {}
    for name in _PAPER_MODULES:
        path = repo / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            parser.error("Expected a regular paper module")
        sources[name] = path.read_bytes()
    target.mkdir(mode=0o700, exist_ok=False)
    for name, content in sources.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(content)
    (target / "worker.py").write_text(_PAPER_WORKER, encoding="utf-8")
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["paper-worker"]:
    raise SystemExit(paper_worker(sys.argv[2:]))


# Separate builds. The Access-facing module has no DB, market or runner binding.
# The projection module has no route or public URL, only a private service binding.
_REPORT_SERVICE = """from datetime import datetime, timezone
import json
from workers import WorkerEntrypoint, Response
from trader.state import owner_report


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        if request.method != "GET" or request.url != "https://report.internal/books":
            return Response("Unavailable", status=404)
        try:
            books = await owner_report(self.env, datetime.now(timezone.utc))
            return Response(json.dumps(books, allow_nan=False), headers={
                "Cache-Control": "private, no-store", "Content-Type": "application/json"})
        except Exception:
            return Response("Unavailable", status=503)
"""

_OWNER_UI = r"""
const statusNames = new Map(Object.entries({
  inactive:"Awaiting activation", waiting:"Awaiting first session", unavailable:"Report unavailable",
  invalid:"Verification failed", incomplete:"Incomplete history", stale:"Data overdue",
  warming:"Building history", active:"Tracking", paused:"Paused", halted:"Risk stop"
}));
const symbols = {
  USD:["BTC/USD","ETH/USD","SOL/USD","XRP/USD"], NOK:["EQNR","DNB","MOWI","TEL","ORK"]
};
function check(ok) { if (!ok) throw Error("Invalid report"); }
function amount(n) { check(Number.isFinite(n) && n>=0); return n; }
function cash(n) {
  return amount(n).toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2});
}
function pct(n) { return (n>0?"+":"")+n.toFixed(3)+"%"; }
function day(s) {
  check(typeof s==="string" && /^\d{4}-\d\d-\d\d$/.test(s) &&
    new Date(s).toISOString().slice(0,10)===s);
  return s;
}
function metric(label,value) {return `<div><dt>${label}</dt><dd>${value}</dd></div>`;}
function chart(rows,start) {
  if (rows.length<2) return '<p class="note">The curve starts with two recorded decisions.</p>';
  const series=[["equity","Strategy"],["smallBasket","2% per asset"],["basket","Full basket"]]
    .filter(([key])=>rows.some(p=>p[key]!=null));
  const all=series.flatMap(([key])=>rows.map(p=>p[key]).filter(v=>v!=null).map(amount));
  const lo=Math.min(start,...all), hi=Math.max(start,...all), span=hi-lo||1;
  const y=n=>hi===lo?64:116-104*(n-lo)/span;
  let lines="", legend="";
  for(const [key,label] of series) {
    const path=rows.map((p,i)=>p[key]==null?"":`${i&&rows[i-1][key]!=null?"L":"M"}${(i*600/(rows.length-1)).toFixed(2)} ${y(p[key]).toFixed(2)}`).join(" ");
    lines+=`<path class="${key}" vector-effect="non-scaling-stroke" d="${path}"/>`;
    const first=rows.findIndex(p=>p[key]!=null);
    if (first===rows.length-1)
      lines+=`<circle class="${key}" cx="598" cy="${y(rows[first][key])}" r="3" fill="currentColor"/>`;
    legend+=`<span class="${key}">${label} ${pct((amount(rows.at(-1)[key])/start-1)*100)}</span>`;
  }
  return `<div class="legend">${legend}</div><svg viewBox="0 0 600 128" preserveAspectRatio="none"
    role="img" aria-label="Portfolio value relative to starting cash. Returns shown above.">
    <path class="baseline" d="M0 ${y(start)}H600"/>${lines}</svg>
    <div class="range"><span>${day(rows[0].day)}</span><span>Cash 0%</span><span>${day(rows.at(-1).day)}</span></div>`;
}
function table(head,rows,empty) {
  if (!rows.length) return `<p class="note">${empty}</p>`;
  return `<table><thead><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>
    "<tr>"+row.map(v=>`<td>${v}</td>`).join("")+"</tr>").join("")}</tbody></table>`;
}
function body(b,c) {
  check(b?.currency===c && statusNames.has(b.status));
  const badge=`<span class="badge">${statusNames.get(b.status)}</span>`;
  const symbol=s=>{check(symbols[c].includes(s)); return s.split("/")[0]};
  const qty=q=>amount(q).toLocaleString("en-US",{maximumFractionDigits:8});
  const side=s=>{check(s==="buy"||s==="sell");return s==="buy"?"Buy":"Sell"};
  const rule=c==="USD"?"Completed daily USD closes · 10/30-day trend":"Oslo last trades · 10/30-session trend";
  const universe=symbols[c].map(symbol).join(" · ");
  const intro=`${badge}<p class="note">${rule}</p><p>${universe}</p>`;
  if (!["warming","active","halted"].includes(b.status))
    return intro+'<p class="empty">No verified result to display. Performance is unknown.</p>';
  const stamp=new Date(b.observedAt).toISOString().slice(0,16).replace("T"," ");
  const updated=`<p class="note">Session ${day(b.session)} · Recorded ${stamp} UTC</p>`;
  if(b.status==="warming") {
    check(c==="NOK" && b.readiness.length===5);
    return intro+updated+"<h3>Eligible history</h3>"+table(["Listing","Sessions"],
      b.readiness.map(r=>[symbol(r.symbol),amount(r.sessions)+" / 30"]))+
      '<p class="note">All five listings need 30 consecutive sessions before orders can start.</p>';
  }
  check(b.start===100000 && b.sessions===b.history.length && b.sessions>0 &&
    b.history.at(-1).day===b.session && b.history.at(-1).equity===b.equity);
  const tickets=(orders,filled)=>table(
    filled?["Filled","Order","Units","Fee"]:["Signal","Order","Units"],
    [...orders].reverse().map(o=>[day(o.day),side(o.side)+" "+symbol(o.symbol),qty(o.quantity),
      ...(filled?[cash(o.fee)]:[])]),filled?"No simulated fills yet.":"No pending orders.");
  check([b.pending,b.fills,b.signals,b.holdings,b.history].every(Array.isArray));
  const signals=b.signals.map(s=>[symbol(s.symbol),s.action==="hold"?"No new order":side(s.action),
    qty(b.holdings.find(h=>h.symbol===s.symbol)?.quantity??0)]);
  if (b.status==="halted") for(const h of b.holdings) signals.push([symbol(h.symbol),"Stopped",qty(h.quantity)]);
  return `${badge}${updated}
    <div class="value">${cash(b.equity)} <small>${c}</small></div>
    <strong>${pct((b.equity/b.start-1)*100)} net</strong> · ${b.sessions} decision${b.sessions===1?"":"s"}
    ${chart(b.history,b.start)}
    <dl>${metric("Cash",cash(b.cash))}${metric("Maximum drawdown",amount(b.drawdownPct).toFixed(3)+"%")}
    ${metric("Fees",cash(b.fees))}${metric("Total costs incl. slippage",cash(b.costs))}</dl>
    <h3>Pending · ${b.pending.length}</h3>${tickets(b.pending,false)}
    <h3>Simulated fills · ${b.fills.length}</h3>${tickets(b.fills,true)}
    <h3>Signals and positions</h3>${table(["Asset","Decision","Held"],signals,"Signals stopped.")}
    <p class="note">${rule}. New entries target 2% of cash. Orders wait for a later eligible price.</p>`;
}
function book(name,b,c) {
  let content;
  try {content=body(b,c)} catch {content='<p class="empty">Report failed verification.</p>'}
  return `<article id="${c}"><h2>${name} <small>${c}</small></h2>${content}</article>`;
}
function page(data) {
  return `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Private paper desk · Nordl Trader</title><style>${css}</style>
  <header><b>NORDL <small>TRADER</small></b><a href="https://trader.nordl.dev/">Public lab</a>
  <a href="/cdn-cgi/access/logout">Sign out</a></header><main>
  <small>OWNER ONLY · SIMULATION</small><h1>Paper portfolios</h1>
  <nav><a href="#USD">Crypto</a><a href="#NOK">Oslo stocks</a><a href="/">Refresh</a></nav>
  <div class="grid">${book("Crypto",data.crypto,"USD")}${book("Oslo stocks",data.stocks,"NOK")}</div>
  <p class="note">Independent portfolios · No currency conversion or real orders. Short trials cannot establish an advantage. Basket returns begin at the first eligible market observation after the initial decision.</p>
  </main></html>`;
}
export default {
  async fetch(request,env,ctx) {
    const reply=(text,status=200)=>new Response(text,{status,headers:{
      "content-type":"text/html; charset=utf-8","cache-control":"private, no-store",
      "x-robots-tag":"noindex, nofollow, noarchive","referrer-policy":"no-referrer",
      "content-security-policy":`default-src 'none'; style-src 'sha256-${styleHash}'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`,
      "x-content-type-options":"nosniff","x-frame-options":"DENY"
    }});
    if(request.method!=="GET"||request.url!=="https://paper.nordl.dev/") return reply("Unavailable",404);
    try {
      if(typeof env.OWNER_AUD!=="string"||typeof env.OWNER_EMAIL!=="string"||!env.OWNER_AUD.trim()||!env.OWNER_EMAIL.trim()||ctx.access?.aud!==env.OWNER_AUD)
        return reply("Access required",403);
      const user=await ctx.access.getIdentity();
      if(user?.email!==env.OWNER_EMAIL) return reply("Access required",403);
    } catch { return reply("Access required",403) }
    try {
      const report=await env.REPORT.fetch("https://report.internal/books",{redirect:"error"});
      if(report.status!==200||report.redirected) throw Error();
      return reply(page(await report.json()));
    } catch {return reply("Private report unavailable",503)}
  }
};
"""

_OWNER_CSS = """
:root{color-scheme:dark;--bg:#080f1a;--fg:#edf5ff;--panel:#0f1b2b;--muted:#a4b6ca;
--mint:#5de8c7;--line:#293d52;--blue:#8ab5ff;--gold:#ffc675}
@media(prefers-color-scheme:light){:root{color-scheme:light;--bg:#edf3f8;--fg:#132237;
--panel:white;--muted:#475c73;--mint:#00715d;--line:#d0dce7;--blue:#3859bc;--gold:#855100}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,main{width:min(1360px,94%);margin:auto}
header,nav,.range,.legend,dl div{display:flex;gap:.8rem;align-items:center;flex-wrap:wrap}
header{padding:12px 0;margin-bottom:28px;border-bottom:1px solid var(--line)}
b{margin-right:auto;font-size:20px;letter-spacing:-.6px}
a{font-size:14px;color:var(--fg);font-weight:600;text-decoration:none;padding:12px 0}
a:hover,a:focus-visible{color:var(--mint);text-decoration:underline}
small,.badge{color:var(--mint);letter-spacing:.1em;font:600 12px ui-monospace,monospace}
h1,h2,h3{line-height:1.15;letter-spacing:-.04em;margin:5px 0}
h1{font-size:clamp(34px,4vw,56px)}
h2{font-size:26px;margin-bottom:14px}
h3{font-size:18px;margin:28px 0 10px}
nav{margin:12px 0 16px;gap:1.4rem}
nav a:last-child{margin-left:auto;color:var(--mint)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:start;gap:18px}
article{border-radius:18px;background:var(--panel);border:1px solid var(--line);
padding:clamp(14px,2.3vw,32px);min-width:0;overflow-wrap:anywhere;scroll-margin:12px}
.badge{display:inline-block;border-radius:5px;padding:6px 9px;letter-spacing:.03em;background:color-mix(in srgb,var(--mint) 10%,transparent)}
.value{font-size:clamp(30px,3.7vw,52px);font-weight:650;letter-spacing:-.045em}
.note,.range,dt,th{color:var(--muted);font-weight:400}
.note,.legend,.range{font-size:13px}
.legend{margin:18px 0 8px}
.equity,strong{color:var(--mint)}.basket{color:var(--gold)}.smallBasket{color:var(--blue)}
svg{display:block;width:100%;height:172px;background:var(--bg);border-radius:8px}
path{stroke:currentColor;stroke-width:2;fill:none}
.baseline{color:var(--line);stroke-width:1}.basket{stroke-dasharray:5 4}.smallBasket{stroke-dasharray:2 3}
.range,dl div{justify-content:space-between}
.range{margin-top:4px;font-size:12px}
dd{margin:0;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th,dl div{border-bottom:1px solid var(--line);padding:10px 0}
td,th{text-align:right}td:first-child,th:first-child{text-align:left}
td+td,th+th{padding-left:6px}
.empty{border-top:1px solid var(--line);padding-top:24px;color:var(--gold)}
@media(max-width:880px){.grid{grid-template-columns:1fr}}
@media(max-width:460px){body{font-size:14px}table{font-size:12px}header b{width:100%}nav{gap:12px}
.range{font-size:11px}svg{height:130px}td:first-child{width:5.3em}}
"""


def owner_workers(argv):
    """Build separate service-only and Access-facing sources outside the repo."""
    parser = argparse.ArgumentParser(prog="run.py owner-workers", allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    root = parser.parse_args(argv).destination.resolve()
    repo = Path(__file__).resolve().parent.parent
    if root == repo or repo in root.parents:
        parser.error("Owner builds require an external directory")
    sources = {}
    for name in (*_PAPER_MODULES, "trader/state.py"):
        path = repo / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            parser.error("Expected regular paper modules")
        sources[name] = path.read_bytes()
    import ast
    reports = [item for item in ast.parse(sources["trader/state.py"]).body
               if getattr(item, "name", None) == "owner_report"]
    if (len(reports) != 1 or not isinstance(reports[0], ast.AsyncFunctionDef)
            or [arg.arg for arg in reports[0].args.args] != ["env", "now"]
            or reports[0].args.posonlyargs or reports[0].args.kwonlyargs):
        parser.error("Integrate the reviewed private projection first")
    root.mkdir(mode=0o700, exist_ok=False)
    for name, content in sources.items():
        dest = root / "internal" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(content)
    (root / "internal/worker.py").write_bytes(_REPORT_SERVICE.encode())
    (root / "owner").mkdir()
    (root / "owner/worker.mjs").write_bytes(_owner_source().encode())
    return 0


def _owner_source():
    import base64
    import hashlib
    digest = base64.b64encode(hashlib.sha256(_OWNER_CSS.encode()).digest()).decode()
    return f"const css={json.dumps(_OWNER_CSS)},styleHash={json.dumps(digest)};\n"+_OWNER_UI


if __name__ == "__main__" and sys.argv[1:2] == ["owner-workers"]:
    raise SystemExit(owner_workers(sys.argv[2:]))


def paper_trial(argv):
    """Offline daily close input only. Do not enter the general venue runner."""
    import sqlite3
    from trader.benchmark import advance_trial, _unique_trial_fields

    parser = argparse.ArgumentParser(prog="run.py paper-trial", allow_abbrev=False)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--initialize", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent / "var" / "forward-paper"
    try:
        data = json.loads(args.snapshot.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_trial_fields)
        receipt = advance_trial(root, data, datetime.now(timezone.utc), initialize=args.initialize)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Paper trial stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, allow_nan=False))
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["paper-trial"]:
    raise SystemExit(paper_trial(sys.argv[2:]))


from dotenv import load_dotenv

from trader import config as config_module
from trader import venues as venues_module
from trader.engine import Engine, PaperRecoveryError
from trader.journal import Journal
from trader.risk import KillSwitch, OrderIntent, RiskGuard
from trader.strategies.crossover import Crossover
from trader.state import material_fingerprint
from trader.benchmark import Benchmark
from trader.tickets import EXECUTED, TicketBook
from trader.strategy import Context, PriceHistory


# Push at least this often even when nothing changed, so a stale dashboard
# means "the engine is down" rather than "the market was quiet".
HEARTBEAT_SECONDS = 3600

_last = {"fingerprint": None, "pushed_at": 0.0}


def publish(engine: Engine, destination: Path, push: bool) -> None:
    snapshot = engine.snapshot()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    if not push:
        return

    fingerprint = material_fingerprint(snapshot)
    stale = time.time() - _last["pushed_at"] > HEARTBEAT_SECONDS
    if fingerprint == _last["fingerprint"] and not stale:
        return

    root = destination.parent.parent.parent
    payload = json.dumps(snapshot, indent=2)
    try:
        # Rebuild on top of origin every time, rather than committing and
        # hoping the push lands. A commit whose push fails used to stay behind,
        # so the next failure stacked another one and the branch diverged
        # permanently - after which nothing published again until a human
        # intervened. The state file is derived and regenerated every tick, so
        # discarding local commits of it loses nothing at all.
        subprocess.run(["git", "fetch", "--quiet", "origin", "main"],
                       cwd=root, check=True, capture_output=True)
        # --mixed, not --hard. A hard reset rewrites every file in the working
        # tree, and the service runs under ProtectSystem=strict where only var,
        # site/data and .git are writable - so it fails on the first read-only
        # path and publishes nothing. --mixed moves HEAD and the index (both
        # inside .git) and leaves the working tree alone, which is all we need:
        # the only file we intend to commit is the one we are about to write.
        subprocess.run(["git", "reset", "--quiet", "--mixed", "origin/main"],
                       cwd=root, check=True, capture_output=True)

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload, encoding="utf-8")

        subprocess.run(["git", "add", str(destination)], cwd=root, check=True,
                       capture_output=True)
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root)
        if staged.returncode != 0:
            subprocess.run(
                ["git", "commit", "-m", "Publish trader state"],
                cwd=root, check=True, capture_output=True,
            )
            subprocess.run(["git", "push"], cwd=root, check=True, capture_output=True)
        _last["fingerprint"] = fingerprint
        _last["pushed_at"] = time.time()
    except subprocess.CalledProcessError as error:
        # A failed publish must never stop trading, and must never be silent.
        # The fingerprint is deliberately not updated, so the next tick retries.
        detail = (error.stderr or b"").decode(errors="replace").strip()
        print(f"publish failed (continuing): {detail}", file=sys.stderr)


def build_desk(config, journal):
    """Assemble the multi-agent desk from config. Imported lazily so the rest
    of the engine does not depend on the anthropic SDK being installed."""
    import anthropic

    from trader.desk.desk import DeskBudget, TradingDesk
    from trader.strategies.desk import DeskStrategy

    settings = config.desk
    desk = TradingDesk(
        client=anthropic.Anthropic(),
        model=settings.get("model", "claude-opus-5"),
        budget=DeskBudget(
            min_seconds_between_runs=float(settings.get("min_minutes_between_runs", 60)) * 60,
            max_runs_per_day=int(settings.get("max_runs_per_day", 24)),
        ),
        analyst_effort=settings.get("analyst_effort", "low"),
        chair_effort=settings.get("chair_effort", "high"),
        use_research=bool(settings.get("use_research", True)),
    )
    perps = None
    if settings.get("use_perp_context", True):
        from trader.adapters.perps import PerpContext

        perps = PerpContext()
    return DeskStrategy(desk, symbols=config.symbols, journal=journal, perps=perps)


def collect_prices(venue, symbols, history) -> dict[str, float]:
    """Quote every symbol, tolerating individual failures.

    One unlisted or temporarily unquotable symbol must not blind the strategy
    to the rest of the book, so failures are skipped rather than raised.
    """
    prices: dict[str, float] = {}
    for symbol in symbols:
        try:
            price = venue.last_price(symbol)
        except Exception as error:
            print(f"no price for {symbol}: {error}", file=sys.stderr)
            continue
        prices[symbol] = price
        history.record(symbol, price)
    return prices


def gate_through_tickets(book, journal, intents, prices, venue):
    """Raise a ticket for every intent, then execute only what a human approved.

    Nothing proposed on this tick can execute on this tick, by design: the gap
    between raising and approving is the whole point. Approved tickets from an
    earlier tick are picked up here, re-checked against the current price, and
    only then submitted.
    """
    for intent in intents:
        ticket = book.raise_ticket(
            symbol=intent.symbol, side=intent.side, quantity=intent.quantity,
            reference_price=intent.reference_price,
            rationale=intent.rationale or "(no rationale given)",
            strategy=intent.strategy,
        )
        message = (f"ticket {ticket.id}: {ticket.side} {ticket.quantity} "
                   f"{ticket.symbol} @ ~{ticket.reference_price} awaiting approval")
        print(message)
        journal.note(message, ticket=ticket.id)

    for ticket in book.expire_stale():
        journal.note(f"ticket {ticket.id} expired unapproved", ticket=ticket.id)

    executable, drifted = book.ready(prices)
    for ticket in drifted:
        journal.note(f"ticket {ticket.id} not executed: {ticket.note}", ticket=ticket.id)

    # Paired explicitly rather than by matching index into two lists, so a
    # ticket can never be marked executed because of a different ticket's fill.
    return [
        (
            OrderIntent(
                symbol=ticket.symbol,
                side=ticket.side,
                quantity=ticket.quantity,
                # Priced at the current market, not the price on the ticket.
                # The ticket's price only had to survive the drift check; the
                # order is sized against what the market says right now.
                reference_price=prices[ticket.symbol],
                venue=venue,
                strategy=ticket.strategy,
                rationale=ticket.rationale,
            ),
            ticket,
        )
        for ticket in executable
    ]


def tick(engine: Engine, config, strategy, history, history_path, push: bool,
         book=None) -> None:
    if engine.guard.kill_switch.engaged:
        # Still publish while halted: a dashboard that goes stale during a
        # halt is exactly when you most want to see the reason.
        print(f"HALTED: {engine.guard.kill_switch.reason()}")
        publish(engine, config.paths.publish, push)
        return

    # Prices are collected on every tick, strategy or not. History and the
    # benchmark both need to keep accruing in heartbeat mode - otherwise
    # switching a strategy on later starts it blind, and the benchmark would
    # only ever begin from whenever someone happened to enable trading.
    venue_name = "paper" if not config.is_live else "crypto"
    venue = engine.venues[venue_name]
    prices = collect_prices(venue, config.symbols, history)
    history.save(history_path)
    engine.observe_prices(prices)
    if engine.benchmark is not None and not engine.benchmark.started:
        # Bought once, on the first tick with usable prices.
        engine.benchmark.start(prices)

    if strategy is not None:
        context = Context(
            now=datetime.now(timezone.utc),
            prices=prices,
            positions=venue.positions(),
            cash=venue.cash(),
            venue=venue_name,
            history=history,
        )
        intents = strategy.decide(context)
        if book is not None:
            # Approval gate: propose now, execute only what was approved
            # earlier. The risk gate still runs afterwards either way - a
            # human saying yes does not raise a cap.
            paired = gate_through_tickets(
                book, engine.journal, intents, prices, venue_name
            )
        else:
            paired = [(intent, None) for intent in intents]

        for intent, ticket in paired:
            # Every intent still goes through the gate. Approval is not a
            # permission to exceed a cap: a human saying yes to an oversized
            # order still gets it refused here.
            fill = engine.submit(intent)
            if ticket is not None:
                book.set_status(
                    ticket.id,
                    EXECUTED if fill else "rejected",
                    "" if fill else "refused by risk limits after approval",
                )
        if book is not None:
            book.prune()

    publish(engine, config.paths.publish, push)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="one tick, then exit")
    parser.add_argument("--interval", type=int, default=300, help="seconds between ticks")
    parser.add_argument("--push", action="store_true", help="git push published state")
    parser.add_argument(
        "--strategy",
        default="none",
        choices=("none", "crossover", "desk"),
        help="none (default) publishes state only; crossover is the worked "
             "example; desk convenes the multi-agent desk (needs ANTHROPIC_API_KEY)",
    )
    args = parser.parse_args()

    load_dotenv()
    config = config_module.load()
    engine = Engine(
        venues=venues_module.build(config),
        guard=RiskGuard(config.limits, KillSwitch(config.paths.halt)),
        journal=Journal(config.paths.journal),
        benchmark=Benchmark(
            path=config.paths.journal.parent / "benchmark.json",
            starting_cash=config.paper_starting_cash,
            slippage_bps=config.paper_slippage_bps,
            fee_bps=config.paper_fee_bps,
        ),
    )

    if not config.is_live:
        engine.restore_paper()

    banner = "LIVE - real money" if config.is_live else "paper"
    print(f"trader up in {banner} mode, venues: {', '.join(sorted(engine.venues))}")
    print(f"halt with: touch {config.paths.halt}")

    strategy = None
    if args.strategy == "crossover":
        strategy = Crossover(config.symbols)
        print(f"strategy: {strategy.name} (a worked example, not a recommendation)")
    elif args.strategy == "desk":
        strategy = build_desk(config, Journal(config.paths.journal))
        print(f"strategy: desk, model {config.desk.get('model', 'claude-opus-5')}, "
              f"at most {config.desk.get('max_runs_per_day', 24)} runs/day")
    else:
        print("strategy: none - publishing state only")
    history_path = config.paths.journal.parent / "history.json"
    history = PriceHistory.load(history_path)
    if len(history):
        print(f"history: restored {len(history)} symbols from {history_path.name}")

    book = None
    require = config.desk.get("require_approval", config.is_live)
    if strategy is not None and require:
        book = TicketBook(
            path=config.paths.journal.parent / "tickets.json",
            ttl_minutes=float(config.desk.get("ticket_ttl_minutes", 30)),
            drift_tolerance_bps=float(config.desk.get("ticket_drift_bps", 100)),
        )
        print(f"approval required: tickets in {book.path}")
        print("approve with: python scripts/approve.py <TICKET-ID>")

    if args.once:
        tick(engine, config, strategy, history, history_path, args.push, book)
        return 0

    while True:
        try:
            tick(engine, config, strategy, history, history_path, args.push, book)
        except PaperRecoveryError:
            print("Paper ledger uncertain. Stop and reconcile local state.", file=sys.stderr)
            return 1
        except Exception as error:
            # One bad tick must not take the process down; the next one may
            # succeed, and a dead process publishes nothing at all.
            print(f"tick failed: {error}", file=sys.stderr)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
