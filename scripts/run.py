"""Legacy engine runner. Account snapshots stay in local var/state.json."""

from __future__ import annotations

import argparse
import json
import tempfile
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# This source is the only Worker entry point. scripts/run.py is never bundled.
_PAPER_WORKER = """from datetime import datetime, timezone
from workers import WorkerEntrypoint, fetch
from trader.benchmark import scheduled_paper
from trader.state import capture_disclosures, record_research


class Default(WorkerEntrypoint):
    async def scheduled(self, controller, *args):
        enabled = getattr(self.env, "PAPER_RESEARCH", None) == "1"
        snapshot = await capture_disclosures(self.env) if enabled else None
        try:
            await scheduled_paper(self.env, datetime.now(timezone.utc), fetch)
        except Exception:
            # Preserve the original market error even if analysis also fails.
            if enabled:
                try:
                    await record_research(self.env, datetime.now(timezone.utc), snapshot)
                except Exception:
                    pass
            raise
        if enabled:
            await record_research(self.env, datetime.now(timezone.utc), snapshot)
"""

_RESEARCH_INPUTS = r"""// Service binding only. No account state, caller SQL, URLs or date parameters.
const sql = `SELECT asset_id, symbol, utc_day, observed_at, received_at, currency,
 price, volume, market_cap FROM alchemy_history_observations
 WHERE currency='USD' AND (asset_id,symbol) IN
 (('bitcoin','BTC'),('ethereum','ETH'),('solana','SOL'),('xrp','XRP'))
 AND utc_day BETWEEN date('now','-429 days') AND date('now')
 ORDER BY utc_day, symbol LIMIT 1720`;
export default {
 async fetch(request, env) {
  const url=new URL(request.url);
  if (request.method!=="GET" || url.origin!=="https://inputs.internal" || url.search)
   return new Response(null,{status:404});
  const headers={"Cache-Control":"private, no-store"};
  try {
   if (url.pathname==="/history") {
    const rows=await env.ARCHIVE.prepare(sql).all();
    if(!rows.success || !Array.isArray(rows.results)) throw Error();
    return Response.json(rows.results,{headers});
   }
   if (!/^\/data\/(company-(?:directory|intelligence|issuer-daily)-v1|news-(?:store|universe)\/\d{4}-\d{2})\.json$/.test(url.pathname))
    return new Response(null,{status:404});
   const source=await fetch("https://stocks.nordl.dev"+url.pathname,{redirect:"error"});
   if(source.status!==200 || source.redirected) throw Error();
   const reader=source.body.getReader(), parts=[];
   let size=0;
   for (;;) {
    const {value,done}=await reader.read();
    if(done) break;
    if((size+=value.byteLength)>6000000){await reader.cancel(); throw Error()}
    parts.push(value);
   }
   return new Response(new Blob(parts),{headers});
  } catch {return new Response(null,{status:503,headers})}
 }
};"""

_PAPER_MODULES = (
    "trader/__init__.py", "trader/benchmark.py", "trader/risk.py",
    "trader/strategy.py", "trader/adapters/__init__.py", "trader/adapters/base.py",
    "trader/adapters/paper.py", "trader/strategies/__init__.py",
    "trader/strategies/crossover.py",
)


def _research_modules(repo):
    """Ship named offline definitions only. Keep quote and model clients out."""
    import ast

    modules = {
        "trader/adapters/quotes.py": {
            "_research_time", "_market_ratios", "crypto_research"},
        "trader/desk/research.py": {
            "IssuerReceipt", "_pin", "_check", "_public", "_listed_sources",
            "_daily_counts", "_snapshot_counts", "audit_issuer_snapshot"},
    }
    if b"def private_research_pass(" in (repo/"trader/strategy.py").read_bytes():
        modules["trader/adapters/quotes.py"].add("committed_crypto_inputs")
        if b"def volume_confirmations(" in (repo/"trader/adapters/quotes.py").read_bytes():
            modules["trader/adapters/quotes.py"].add("volume_confirmations")
        modules["trader/desk/research.py"].add("committed_issuer_counts")
    yield "trader/desk/__init__.py", b"# Private paper analysis\n"
    for name, allowed in modules.items():
        path = repo/name
        if path.resolve() != path or not path.is_file():
            raise ValueError("Expected local analysis")
        definitions = [node for node in ast.parse(path.read_bytes()).body
                       if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                       and node.name in allowed]
        if len(definitions) != len(allowed) or {node.name for node in definitions} != allowed:
            raise ValueError("Unexpected research definitions")
        header = "from __future__ import annotations\nimport json\n"
        if "/desk/" in name:
            header += ("from dataclasses import dataclass\nfrom datetime import date, timedelta\n"
                       "import hashlib, json, re\nfrom ..strategies.crossover import _OSLO, _utc\n"
                       "from ..strategy import _issuer_counts, _research_fields, _research_public\n")
        data = header + "\n\n".join(ast.unparse(d) for d in definitions) + "\n"
        compile(data, name, "exec")
        yield name, data.encode()



def intraday_worker(argv):
    """Export the isolated service only. No broker, daily DB, or public handler."""
    import ast
    parser = argparse.ArgumentParser(prog="run.py intraday-worker", allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    repo = Path(__file__).resolve().parent.parent
    dest = parser.parse_args(argv).destination.resolve()
    if dest == repo or repo in dest.parents:
        parser.error("Use a new directory outside this repository")
    sources = {}
    for name in ("trader/__init__.py", "trader/risk.py", "trader/strategy.py",
                 "trader/adapters/__init__.py", "trader/adapters/base.py",
                 "trader/adapters/paper.py", "trader/adapters/quotes.py"):
        path = repo/name
        if not path.is_file() or path.resolve() != path:
            raise ValueError("Expected regular module")
        code = path.read_bytes()
        if name.endswith("/quotes.py"):
            allowed = {"_alchemy_marks", "intraday_tick"}
            parts = [n for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name in allowed]
            if len(parts) != 2 or {n.name for n in parts} != allowed:
                raise ValueError("Unexpected quote module")
            code = ("import json\n" + "\n".join(ast.unparse(n) for n in parts)).encode()
        sources[name] = code
    sources["worker.py"] = b"""import json
from datetime import datetime, timezone
from workers import WorkerEntrypoint, Response
from trader.adapters.quotes import intraday_tick
from trader.strategy import intraday_report


class Default(WorkerEntrypoint):
    async def scheduled(self, controller, *args):
        result = await intraday_tick(self.env, lambda: datetime.now(timezone.utc))
        if result not in ('recorded', 'idle', 'checked'):
            raise RuntimeError("Paper observations unavailable")

    async def fetch(self, request):
        headers = {"Cache-Control":"private, no-store", "Content-Type":"application/json"}
        if request.method != "GET" or request.url != "https://intraday.internal/report":
            return Response("{}", status=404, headers=headers)
        try:
            sql = "SELECT checkpoint FROM intraday WHERE id=1 AND mode='paper' AND status='recorded'"
            raw = await self.env.INTRADAY_DB.prepare(sql).first("checkpoint")
            if not isinstance(raw, str):
                return Response("{}", status=503, headers=headers)
            report = intraday_report(json.loads(raw))
            age = datetime.now(timezone.utc) - datetime.fromisoformat(report["as_of"])
            if 0 <= age.total_seconds() <= 300:
                return Response(json.dumps(report, allow_nan=False), headers=headers)
        except Exception:
            pass
        return Response("{}", status=503, headers=headers)
"""
    for name, code in sources.items():
        compile(code, name, "exec")
    dest.mkdir(mode=0o700, exist_ok=False)
    for name, code in sources.items():
        (dest/name).parent.mkdir(parents=True, exist_ok=True)
        (dest/name).write_bytes(code)
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["intraday-worker"]:
    raise SystemExit(intraday_worker(sys.argv[2:]))

def paper_worker(argv):
    """Create a fresh source directory offline. No cloud access or live adapters."""
    parser = argparse.ArgumentParser(prog="run.py paper-worker", allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args(argv).destination.resolve()
    repo = Path(__file__).resolve().parent.parent
    if target == repo or repo in target.parents:
        parser.error("Use a new directory outside this repository")
    sources = {}
    for name in (*_PAPER_MODULES, "trader/state.py"):
        path = repo / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            parser.error("Expected a regular paper module")
        sources[name] = path.read_bytes()
    sources.update(_research_modules(repo))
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
_OSLO_CLOSE_INPUTS = r"""// No routes or public URL. Only the daily worker may call this service,
// after its unique D1 attempt claim. No caller-supplied symbols or dates.
const pilots={EQNR:"NO0010096985",DNB:"NO0010161896",MOWI:"NO0003054108",TEL:"NO0010063308",ORK:"NO0003733800"};
const holidays=new Set(["2026-12-24","2026-12-25","2026-12-31","2027-01-01",
  "2027-03-25","2027-03-26","2027-03-29","2027-05-06","2027-05-17","2027-12-24","2027-12-31"]);
const check=x=>{if(!x)throw Error("Unavailable")};
function sessions(){
  const now=Date.now();
  const summer=now>=Date.parse("2027-03-28T01:00Z") && now<Date.parse("2027-10-31T01:00Z");
  const today=new Date(now+(summer?7200000:3600000)).toISOString().slice(0,10);
  check(today>="2026-12-29" && today<="2027-12-31");
  const days=[];
  for(let d=new Date("2026-11-13T00:00Z");d.toISOString().slice(0,10)<today;d.setUTCDate(d.getUTCDate()+1)){
    const day=d.toISOString().slice(0,10);
    if(d.getUTCDay()%6 && !holidays.has(day)) days.push(day);
  }
  check(days.length>=30);
  return days.slice(-30);
}
function parse(text,isin,days){
  const lines=text.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  const unquote=s=>s.replace(/^"(.*)"$/,"$1");
  check(unquote(lines[2])===isin && lines[3].split(";").map(unquote).join(";")===
    "Date;Open;High;Low;Last;Close;Number of Shares;Number of Trades;Turnover;vwap");
  const seen=new Set(), marks=new Map();
  for(const line of lines.slice(4)){
    const f=line.split(";");
    const [,dd,mm,yyyy]=/^(\d\d)\/(\d\d)\/(\d{4})$/.exec(f[0])||[];
    const day=yyyy+"-"+mm+"-"+dd;
    check(new Date(day+"T00:00Z").toISOString().slice(0,10)===day);
    if(day<days[0]||day>days.at(-1))continue;
    check(!seen.has(day)&&f.length===10);
    seen.add(day);
    if(holidays.has(day)){
      check(f.slice(1).join(";")==="-;-;-;-;-;0;0;0;-" ||
        (f.slice(1,5).concat(f.slice(6)).every(s=>/^0+(?:[.,]0+)?$/.test(s)) && /^\d+(?:[.,]\d+)?$/.test(f[5])));
      continue;
    }
    check(days.includes(day));
    const [open,high,low,close]=[1,2,3,5].map(i=>{
      check(/^\d+(?:\.\d+)?$/.test(f[i]));
      const n=Number(f[i]);check(n>0&&n<1e12);return n;
    });
    check(low<=Math.min(open,close)&&Math.max(open,close)<=high);
    marks.set(day,close);
  }
  check(marks.size===30);
  return days.map(date=>({date,close:marks.get(date)}));
}
async function source(symbol,isin,days,signal){
  const sourceUrl="https://live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/"+isin+
    "-XOSL?format=csv&decimal_separator=.&date_form=d/m/Y&op=&adjusted=&base100=&startDate="+days[0]+"&endDate="+days.at(-1);
  const r=await fetch(sourceUrl,{signal,redirect:"error",cache:"no-store",
    headers:{Accept:"text/csv","User-Agent":"Nordl Stockwatch (+https://stocks.nordl.dev/)"}});
  check(r.status===200&&!r.redirected&&r.url===sourceUrl);
  const reader=r.body.getReader(), decoder=new TextDecoder("utf-8",{fatal:true});
  let size=0,text="";
  for(;;){
    const {done,value}=await reader.read();
    if(done)break;
    size+=value.byteLength;
    if(size>524288){await reader.cancel();throw Error("size")}
    text+=decoder.decode(value,{stream:true});
  }
  return {listingId:"ref:XOSL:"+symbol,isin,mic:"XOSL",currency:"NOK",sourceUrl,
    retrievedAt:new Date().toISOString(),observations:parse(text+decoder.decode(),isin,days)};
}
export default {
  async fetch(request){
    if(request.method!=="GET"||request.url!=="https://stock.internal/v1/xosl/closes")return new Response(null,{status:404});
    const abort=new AbortController(), timeout=setTimeout(()=>abort.abort(),13000);
    try{
      const days=sessions(),listings=[];
      for(const [symbol,isin] of Object.entries(pilots)){
        if(listings.length)await new Promise(resolve=>setTimeout(resolve,500));
        listings.push(await source(symbol,isin,days,abort.signal));
      }
      const raw=JSON.stringify({schemaVersion:1,basis:"official_close",source:"Euronext",listings});
      const digest=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(raw));
      const receipt_sha256=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");
      return Response.json({raw,receipt_sha256},{headers:{"Cache-Control":"private, no-store"}});
    }catch{return new Response(null,{status:503})}
    finally{clearTimeout(timeout)}
  }
};
"""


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
function utcStamp(value) {
  check(typeof value==="string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)$/.test(value));
  day(value.slice(0,10));
  const stamp=new Date(value).toISOString().slice(0,19);
  check(stamp===value.slice(0,19));
  return stamp.replace("T"," ")+" UTC";
}
function pendingRule(b,c) {
  if(c==="NOK" && b.basis==="official_close"){
    return (b.nextSession?"Next session to check: "+day(b.nextSession)+". ":"Waiting for another verified session. ")+
      "Orders need a later official close. Orders must precede 14:00 Oslo time, or noon on 24 March 2027.";
  }
  if (!b.nextSession) return c==="NOK"?"Waiting for the next verified Oslo session.":
    "Waiting for the next completed daily close.";
  const next=day(b.nextSession);
  check(next>b.session);
  if(c==="NOK") return "Next Oslo session · "+next+
    ". Each order needs a verified last trade after its decision. Earlier trades leave it pending.";
  const end=new Date(next+"T00:00:00Z");
  check(end.getTime()===Date.parse(b.session+"T00:00:00Z")+86400000);
  end.setUTCDate(end.getUTCDate()+1);
  return "Waiting for the "+next+" daily close. The next run can use it after "+
    end.toISOString().slice(0,10)+" 00:00 UTC once verified. Risk checks still apply.";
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
function research(b,c) {
  const absent='<p class="note">Waiting for verified research for this session.</p>';
  if (!b?.session || !["warming","active","halted"].includes(b.status)) return "";
  try {
    const r=b.research;
    if(!r || r.session!==b.session || r.status!==b.status) return absent;
    const rate=x=>{check(Number.isFinite(x));return x.toFixed(2)+"%"};
    const count=x=>{check(Number.isSafeInteger(x)&&x>=0);return x};
    let html="";
    if(c==="USD") {
      const t=r.trends;
      check(t.through===b.session);
      const rows=["BTC","ETH","SOL","XRP"].map(s=>{
        const a=t.assets[s];
        return [s,rate(a.trend_pct),a.relative_volume==null?"—":amount(a.relative_volume).toFixed(2)+"×",
                a.turnover_pct==null?"—":rate(amount(a.turnover_pct))];
      });
      html='<h3>Market activity</h3>'+table(["Asset","Trend","Volume","Vol / cap"],rows)+
        '<p class="note">10-day average vs 30-day average. Volume vs the previous 20 days. Vol / cap is daily volume divided by market cap. Alchemy · USD.</p>'+
        '<p>'+count(r.timelyDays)+' consecutive timely closes · 30 for warm-up, then 2 to start comparing</p>';
    } else {
      const d=r.disclosures;
      html='<h3>Company disclosures</h3><p class="note">'+(d?.status==="verified"?
        count(d.events)+' verified events across '+count(d.matched)+' matching listings in the seven-day snapshot.':
        'No complete verified snapshot at decision time. News coverage unknown.')+'</p>';
    }
    if(c==='USD') html+='<p class="note">The simulation stops at a 5% drawdown from peak equity, including losses on open positions.</p>';
    const test=r.comparison;
    html+='<h3>Strategy comparison</h3>';
    if(test.status!=="ready") return html+'<p class="note">'+(test.status==="insufficient"?
       'Building history. '+count(test.sessions)+' comparison sessions.':
       'Waiting for complete time-stamped prices.')+'</p>';
    const rules=[["sma_10_30","Trend"],["momentum_20","Momentum"],["breakout_20_10","Breakout"]];
    const extra=test.volume_shadow;
    if(c==="USD" && extra?.status==="ready" &&
        [extra.net_pct,extra.stress_pct,extra.drawdown_pct].every(Number.isFinite))
      rules.push(["volume_shadow","Trend + volume"]);
    else if(c==="USD") html+='<p class="note">Volume comparison awaiting complete evidence.</p>';
    return html+table(["Rule","Net","2× costs","Drawdown"],rules.map(([k,name])=>{
      const a=k==="volume_shadow"?extra:test.rules[k];return [name,rate(a.net_pct),rate(a.stress_pct),rate(a.drawdown_pct)];
    }))+'<p class="note">'+count(test.sessions)+' simulated sessions · simplified costs. '+
       (test.insufficient_history?'Short sample. ':'')+'Research only. No automatic strategy changes.</p>';
  } catch {return absent}
}
// Only the private binding can supply an intraday projection. Never display raw service errors.
function fields(record,names) {
  check(record && typeof record==="object" && !Array.isArray(record) &&
    Object.keys(record).length===names.length && names.every(k=>Object.hasOwn(record,k)));
}
function instant(value) {
  utcStamp(value);
  const micros=Date.parse(value)*1000+Number((value.split(".")[1]?.match(/^\d+/)?.[0]||"").padEnd(6,"0").slice(3));
  check(Number.isSafeInteger(micros));
  return micros;
}
const minute=60000000;
function intradayBook(b,interval,at) {
  fields(b,["interval_minutes","rule","cash","equity","holdings","pending","outcomes","readiness",
    "halted","reason","total_fills","total_fees","total_slippage"]);
  const fast=interval===15, target=fast?30:21;
  check(b.interval_minutes===interval && b.rule===(fast?"sma_10_30":"momentum_20"));
  fields(b.readiness,symbols.USD);
  check(Object.values(b.readiness).every(n=>Number.isInteger(n)&&n>=0&&n<=30));
  const ready=symbols.USD.filter(s=>b.readiness[s]>=target).length;
  check(b.holdings && typeof b.holdings==="object" && !Array.isArray(b.holdings));
  const held=Object.keys(b.holdings);
  check(held.every(s=>symbols.USD.includes(s) && amount(b.holdings[s])>0));
  check(amount(b.equity)>=amount(b.cash) && b.equity<1e15 && (held.length>0 || b.equity===b.cash));
  check(typeof b.halted==="boolean" && (b.halted?["5% peak drawdown","Daily loss limit"].includes(b.reason):b.reason===null));
  check(Array.isArray(b.pending) && b.pending.length<=(b.halted?0:4) && Array.isArray(b.outcomes) && b.outcomes.length<=20);
  check(Number.isSafeInteger(b.total_fills) && b.total_fills>=0);
  const ids=new Set(), orders=["id","symbol","side","quantity","decision_at","expires_at"];
  const pending=new Set();
  let fills=0,fees=0,slip=0;
  function ticket(o,open) {
    const filled=!open && o.status==="filled";
    const reason=!open && ["rejected","halted"].includes(o.status);
    fields(o,open?orders:[...orders,"status","resolved_at",
      ...(filled?["observed_at","price","fee","slippage"]:reason?["reason"]:[])]);
    const decision=instant(o.decision_at),expiry=instant(o.expires_at);
    check(symbols.USD.includes(o.symbol) && ["buy","sell"].includes(o.side) && amount(o.quantity)>0);
    check(decision<=at && expiry===decision+5*minute && typeof o.id==="string");
    check(o.id.startsWith(b.rule+":"+o.symbol+":")&&!ids.has(o.id));
    ids.add(o.id);
    const label=(o.side==="buy"?"Buy ":"Sell ")+o.symbol.split("/")[0];
    const units=o.quantity.toLocaleString("en-US",{maximumFractionDigits:8});
    if(open){
      check(!pending.has(o.symbol) && b.readiness[o.symbol]>=target && expiry>at);
      pending.add(o.symbol);
      return [label+" · "+units,utcStamp(o.decision_at),utcStamp(o.expires_at)];
    }
    const resolved=instant(o.resolved_at);
    check(decision<=resolved && resolved<=at && (o.status==="expired"?resolved>=expiry:resolved<expiry));
    if(filled){
      check(decision<instant(o.observed_at) && instant(o.observed_at)<=resolved && amount(o.price)>0);
      fills++; fees+=amount(o.fee); slip+=amount(o.slippage);
    } else if(reason) {
      check(o.status==="rejected"?o.reason==="Risk limit":["5% peak drawdown","Daily loss limit"].includes(o.reason));
    } else check(o.status==="expired");
    return [label+" · "+units,utcStamp(o.resolved_at),filled?
      "Filled at $"+cash(o.price)+" · Fee $"+cash(o.fee):reason?o.reason:"Expired"];
  }
  const waiting=b.pending.map(o=>ticket(o,true));
  const recent=b.outcomes.map(o=>ticket(o,false)).reverse();
  check(fills<=b.total_fills && fees<=amount(b.total_fees)+1e-7 && slip<=amount(b.total_slippage)+1e-7);
  const title=fast?"15 min":"Hourly";
  const state=b.halted?"Risk stop":ready===4?"Tracking":ready?"Partially ready":"Building history";
  const badge=title+" · "+state;
  const activity=b.halted?b.reason+". Orders stopped.":waiting.length?
    "Waiting for a fresh quote after the decision. Orders expire after five minutes.":
    ready<4?"Each asset needs "+target+" completed bars before a signal.":"Waiting for the next signal.";
  const show=b.total_fills>0;
  const html=`<article><h3>${title} · ${fast?"10/30 trend":"20-bar momentum"}</h3>
    <span class="badge">${state}</span>
    <div class="brief${b.halted?" warning":""}">${activity}</div>
    ${show?'<div class="value">'+cash(b.equity)+' <small>USD</small></div><strong>'+
      pct((b.equity/100000-1)*100)+'</strong> net since start':'<p>No simulated fills yet.</p>'}
    <dl class="focus">${metric("Fills",b.total_fills)}${metric("Fees · USD",cash(b.total_fees))}
      ${metric("Slippage · USD",cash(b.total_slippage))}</dl>
    ${waiting.length?table(["Pending","Decision","Expires"],waiting):""}
    <details${ready<4?" open":""}><summary>Ready · ${ready} of 4 assets</summary>
      ${table(["Asset","Completed bars","Held"],symbols.USD.map(s=>[s.split("/")[0],
        Math.min(target,b.readiness[s])+" / "+target,(b.holdings[s]??0).toLocaleString("en-US",{maximumFractionDigits:8})]))}</details>
    ${recent.length?'<h4>Recent orders · newest first</h4>'+table(["Order","Resolved","Outcome"],recent):""}
    </article>`;
  return {html,badge};
}
function intradayView(data) {
  fields(data,["version","mode","currency","as_of","observed","books"]);
  check(data.version===1 && data.mode==="paper" && data.currency==="USD" && Array.isArray(data.books) && data.books.length===2);
  const at=instant(data.as_of),age=Date.now()*1000-at;
  fields(data.observed,symbols.USD);
  const lags=Object.values(data.observed).map(t=>at-instant(t));
  check(lags.every(dt=>dt>=0&&dt<=2*minute) && age>=0);
  if(age>5*minute) return noIntraday("Data overdue");
  const views=[intradayBook(data.books[0],15,at),intradayBook(data.books[1],60,at)];
  return {verified:true,badges:views.map(x=>x.badge),
    html:`<p class="note">Updated ${utcStamp(data.as_of)} · Oldest quote ${Math.ceil(Math.max(...lags)/1e6)}s before update.
      Independent simulations start with 100,000 USD each. Quoted prices are estimates.</p>
      <div class="grid">${views.map(x=>x.html).join("")}</div>`};
}
function noIntraday(status){
  return {verified:false,badges:["15 min","Hourly"].map(s=>s+" · "+status),
    html:'<p class="note">'+status+'. Waiting for verified intraday prices and results.</p>'};
}
async function readIntraday(service) {
  if (!service) return noIntraday("Not connected");
  const controller=new AbortController();
  let timer;
  const load=async()=>{
    const r=await service.fetch("https://intraday.internal/report",
      {method:"GET",redirect:"error",signal:controller.signal});
    check(r.status===200 && !r.redirected && /^application\/json(?:;|$)/i.test(r.headers.get("content-type")));
    const text=await r.text();
    check(text.length<=65536);
    return intradayView(JSON.parse(text));
  };
  try {
    return await Promise.race([load(),new Promise((_,reject)=>{
      timer=setTimeout(()=>{controller.abort();reject(Error())},1000);
    })]);
  } catch {return noIntraday("Report unavailable")}
  finally {clearTimeout(timer)}
}

function body(b,c,fast) {
  check(b?.currency===c && statusNames.has(b.status));
  const status=`<span class="badge">${c==="USD"?"Daily · ":""}${statusNames.get(b.status)}</span>`;
  const badge=c==="USD"?'<div class="cadence">'+status+
    fast.badges.map(label=>'<span>'+label+'</span>').join("")+'</div>':status;
  const symbol=s=>{check(symbols[c].includes(s)); return s.split("/")[0]};
  const qty=q=>amount(q).toLocaleString("en-US",{maximumFractionDigits:8});
  const side=s=>{check(s==="buy"||s==="sell");return s==="buy"?"Buy":"Sell"};
  const rule=c==="USD"?"Completed daily USD closes · 10/30-day trend":b.basis==="official_close"?"Oslo official closes / 10- and 30-session trend":b.basis!=="unadjusted_last_trade"?"Oslo stocks":"Oslo last trades · 10/30-session trend";
  const universe=symbols[c].map(symbol).join(" · ");
  const intro=`${badge}<p class="note">${rule}</p><p>${universe}</p>`;
  if (!["warming","active","halted"].includes(b.status))
    return intro+'<div class="brief warning">'+({
      inactive:"Waiting for a verified private data connection.",
      waiting:"The first eligible session has yet to be recorded.",
      stale:"Waiting for a fresh session. Previous balances are hidden.",
      paused:"The simulation is paused. Review the ledger before resuming.",
      incomplete:"A required session is missing. The gap must be verified."
    }[b.status]??"No verified result to display.")+' Performance is unknown.</div>';
  const stamp=utcStamp(b.observedAt);
  const updated=`<p class="note">Session ${day(b.session)} · Recorded ${stamp}</p>`;
  if(b.status==="warming") {
    check(c==="NOK" && b.readiness.length===5);
    check(new Set(b.readiness.map(r=>symbol(r.symbol))).size===5 &&
          b.readiness.every(r=>Number.isInteger(r.sessions)&&r.sessions>=0&&r.sessions<=30));
    const shortest=Math.min(...b.readiness.map(r=>r.sessions));
    return intro+updated+'<div class="brief">Shortest verified history · '+shortest+
      ' / 30 sessions<p class="note">At least '+(30-shortest)+' more eligible sessions needed.</p></div>'+"<h3>Eligible history</h3>"+table(["Listing","Sessions"],
      b.readiness.map(r=>[symbol(r.symbol),amount(r.sessions)+" / 30"]))+
      '<p class="note">All five listings need 30 consecutive sessions before orders can start.</p>';
  }
  check(b.start===100000 && b.sessions===b.history.length && b.sessions>0 &&
    b.history.at(-1).day===b.session && b.history.at(-1).equity===b.equity);
  const tickets=(orders,filled)=>table(
    filled?["Filled","Order","Units","Fee"]:["Decision","Order","Units"],
    [...orders].reverse().map(o=>{
      const label=side(o.side)+" "+symbol(o.symbol);
      if(filled) return [day(o.day),label,qty(o.quantity),cash(o.fee)];
      const signal=day(o.day);
      check(signal<=b.session);
      const at=o.decisionAt??(signal===b.session?b.observedAt:null);
      const time=at==null?"Time unavailable":utcStamp(at);
      if (at!=null) check(Date.parse(at)<=Date.parse(b.observedAt));
      return [time+'<br><span class="note">Signal · '+signal+'</span>',label,qty(o.quantity)];
    }),filled?"No simulated fills yet.":"No pending orders.");
  check([b.pending,b.fills,b.signals,b.holdings,b.history].every(Array.isArray));
  const signals=b.signals.map(s=>[symbol(s.symbol),s.action==="hold"?"No new order":side(s.action),
    qty(b.holdings.find(h=>h.symbol===s.symbol)?.quantity??0)]);
  if (b.status==="halted") for(const h of b.holdings) signals.push([symbol(h.symbol),"Stopped",qty(h.quantity)]);
  const stop=b.status==="halted";
  check(!stop || b.pending.length===0);
  const rejected=b.riskRejected??[];
  check(Array.isArray(rejected) && (!rejected.length || c==="USD"));
  const warning=rejected.length?'<div class="brief warning">Risk checks rejected '+
    rejected.map(symbol).join(", ")+' this session. Those orders did not fill.</div>':"";
  const next=stop?"Risk stop engaged. New decisions are blocked until review.":
    b.pending.length?pendingRule(b,c)+" Pending orders have not filled.":
    rejected.length?"No orders pending.":
    b.fills.length?"No orders pending. Positions are checked at the next eligible session.":
    "No simulated fills yet. Waiting for an entry signal.";
  const last=b.history.at(-1);
  const gap=value=>value==null?"Waiting":pct((b.equity-amount(value))/b.start*100).replace("%"," pp");
  const compare=c==="USD"?metric("vs 2% per asset",gap(last.smallBasket)):"";
  const prefix=c==="NOK"?"vs Oslo basket":"vs full basket";
  const preview=b.pending.map(o=>side(o.side)+" "+symbol(o.symbol)).join(" · ");
  const stockBasis=c==="NOK" && b.basis==="official_close"?
    '<p class="note">Simulated at official closes. Only later eligible sessions can fill an order.</p>':"";
  return `${badge}${stockBasis}${updated}${warning}
    <div class="brief${stop?" warning":""}">${preview||next}${preview?'<p class="note">'+next+'</p>':""}</div>
    <div class="value">${cash(b.equity)} <small>${c}</small></div>
    <strong>${pct((b.equity/b.start-1)*100)} net</strong> · ${b.sessions} decision${b.sessions===1?"":"s"}
    <dl class="focus">${metric("Net gain / loss",(b.equity<b.start?"−":"+")+cash(Math.abs(b.equity-b.start)))}
    ${compare}${metric(prefix,gap(last.basket))}</dl>
    <p class="note">Differences in percentage points (pp) use the same starting cash.${c==="NOK"?" The Oslo basket buys whole shares and retains unused cash.":""}</p>
    ${chart(b.history,b.start)}
    <details><summary>Session history · newest first</summary>${table(["Session","Equity","Net return"],
      [...b.history].reverse().map(r=>[day(r.day),cash(r.equity),pct((r.equity/b.start-1)*100)]))}</details>
    <dl>${metric("Cash",cash(b.cash))}${metric("Maximum drawdown",amount(b.drawdownPct).toFixed(3)+"%")}
    ${metric("Estimated slippage",cash(Math.max(0,amount(b.costs)-amount(b.fees))))}
    ${metric("Fees",cash(b.fees))}${metric("Total costs incl. slippage",cash(b.costs))}</dl>
    <h3>Pending · ${b.pending.length}</h3>${tickets(b.pending,false)}
    <h3>Simulated fills · ${b.fills.length}</h3>${tickets(b.fills,true)}
    <h3>Signals and positions</h3>${table(["Asset","Decision","Held"],signals,"Signals stopped.")}
    <p class="note">${rule}. New entries target 2% of cash. Orders wait for a later eligible price.</p>`;
}
function book(name,b,c,fast) {
  let content;
  try {content=body(b,c,fast)+research(b,c)} catch {content='<p class="empty">Report failed verification.</p>'}
  return `<article id="${c}"><h2>${name} <small>${c}</small></h2>${content}</article>`;
}
function page(data,fast) {
  return `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Private paper desk · Nordl Trader</title><style>${css}</style>
  <header><b>NORDL <small>TRADER</small></b><a href="https://trader.nordl.dev/">Public lab</a>
  <a href="/cdn-cgi/access/logout">Sign out</a></header><main>
  <small>OWNER ONLY · SIMULATION</small><h1>Paper portfolios</h1>
  <nav><a href="#fast">Intraday crypto</a><a href="#USD">Daily crypto</a><a href="#NOK">Oslo stocks</a><a href="/">Refresh</a></nav>
  <section id="fast"><h2>Intraday crypto</h2>${fast.html}</section>
  <div class="grid">${book("Crypto",data.crypto,"USD",fast)}${book("Oslo stocks",data.stocks,"NOK",fast)}</div>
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
    const daily=async()=>{
      const report=await env.REPORT.fetch("https://report.internal/books",{redirect:"error"});
      if(report.status!==200||report.redirected) throw Error();
      return await report.json();
    };
    const [data,fast]=await Promise.all([daily().catch(()=>null),readIntraday(env.INTRADAY)]);
    if (!data && !fast.verified) return reply("Private report unavailable",503);
    return reply(page(data??{crypto:{status:"unavailable",currency:"USD"},
      stocks:{status:"unavailable",currency:"NOK"}},fast));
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
#fast{margin:24px 0}
#fast h3{margin-top:0;font-size:22px}
#fast th,#fast td{width:33%}
#fast td{vertical-align:top}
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
.brief{margin:16px 0;padding:14px 16px;border-radius:10px;background:var(--bg);border-left:3px solid var(--mint)}
.brief.warning{border-color:var(--gold)}
.brief p{margin:4px 0 0}
.cadence{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 14px;color:var(--muted);font-size:13px}
.cadence span:not(.badge){border:1px solid var(--line);border-radius:6px;padding:5px 9px}
.focus{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr));gap:12px;margin:16px 0}
.focus div{display:block;border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.focus dt{font-size:13px}
.focus dd{font-size:18px}
details{margin:16px 0}
summary{cursor:pointer;color:var(--blue);padding:10px 0}
summary:focus-visible{outline:2px solid var(--mint)}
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
    (root / "inputs").mkdir()
    (root / "inputs/worker.mjs").write_bytes(_RESEARCH_INPUTS.encode())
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
from trader.engine import Engine, PaperRecoveryError
from trader.journal import Journal
from trader.risk import KillSwitch, OrderIntent, RiskGuard
from trader.strategies.crossover import Crossover
from trader.benchmark import Benchmark
from trader.tickets import EXECUTED, TicketBook
from trader.strategy import Context, PriceHistory


def publish(engine: Engine, destination: Path, push: bool) -> None:
    """Save locally. The legacy push argument has no effect."""
    target = config_module.private_snapshot(destination)
    payload = json.dumps(engine.snapshot(), indent=2, allow_nan=False)
    target.parent.mkdir(mode=0o700, exist_ok=True)
    config_module.private_snapshot(target)
    output = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=target.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(payload)
        temporary.replace(config_module.private_snapshot(target))
    finally:
        temporary.unlink(missing_ok=True)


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
        # Still save while halted: a dashboard that goes stale during a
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
    parser.add_argument("--push", action="store_true", help="deprecated, ignored. Snapshots stay local")
    parser.add_argument(
        "--strategy",
        default="none",
        choices=("none", "crossover", "desk"),
        help="none (default) saves local state only; crossover is the worked "
             "example; desk convenes the multi-agent desk (needs ANTHROPIC_API_KEY)",
    )
    args = parser.parse_args()

    load_dotenv()
    config = config_module.load()
    from trader import venues as venues_module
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
        print("strategy: none - saving local state only")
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
            # succeed, and a dead process saves nothing at all.
            print(f"tick failed: {error}", file=sys.stderr)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
