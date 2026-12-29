"""The research seat: the only one that can see outside the price series.

This exists because of a specific observation. Given nothing but forty price
points, the desk correctly and repeatedly concluded there was nothing to
trade - not out of caution, but because that is the only conclusion available
from that data. A desk that can only see prices can only ever say the prices
are flat.

Deliberately a separate, unstructured call rather than a tool on one of the
existing seats:

  - Server-side tools and structured output interact in ways that are easy to
    get subtly wrong, and a malformed research call must not take a working
    decision down with it.
  - The result is prose that every other seat reads. One search, four readers.
  - It degrades to nothing. If the search fails, is rate limited, or returns
    junk, the desk runs exactly as it did before with an empty brief. Research
    is an input, not a dependency.

A caution that belongs next to the code rather than in a README: adding news
does not add edge. A model reading headlines is not a model that knows what
happens next, and a confident narrative built on a fresh article is still a
narrative. What this buys is that the desk is reasoning about the world rather
than about forty numbers - which is a precondition for a useful opinion, not a
substitute for one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
import re

from ..strategies.crossover import _OSLO, _utc
from ..strategy import _issuer_counts, _research_fields, _research_public

# The modern variant carries dynamic filtering and needs Opus 4.6+ / Sonnet
# 4.6+. Everything older, Haiku 4.5 included, takes the basic one. Sending the
# wrong variant is a hard error rather than a downgrade.
MODERN_SEARCH = "web_search_20260209"
BASIC_SEARCH = "web_search_20250305"

# Each search costs tokens on the way back in. Three is enough for a handful
# of symbols and bounded enough that a chatty run cannot run up a bill.
MAX_SEARCHES = 3

RESEARCH_BRIEF = """
You are the research seat on a small trading desk. You are the only seat that
can see anything beyond the price series, so the rest of the desk depends on
you for context it otherwise does not have.

Search for recent, material news about the assets named below. Material means
something that plausibly changes what an asset is worth: a protocol upgrade,
an exchange listing or delisting, a regulatory decision, a hack, a large
liquidation, an ETF flow, a macro print that moves risk assets broadly.

What to report, in plain prose, under 300 words total:

  - Only what you actually found. If a search returns nothing material about
    an asset, say "nothing material found" for it. Do not fill the space.
  - The date of anything you cite. A three-week-old story is background, not
    news, and the desk needs to be able to tell the difference.
  - Where the market already knows. If something is widely reported it is
    probably in the price, and saying so is more useful than repeating it.

What not to do:

  - Do not give a view on whether to buy or sell. That is not your seat. Report
    what happened; the analysts and the chair decide what it means.
  - Do not speculate beyond your sources, and never present a guess as a
    finding. "Nothing material found" is a good answer and is often the true
    one.
  - Do not reason from anything you remember rather than found. Your training
    data is old and this desk is trading now.
""".strip()


def search_tool(model: str) -> dict:
    from .desk import supports_adaptive_thinking

    variant = MODERN_SEARCH if supports_adaptive_thinking(model) else BASIC_SEARCH
    return {"type": variant, "name": "web_search", "max_uses": MAX_SEARCHES}


def gather(client, model: str, symbols) -> str:
    """Return a research brief, or an empty string if anything goes wrong.

    Never raises. The desk has run without research since it was built and
    must keep being able to.
    """
    assets = ", ".join(symbols)
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1500,
            system=RESEARCH_BRIEF,
            tools=[search_tool(model)],
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Assets: {assets}\n\n"
                        "Search for material news from the last few days and "
                        "report what you find."
                    ),
                }
            ],
        )
    except Exception as error:
        print(f"research seat unavailable: {error}")
        return ""

    if getattr(response, "stop_reason", None) == "refusal":
        return ""

    # Server tool failures arrive as a 200 with an error object in the result
    # block rather than as an exception, so the text blocks are what matter -
    # if the search failed, the model simply has less to say.
    parts = [
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text" and getattr(block, "text", "").strip()
    ]
    return "\n\n".join(parts).strip()


# Offline audit only. This code never calls the research seat or an order adapter.
@dataclass(frozen=True)
class IssuerReceipt:
    """Independent archive pins. Never create these from the candidate evidence.

    The control pin covers the original paper decision. The snapshot pin covers
    [first full capture time, directory, feed], including the source digests.
    Both use compact, sorted JSON. Trust in the archive is a caller requirement.
    """
    decision_sha256: str
    captured_at: str
    snapshot_sha256: str


def _pin(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _check(ok):
    if not ok:
        raise ValueError("Incomplete issuer evidence")


def _public(record):
    return _research_public(record) and record.get("truncated", False) is False


def _listed_sources(feed, sources, start, seen):
    months = {start.isoformat()[:7], seen.date().isoformat()[:7]}
    for month in months:
        for prefix in ("news-store", "news-universe"):
            rel = f"{prefix}/{month}.json"
            meta, raw = feed["inputs"][rel], sources[rel]
            _check(meta["status"] == "available" and type(raw) is bytes
                   and _public({k: v for k, v in meta.items() if k != "status"})
                   and hashlib.sha256(raw).hexdigest() == meta["sha256"])
            if meta.get("sourceDate") is not None:
                _check(date.fromisoformat(meta["sourceDate"]) <= seen.date())
            doc = json.loads(raw, object_pairs_hook=_research_fields)
            _check(_public(doc) and type(doc["items"]) is list)
            yield rel, doc["items"]


def _daily_counts(feed, sources, start, seen, listings, signals):
    """Accept the compact proof only with the independently captured v1 digest.

    Stockwatch verifies the source rows before projection. Cross-check every
    listed disclosure against the index, including issuers outside the pilot.
    Unlisted evidence cannot count towards Oslo coverage.
    """
    name = "company-issuer-daily-v1.json"
    _check(set(sources) == {name})
    raw = sources[name]
    _check(type(raw) is bytes and len(raw) <= 950000
           and hashlib.sha256(raw).hexdigest() == feed["issuerDailySha256"])
    proof = json.loads(raw, object_pairs_hook=_research_fields)
    _check(_public(proof) and proof["truncated"] is False and type(proof["days"]) is list
           and len(proof["days"]) == 7)
    for k in ("schema", "generation", "payloadHash", "fromDate", "throughDate"):
        _check(type(proof[k]) is type(feed[k]) and proof[k] == feed[k])
    indexed, ids, locations, counts = {}, set(), set(), {}
    for item in feed["items"]:
        uid = item["id"]
        _check(_public(item) and re.fullmatch("[0-9a-f]{32}", uid) and uid not in ids
               and item["kind"] in ("issuer_disclosure", "named_mention"))
        ids.add(uid)
        if item["kind"] == "named_mention":
            continue
        if item["file"] == "unlisted-news-reviewed-n41.json":
            _check(item["companyId"].startswith("unlisted:"))
            continue
        indexed[uid] = item
    for offset, bucket in enumerate(proof["days"]):
        day = (start + timedelta(days=offset)).isoformat()
        block = bucket["listed"]
        _check(_public(bucket) and bucket["date"] == day and set(block) == {"status", "items"}
               and block["status"] == "available" and type(block["items"]) is list)
        captures = {}
        for prefix in ("news-store", "news-universe"):
            rel = f"{prefix}/{day[:7]}.json"
            meta = proof["inputs"][rel]
            _check(set(meta) == {"status", "sourceDate", "sha256", "capturedAt"}
                   and meta["status"] == "available" and re.fullmatch("[0-9a-f]{64}", meta["sha256"])
                   and {k:v for k,v in meta.items() if k != "capturedAt"} == feed["inputs"][rel])
            stamp = _utc(meta["capturedAt"])
            _check(day <= meta["sourceDate"] == str(stamp.date()) and stamp <= seen)
            captures[rel] = stamp
        for record in block["items"]:
            _check(set(record) == {"id","companyId","kind","published","topic","file","row","listingId"})
            item = indexed.pop(record["id"])
            _check({k:v for k,v in record.items() if k != "listingId"} == item)
            ticker = record["listingId"]
            rel, pos = record["file"], record["row"]
            published = _utc(record["published"])
            _check(type(item["row"]) is int and type(pos) is int and pos >= 0
                   and (rel,pos) not in locations and type(record["companyId"]) is str
                   and listings.get(ticker) == record["companyId"]
                   and str(published.date()) == day and published <= captures[rel])
            locations.add((rel,pos))
            if ticker in signals:
                counts[ticker] = counts.get(ticker, 0) + 1
    _check(not indexed)
    return counts


def _snapshot_counts(directory, feed, sources, receipt, cutoff, signals):
    seen = _utc(receipt.captured_at)
    start = cutoff.date() - timedelta(days=6)
    _check(seen <= cutoff and seen.date() == cutoff.date()
           and _pin([receipt.captured_at, directory, feed]) == receipt.snapshot_sha256)
    _check(_public(directory) and _public(feed)
           and type(directory["companies"]) is list
           and type(feed["schema"]) is int and feed["schema"] == 1
           and type(feed["generation"]) is int and feed["generation"] > 0
           and type(directory["generation"]) is int
           and feed["generation"] == directory["generation"]
           and re.fullmatch("[0-9a-f]{64}", feed["payloadHash"])
           and feed["payloadHash"] == directory["payloadHash"]
           and feed["fromDate"] == start.isoformat()
           and feed["throughDate"] == seen.date().isoformat()
           and feed["truncated"] is False and type(feed["items"]) is list
           and type(feed["eligible"]) is int and feed["eligible"] == len(feed["items"]))

    # Ambiguity must fail even for an empty feed, where the legacy matcher
    # returns the same empty dictionary on failure and on a legitimate zero.
    companies, listings = set(), {}
    for company in directory["companies"]:
        key, ids = company["id"], company["listingIds"]
        _check(type(key) is str and key.strip() and key not in companies
               and type(ids) is list and company["kind"] in ("listed", "unlisted")
               and bool(ids) == (company["kind"] == "listed")
               and (not ids or (key in ids and not key.startswith("unlisted:"))))
        companies.add(key)
        for listing in ids:
            _check(type(listing) is str and listing.strip() and listing not in listings)
            listings[listing] = key if _public(company) else None
    _check(all(listings.get(k) == k for k in signals))

    if "issuerDailySha256" in feed:
        return _daily_counts(feed, sources, start, seen, listings, signals)
    docs = dict(_listed_sources(feed, sources, start, seen))
    ids, locations, expected = set(), set(), {}
    for item in feed["items"]:
        uid = item["id"]
        _check(_public(item) and re.fullmatch("[0-9a-f]{32}", uid) and uid not in ids)
        ids.add(uid)
        _check(item["kind"] in ("issuer_disclosure", "named_mention"))
        if item["kind"] != "issuer_disclosure":
            continue
        rel, index = item["file"], item["row"]
        if (rel == "unlisted-news-reviewed-n41.json" and item["companyId"] in companies
                and item["companyId"].startswith("unlisted:")):
            continue
        _check(type(index) is int and 0 <= index < len(docs[rel])
               and (rel, index) not in locations)
        locations.add((rel, index))
        row = docs[rel][index]
        ticker = row["ticker"]
        _check(_public(row) and listings.get(ticker) == item["companyId"]
               and item["companyId"] in companies
               and isinstance(row["url"], str) and not any(ord(c) <= 32 for c in row["url"])
               and row["type"] == "disclosure" and row["identityTier"] == "issuer_verified"
               and _utc(item["published"]) == _utc(row["published"]) <= seen
               and start <= _utc(row["published"]).date()
               and rel.endswith(row["published"][:7] + ".json"))
        if ticker in signals:
            expected[ticker] = expected.get(ticker, 0) + 1

    # Require the original canonical URL and row verification too. A rejected
    # match or an omitted target disclosure must never turn into a clean zero.
    counts = _issuer_counts(directory, feed, sources, receipt.captured_at, cutoff, signals)
    _check(counts == expected)
    for rel, rows in docs.items():
        for index, row in enumerate(rows):
            if (row.get("ticker") in signals and row.get("type") == "disclosure"
                    and row.get("identityTier") == "issuer_verified"):
                if _utc(row["published"]).date() >= start:
                    _check((rel, index) in locations)
    return counts


def audit_issuer_snapshot(control, directory, feed, sources, *, receipt):
    """Compare frozen paper signals with verified disclosures in a seven-day feed.

    no_match refers only to this verified snapshot. Unavailable evidence is
    never counted as zero. An untrusted decision cannot be compared at all.
    """
    if (type(receipt) is not IssuerReceipt or type(control) is not dict
            or control.get("mode") != "paper" or control.get("currency", "NOK") != "NOK"
            or control.get("halted", False) is not False or _pin(control) != receipt.decision_sha256):
        raise ValueError("Expected frozen paper control")
    signals = control.get("signals")
    if (type(signals) is not dict or not signals
            or any(k not in _OSLO or v not in ("buy", "hold", "sell") for k, v in signals.items())):
        raise ValueError("Expected Oslo paper signals")
    if not isinstance(control.get("decisionAt"), str):
        raise ValueError("Missing decision time")
    cutoff = _utc(control["decisionAt"])
    try:
        counts = _snapshot_counts(directory, feed, sources, receipt, cutoff, signals)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        counts = None
    comparison = []
    for listing, signal in sorted(signals.items()):
        events = None if counts is None else counts.get(listing, 0)
        coverage = "unavailable" if events is None else "matched" if events else "no_match"
        action = {"sell": "keep_exit", "hold": "hold",
                  "buy": "include" if events else "insufficient_evidence"}[signal]
        comparison.append(dict(listingId=listing, priceOnly=signal, events=events,
                               coverage=coverage, research=action))
    return dict(mode="research_only", decisionAt=cutoff.isoformat(), comparison=comparison)


def committed_issuer_counts(control, snapshot):
    """Only an independent receipt can support a match or a verified zero."""
    if not isinstance(snapshot, dict):
        raise ValueError("Missing archived issuer snapshot")
    checked = audit_issuer_snapshot(control, snapshot["directory"], snapshot["feed"],
                                    snapshot["sources"], receipt=snapshot["receipt"])
    rows = checked["comparison"]
    _check(rows and all(row["coverage"] in ("no_match", "matched") for row in rows))
    return dict(status="verified", matched=sum(row["coverage"] == "matched" for row in rows),
                events=sum(row["events"] for row in rows))
