"""Recent news for a stock and whether it is the kind that attracts buyers or sellers.

Headlines come from public news RSS feeds (Google News first, Yahoo Finance as a fallback), for the last NEWS_DAYS days. Each headline is read by plain
keyword rules - an analyst upgrade, a profit beat, an order win, a buyback on the positive side; a downgrade, a probe, a profit fall, a senior exit on the
negative side - and the matched cue and the reason it matters are shown with it. This is a crude reader of headlines, not of the stories: it can miss
nuance and misread a headline, so the page shows the headlines themselves. No headlines found is "no data", never bad news. Fails soft everywhere.
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime

import requests

logger = logging.getLogger(__name__)

NEWS_DAYS = 14
MAX_ITEMS = 8
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36", "Accept": "application/rss+xml, application/xml, text/xml, */*"}

# (category, regex, why it matters). First match wins inside a side; positive cues are checked before negative ones only if no negative cue matched.
POSITIVE = [
    ("analyst", r"\b(upgrad\w*|raises? (its )?(target|price target)|target price (raised|hiked|increased)|(price )?target (raised|hiked)|initiates? (coverage )?with (a )?buy|outperform|overweight|top pick|buy rating|maintains? buy)\b",
     "an analyst upgrade or a higher target price brings in buyers who follow ratings"),
    ("results", r"\b(profit (rises?|jumps?|surges?|soars?|climbs?|grows?|up)|net profit (up|rises?|jumps?|surges?)|record (profit|revenue|earnings|sales|quarter)|beats? (estimates|expectations|street)|better[- ]than[- ]expected|strong (q[1-4]|results|earnings|numbers)|revenue (rises?|jumps?|grows?)|margin expan\w*)\b",
     "better-than-expected or growing profit is the most direct reason to own a stock"),
    ("orders", r"\b(bags?|wins?|secures?|lands?|receives?|gets?|bagged|won|clinch\w*)\b[^;:]{0,40}\b(order|contract|deal|mandate|project)s?\b|\border (win|book|inflow)s?\b|\bnew (order|contract)s?\b",
     "a new order or contract adds to future revenue"),
    ("corporate", r"\b(buyback|share repurchase|special dividend|interim dividend|dividend (hike|payout)|bonus (issue|shares)|stock split|promoters? (buy|buys|increase|raises?) (stake)?|stake (buy|purchase|hike)|fii[s]? (buy|buying|stake)|block deal.{0,20}buy)\b",
     "a buyback, dividend or insider or institutional buying returns cash or signals confidence"),
    ("approval", r"\b(usfda (approval|nod)|fda (approval|nod|clearance)|receives? (regulatory )?approval|gets? (regulatory )?approval|approval (for|to)|launches?|unveils?|commissions?|commissioned|clinical trial (success|results))\b",
     "an approval or launch can open a new source of revenue"),
    ("expansion", r"\b(capacity expansion|expands?|expansion plan|capex plan|partnership|joint venture|tie[- ]up|acquires?|acquisition of|to acquire|stake in)\b",
     "expansion, a partnership or an acquisition points to growth - though acquisitions can also cost money"),
    ("momentum", r"\b(52[- ]week high|all[- ]time high|record high|hits? (a )?(new )?high|rall(y|ies|ied)|surges?|soars?|jumps?|zooms?|gains?)\b",
     "a strong move or a new high draws momentum buyers"),
]
NEGATIVE = [
    ("analyst", r"\b(downgrad\w*|cuts? (its )?(target|price target)|target price (cut|lowered|slashed)|(price )?target (cut|lowered)|sell rating|underperform|underweight|reduce rating)\b",
     "an analyst downgrade or a lower target price takes buyers away"),
    ("results", r"\b(profit (falls?|drops?|declines?|slumps?|plunges?|down)|net profit (down|falls?|drops?|slumps?)|loss (widens?|narrows?)|net loss|posts? (a )?loss|misses? (estimates|expectations|street)|weak (q[1-4]|results|earnings|numbers)|revenue (falls?|drops?|declines?)|margin (pressure|contraction))\b",
     "falling profit or a loss is the most direct reason to sell"),
    ("probe", r"\b(probe|raids?|fraud|penalty|penalised|fined?|show[- ]cause|sebi (order|notice|bans?)|ed (raid|summons)|investigation|lawsuit|sued|default(s|ed)?|insolvency|bankruptcy|warning letter|recall|ban(s|ned)?)\b",
     "a probe, penalty, fraud allegation or product problem can hit the price and the company's standing"),
    ("management", r"\b(resigns?|resignation|steps? down|quits?|exits?|ceo (exit|quits?)|cfo (exit|quits?)|auditor resign\w*)\b",
     "a senior exit raises questions about the business"),
    ("momentum", r"\b(52[- ]week low|all[- ]time low|hits? (a )?(new )?low|plunges?|slumps?|tumbles?|crashes?|sinks?|falls? \d|drops? \d|selloff|sell-off)\b",
     "a sharp fall or a new low draws sellers"),
]
_POS = [(c, re.compile(r, re.I), w) for c, r, w in POSITIVE]
_NEG = [(c, re.compile(r, re.I), w) for c, r, w in NEGATIVE]


def classify(title: str) -> dict:
    """{"score": +1 / -1 / 0, "cue": the matched words, "category", "why"} for one headline. A negative cue beats a positive one (bad news outweighs
    a hopeful word in the same headline)."""
    for side, rules, score in (("neg", _NEG, -1), ("pos", _POS, 1)):
        for cat, rx, why in rules:
            m = rx.search(title)
            if m:
                return {"score": score, "cue": m.group(0).strip(), "category": cat, "why": why}
    return {"score": 0, "cue": None, "category": None, "why": None}


# ---------------------------------------------------------------- reading the feeds
def _parse_date(text: str | None) -> date | None:
    try:
        return parsedate_to_datetime(text).date() if text else None
    except (TypeError, ValueError):
        return None


def parse_rss(xml_text: str) -> list[dict]:
    """[{title, source, date, link}] from an RSS document; items without a title or a readable date are dropped."""
    out = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        d = _parse_date(it.findtext("pubDate"))
        if not title or d is None:
            continue
        source = (it.findtext("source") or "").strip()
        if not source and " - " in title:
            title, source = title.rsplit(" - ", 1)
        elif source and title.endswith(" - " + source):
            title = title[: -(len(source) + 3)]
        out.append({"title": title.strip(), "source": source.strip(), "date": d, "link": (it.findtext("link") or "").strip()})
    return out


_SUFFIX = {"ltd", "limited", "corporation", "corp", "company", "co", "inc", "plc"}


def key_phrase(name: str, symbol: str) -> str:
    """What a headline must contain to be about this company: the first two words of its name (so "Tata Steel" does not match every "Tata" story),
    or the one word of a one-word name; the symbol alone when there is no name."""
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", name or "") if w.lower() not in _SUFFIX]
    if not words:
        return symbol.lower()
    return " ".join(words[:2]) if len(words) > 1 and len(words[0]) < 12 else words[0]


def mentions(title: str, name: str, symbol: str) -> bool:
    """The headline contains the company's key phrase, or its symbol as an uppercase whole word (TCS, SBIN)."""
    norm = " ".join(re.findall(r"[a-z0-9]+", title.lower()))
    return key_phrase(name, symbol) in norm or bool(re.search(rf"\b{re.escape(symbol)}\b", title))


def relevant(items: list[dict], name: str, symbol: str, today: date, days: int = NEWS_DAYS) -> list[dict]:
    """Recent items that mention the company, newest first, de-duplicated by headline."""
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["date"], reverse=True):
        age = (today - it["date"]).days
        norm = re.sub(r"\W+", " ", it["title"].lower()).strip()
        if age < 0 or age > days or norm in seen or not mentions(it["title"], name, symbol):
            continue
        seen.add(norm)
        out.append(it)
    return out


def fetch(name: str, symbol: str, today: date, session: requests.Session | None = None) -> tuple[list[dict], str]:
    """(recent relevant headlines, where they came from or why none). Never raises."""
    session = session or requests.Session()
    q = requests.utils.quote(f'"{name or symbol}" stock when:{NEWS_DAYS}d')
    urls = [("google", f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"),
            ("yahoo", f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={requests.utils.quote(symbol)}.NS&region=IN&lang=en-IN")]
    last = "no feed answered"
    for label, url in urls:
        try:
            resp = session.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            items = relevant(parse_rss(resp.text), name, symbol, today)
            if items:
                return items[:MAX_ITEMS * 2], label
            last = f"{label}: no recent headlines"
        except Exception as exc:  # noqa: BLE001 - news is optional context
            last = f"{label}: {type(exc).__name__}"
    return [], last


def assess(items: list[dict], side: str, source: str, today: date) -> dict:
    """Verdict (positive / negative / mixed / quiet / nodata) for the trade's side, with every headline, its matched cue and why it matters."""
    rows = []
    for it in items[:MAX_ITEMS]:
        c = classify(it["title"])
        rows.append({"title": it["title"], "source": it["source"], "date": it["date"].isoformat(), "days": (today - it["date"]).days, "link": it["link"], **c})
    if not rows:
        return {"verdict": "nodata", "for": None, "summary": f"No news headlines found for the last {NEWS_DAYS} days ({source}). That is not bad news - it means the stock is quiet in the press.", "items": [],
                "pos": 0, "neg": 0}
    pos, neg = sum(r["score"] > 0 for r in rows), sum(r["score"] < 0 for r in rows)
    net = pos - neg
    verdict = "positive" if net >= 2 else "negative" if net <= -2 else "mixed" if (pos or neg) else "quiet"
    long = side != "short"
    helps = None if verdict in ("mixed", "quiet") else (verdict == "positive") == long
    summary = {"positive": f"News is positive: {pos} of {len(rows)} recent headlines carry a buying cue and {neg} a selling cue.",
               "negative": f"News is negative: {neg} of {len(rows)} recent headlines carry a selling cue and {pos} a buying cue.",
               "mixed": f"News is mixed: {pos} headlines with a buying cue and {neg} with a selling cue out of {len(rows)}.",
               "quiet": f"News is quiet: {len(rows)} recent headlines, none with a clear buying or selling cue."}[verdict]
    return {"verdict": verdict, "for": helps, "summary": summary, "items": rows, "pos": pos, "neg": neg, "source": source}

# ---------------------------------------------------------------- sector news: demand, supply, exports, prices, policy
# What moves a whole sector, as opposed to one company: the headlines are searched per sector (the Nifty 500 list's Industry) and read with their own cue words.
SECTOR_QUERIES = {
    "Information Technology": "India IT services demand deals clients technology spending",
    "Healthcare": "India pharma exports demand supply generics drug prices USFDA",
    "Financial Services": "India banks NBFC credit growth deposits loan demand",
    "Automobile and Auto Components": "India auto sales demand exports vehicles",
    "Fast Moving Consumer Goods": "India FMCG demand rural volumes prices",
    "Oil Gas & Consumable Fuels": "India oil gas refining crude supply demand margins",
    "Metals & Mining": "steel aluminium copper prices demand supply India imports duty",
    "Chemicals": "India chemicals exports China supply demand prices anti-dumping",
    "Capital Goods": "India capital goods orders capex infrastructure demand",
    "Construction": "India infrastructure construction orders government capex",
    "Construction Materials": "India cement demand prices volumes",
    "Consumer Durables": "India consumer durables demand sales",
    "Consumer Services": "India consumer services travel hotels retail demand",
    "Power": "India power demand supply electricity capacity",
    "Realty": "India real estate housing demand sales prices",
    "Telecommunication": "India telecom tariff hike subscribers",
    "Textiles": "India textile apparel exports demand tariffs",
    "Media Entertainment & Publication": "India media advertising demand",
    "Services": "India logistics shipping ports trade demand",
    "Forest Materials": "India paper packaging demand prices",
}
SECTOR_POSITIVE = [
    ("demand", r"\b(demand (rises?|surges?|jumps?|picks? up|improv\w*|growth|boom\w*|recover\w*|remains? (strong|robust))|(strong|robust|record|rising|rising) demand|record (sales|exports|volumes)|sales (rise|jump|surge|grow\w*)|volumes? (rise|grow\w*|jump|surge))\b",
     "rising demand lifts volumes and prices across the sector"),
    ("supply", r"\b(supply (shortage|crunch|disruption|cut|tight\w*|deficit)|shortage of|(production|output) cuts?|capacity (shut\w*|closures?)|(china|chinese|global) (curbs?|cuts?|restricts?) (on )?(exports?|output|production)|export (curbs?|ban|restrictions?) (by|from|on) (china|chinese))\b",
     "less supply from others while demand holds raises prices and lets Indian producers sell more"),
    ("exports", r"\b(exports? (rise|jump|surge|grow\w*|up|boost|record)|export (orders?|demand|opportunit\w*)|india(n)? (exporters?|exports?) (gain|benefit|boost)|(us|eu|uk) (tariffs?|dut(y|ies)) (cut|relief|waiver|exemption)|trade deal|free trade (agreement|pact)|\bFTA\b)\b",
     "more export demand or lower trade barriers lets Indian companies earn more abroad"),
    ("prices", r"\b(prices? (rise|rises|hike|jump|surge|firm\w*|increase|up|rally)|price hike|(hike|raise)s? (prices|tariffs?)|tariff hike)\b",
     "higher selling prices widen margins"),
    ("policy", r"\b(PLI|incentives?|subsid(y|ies)|government (push|support|approv\w*)|anti-dumping dut(y|ies)|safeguard dut(y|ies)|import (curbs?|duty hike)|capex (push|boost|plan)|rate cuts?|reforms?)\b",
     "supportive policy, incentives or import duties protect or grow the sector"),
    ("capacity", r"\b(capacity (addition|expansion)|order books?|new plants?)\b", "capacity growth and big order books point to rising business"),
]
SECTOR_NEGATIVE = [
    ("demand", r"\b(demand (falls?|slump\w*|weak\w*|slows?|slowdown|drops?|declines?|muted|subdued|soft\w*)|weak demand|sales (fall|drop|decline|slump)|volumes? (fall|decline|drop)|slowdown)\b",
     "falling demand cuts volumes and pricing power across the sector"),
    ("supply", r"\b(oversupply|supply glut|excess (supply|capacity)|(china|chinese) dump\w*|imports? (surge|rise|jump|flood)|cheap imports?|inventory (build\w*|glut|pile\w*))\b",
     "too much supply or cheap imports push prices and margins down"),
    ("exports", r"\b(exports? (fall|drop|decline|slump|hit|hurt)|(us|eu|trump) tariffs? (on|hit)|tariff (imposed|threat)|export (curbs?|ban|dut(y|ies)|restrictions?) on|trade war|shipping (disruption|costs? (jump|surge)))\b",
     "weaker export demand or higher trade barriers hurts Indian exporters"),
    ("prices", r"\b(prices? (fall|drop|slump|decline|crash|tumble|cut)|price (cut|war)|(input|raw material) (costs?|prices?) (rise|surge|jump)|margin (pressure|squeeze|compression))\b",
     "falling selling prices or rising input costs squeeze margins"),
    ("policy", r"\b(ban|crackdown|windfall tax|price cap|stricter norms|penalt\w*|regulat\w* (tighten\w*|curbs?))\b", "tighter rules, caps or taxes can cut the sector's profits"),
]
_SPOS = [(c, re.compile(r, re.I), w) for c, r, w in SECTOR_POSITIVE]
_PROTECT = re.compile(r"\b(anti-dumping|safeguard) dut(y|ies)\b|\bdut(y|ies) on (cheap |chinese |dumped )?imports\b", re.I)
_SNEG = [(c, re.compile(r, re.I), w) for c, r, w in SECTOR_NEGATIVE]


# A headline counts for a sector only when it speaks of that sector (the search returns neighbours and press-release spam too).
SECTOR_TERMS = {
    "Information Technology": r"\b(it services|it sector|it stocks|software|tech(nology)?|infosys|tcs|wipro|hcl|digital|outsourc\w*|gcc|ai)\b",
    "Healthcare": r"\b(pharma\w*|drugs?|medicines?|hospitals?|health\w*|usfda|generics?|api|biotech\w*|vaccines?|diagnostic\w*)\b",
    "Financial Services": r"\b(banks?|banking|nbfcs?|loans?|credit|lend\w*|deposits?|insurance|financ\w*|rbi|mutual funds?|brokers?|housing finance)\b",
    "Automobile and Auto Components": r"\b(auto\w*|vehicles?|cars?|suvs?|two[- ]wheelers?|evs?|electric vehicles?|tractors?|trucks?|maruti|tata motors|mahindra)\b",
    "Fast Moving Consumer Goods": r"\b(fmcg|consumer|consumption|packaged|food|beverages?|staples|rural|household|personal care)\b",
    "Oil Gas & Consumable Fuels": r"\b(oil|gas|crude|refin\w*|petrol|diesel|lng|fuel|opec|ongc|reliance)\b",
    "Metals & Mining": r"\b(steel|alumin\w*|copper|zinc|iron ore|metals?|mining|coal|nickel)\b",
    "Chemicals": r"\b(chemicals?|specialty|agrochem\w*|dyes?|pigments?|fluoro\w*|solvents?|pesticides?)\b",
    "Capital Goods": r"\b(capital goods|engineering|capex|machinery|equipment|defence|railways?|orders?|manufactur\w*|industrial|power ?gen\w*|data cent\w+)\b",
    "Construction": r"\b(construction|infrastructure|infra|roads?|highways?|railways?|ports?|epc)\b",
    "Construction Materials": r"\b(cement|tiles?|ceramics?|building materials?|plywood|pipes?|paints?)\b",
    "Consumer Durables": r"\b(durables?|appliances?|air conditioners?|acs?|refrigerators?|televisions?|electronics|fans|lighting)\b",
    "Consumer Services": r"\b(travel|hotels?|restaurants?|retail\w*|airlines?|tourism|e-commerce|quick commerce|delivery|jewellery)\b",
    "Power": r"\b(power|electricity|renewables?|solar|wind|coal|grid|discoms?|thermal|transmission)\b",
    "Realty": r"\b(real estate|housing|property|realty|home sales|residential|office space)\b",
    "Telecommunication": r"\b(telecom\w*|tariffs?|jio|airtel|vodafone|5g|spectrum)\b",
    "Textiles": r"\b(textiles?|apparel|garments?|cotton|yarn|fabric)\b",
    "Media Entertainment & Publication": r"\b(media|advertis\w*|broadcast\w*|films?|ott|entertainment|newspapers?)\b",
    "Services": r"\b(logistics|shipping|ports?|freight|containers?|cargo|aviation|airports?)\b",
    "Forest Materials": r"\b(paper|packaging|pulp|plywood|laminates?|wood)\b",
}
_SPAM = re.compile(r"\b(market (size|forecast|report|research|analysis|share)|forecast (to|till|through) 20\d\d|cagr|key players|industry report|to 20(2[6-9]|3\d))\b", re.I)
_TERMS = {k: re.compile(v, re.I) for k, v in SECTOR_TERMS.items()}


def sector_relevant(sector: str, title: str) -> bool:
    """True when the headline speaks of the sector (one of its words) and is not a market-research press release."""
    if _SPAM.search(title):
        return False
    rx = _TERMS.get(sector)
    if rx is None:
        words = [w for w in re.findall(r"[A-Za-z]{4,}", sector.lower()) if w not in ("and", "goods")]
        return any(w in title.lower() for w in words) if words else True
    return bool(rx.search(title))


def classify_sector(title: str) -> dict:
    """Like `classify`, with the sector cues (demand, supply, exports, prices, policy). A negative cue beats a positive one."""
    m = _PROTECT.search(title)
    if m:                                                                       # a duty on dumped imports protects the home producers (before "cheap imports" reads as a threat)
        return {"score": 1, "cue": m.group(0).strip(), "category": "policy", "why": SECTOR_POSITIVE[4][2]}
    for rules, score in ((_SNEG, -1), (_SPOS, 1)):
        for cat, rx, why in rules:
            m = rx.search(title)
            if m:
                return {"score": score, "cue": m.group(0).strip(), "category": cat, "why": why}
    return {"score": 0, "cue": None, "category": None, "why": None}


def fetch_sector(sector: str, today: date, session: requests.Session | None = None) -> tuple[list[dict], str]:
    """(recent headlines about the sector - not one company - newest first, where they came from or why none). Never raises."""
    session = session or requests.Session()
    query = SECTOR_QUERIES.get(sector, f"India {sector} sector demand supply exports")
    url = f"https://news.google.com/rss/search?q={requests.utils.quote(query + f' when:{NEWS_DAYS}d')}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        seen, out = set(), []
        for it in sorted(parse_rss(resp.text), key=lambda x: x["date"], reverse=True):
            age = (today - it["date"]).days
            norm = re.sub(r"\W+", " ", it["title"].lower()).strip()
            if age < 0 or age > NEWS_DAYS or norm in seen or not sector_relevant(sector, it["title"]):
                continue
            seen.add(norm)
            out.append(it)
        return (out[:40], "google") if out else ([], "google: no recent headlines")
    except Exception as exc:  # noqa: BLE001 - news is optional context
        return [], f"google: {type(exc).__name__}"


def assess_sector(items: list[dict], side: str, source: str, today: date, sector: str | None = None) -> dict:
    """Verdict (positive / negative / mixed / quiet / nodata) of the sector's own news for the trade's side. Headlines with a cue come first (at most MAX_ITEMS)."""
    rows = []
    for it in items:
        c = classify_sector(it["title"])
        rows.append({"title": it["title"], "source": it["source"], "date": it["date"].isoformat(), "days": (today - it["date"]).days, "link": it["link"], **c})
    cued = [r for r in rows if r["score"] != 0][:MAX_ITEMS]
    name = sector or "this sector"
    if not rows:
        return {"verdict": "nodata", "for": None, "summary": f"No sector news was found for {name} in the last {NEWS_DAYS} days ({source}). That is not bad news.", "items": [], "pos": 0, "neg": 0, "source": source}
    pos, neg = sum(r["score"] > 0 for r in cued), sum(r["score"] < 0 for r in cued)
    net = pos - neg
    verdict = "positive" if net >= 2 else "negative" if net <= -2 else "mixed" if (pos or neg) else "quiet"
    long = side != "short"
    helps = None if verdict in ("mixed", "quiet") else (verdict == "positive") == long
    hl = lambda k: f"{k} headline" + ("" if k == 1 else "s")                                      # noqa: E731
    summary = {"positive": f"Sector news is supportive: {hl(pos)} point to rising demand, tight supply, more exports or better prices for {name}, {neg} the other way.",
               "negative": f"Sector news is against it: {hl(neg)} point to weak demand, too much supply, trade barriers or lower prices for {name}, {pos} the other way.",
               "mixed": f"Sector news is mixed: {hl(pos)} on the positive side and {neg} on the negative side for {name}.",
               "quiet": f"Sector news is quiet: {len(rows)} recent headlines on {name}, none about demand, supply, exports or prices."}[verdict]
    return {"verdict": verdict, "for": helps, "summary": summary, "items": cued, "pos": pos, "neg": neg, "source": source}
