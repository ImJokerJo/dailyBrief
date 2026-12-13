"""Daily news brief.

RSS feeds -> light Gemini model (picks and sorts stories) -> stronger Gemini model (analysis)
-> data/latest.json + data/archive/YYYY-MM-DD.json (read by the Claude Duet page)
-> Telegram message built from the same data.
Links always come from the feeds, never from the model.
"""
import os, re, json, time, glob, html, datetime, requests, feedparser

FEEDS = {
    "US & World": [
        "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://www.aljazeera.com/xml/rss/all.xml",
    ],
    "Asia & Malaysia": [
        "https://news.google.com/rss/search?q=site:channelnewsasia.com+asia+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=site:scmp.com+economy+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=site:thestar.com.my+business+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://www.malaymail.com/feed/rss/money",
        "https://news.google.com/rss/search?q=site:malaysiakini.com+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=site:bfm.my+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=site:theedgemalaysia.com+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=site:freemalaysiatoday.com+business+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
        "https://news.google.com/rss/search?q=Bursa+Malaysia+when:1d&hl=en-MY&gl=MY&ceid=MY:en",
    ],
    "Tech & AI": [
        "https://techcrunch.com/category/artificial-intelligence/feed/",
        "https://www.theverge.com/rss/index.xml",
        "https://hnrss.org/frontpage?points=200",
    ],
}
SECTIONS = list(FEEDS)
TOPICS = ["markets", "economy", "business", "politics", "tech", "world"]
TICKERS = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Dow": "^DJI", "KLCI": "^KLSE",
           "USD/MYR": "MYR=X", "Brent": "BZ=F", "US 10Y": "^TNX"}
LIGHT_MODEL = os.environ.get("GEMINI_LIGHT_MODEL") or "gemini-3.5-flash-lite"
MODEL = os.environ.get("GEMINI_MODEL") or "gemini-4-hydrogen"
FALLBACK = {"light": "gemini-flash-lite-latest", "analysis": "gemini-flash-latest"}
MAX_AGE_H = 24
MYT = datetime.timezone(datetime.timedelta(hours=8))
SHORT_NAMES = {"cnbc.com": "CNBC", "bbci.co.uk": "BBC", "aljazeera.com": "Al Jazeera",
               "malaymail.com": "Malay Mail", "techcrunch.com": "TechCrunch",
               "theverge.com": "The Verge", "hnrss.org": "Hacker News"}
REF = re.compile(r"\[\[(\d+)\]\]")


# ---------- 1. Collect ----------

def fetch_headlines():
    items, failed, seen = [], [], set()
    cutoff = time.time() - MAX_AGE_H * 3600
    for section, urls in FEEDS.items():
        for url in urls:
            feed = feedparser.parse(url, agent="Mozilla/5.0 news-brief")
            if not feed.entries:
                failed.append(url)
                continue
            host = url.split("/")[2]
            src = next((n for d, n in SHORT_NAMES.items() if d in host), feed.feed.get("title", host)[:40])
            for e in feed.entries[:25]:
                t = e.get("published_parsed") or e.get("updated_parsed")
                if t and time.mktime(t) < cutoff:
                    continue
                title = e.get("title", "").strip()
                outlet = src
                if " - " in title and "news.google" in url:  # Google News: "Headline - Outlet"
                    title, outlet = title.rsplit(" - ", 1)
                key = re.sub(r"\W+", "", title.lower())[:60]
                link = e.get("link", "")
                if not title or key in seen or not link.startswith("http"):
                    continue
                seen.add(key)
                items.append({
                    "id": len(items) + 1, "feed_section": section, "outlet": outlet.strip()[:40],
                    "title": title, "link": link,
                    "snippet": re.sub(r"\s+", " ", re.sub("<[^>]+>", "", html.unescape(e.get("summary", ""))))[:220],
                    "published": time.strftime("%Y-%m-%dT%H:%M:%SZ", t) if t else None,
                })
    return items, failed


def fetch_markets():
    rows = []
    try:
        import yfinance as yf
        for name, tic in TICKERS.items():
            h = yf.Ticker(tic).history(period="5d")["Close"].dropna()
            if len(h) >= 2:
                last, prev = float(h.iloc[-1]), float(h.iloc[-2])
                rows.append({"name": name, "value": round(last, 2), "change": round((last / prev - 1) * 100, 2)})
    except Exception as ex:
        print("Market data unavailable:", ex.__class__.__name__)
    return rows


# ---------- 2. Gemini ----------

def gemini(model, fallback, prompt):
    """One JSON call. Falls back to a stable model name if the chosen one is unavailable.
    Retries once if the answer comes back cut off or not valid JSON."""
    for m in (model, fallback):
        for attempt in (1, 2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    params={"key": os.environ["GEMINI_API_KEY"]},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3,
                                               "maxOutputTokens": 32768}},
                    timeout=300,
                )
            except requests.RequestException as ex:  # timeout or dropped connection
                if m == fallback:
                    raise
                print(f"Model {m} did not answer ({type(ex).__name__}), trying {fallback}")
                break
            # 429/5xx = overloaded or rate-limited: the fallback model usually still answers
            if (r.status_code in (400, 404, 429) or r.status_code >= 500) and m != fallback:
                print(f"Model {m} unavailable ({r.status_code}), trying {fallback}")
                break
            r.raise_for_status()
            cand = r.json()["candidates"][0]
            text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
            try:
                return json.loads(text), m
            except json.JSONDecodeError as ex:
                print(f"{m} attempt {attempt}: bad JSON ({cand.get('finishReason')}, {len(text)} chars): {ex}")
                if attempt == 2 and m == fallback:
                    raise
    raise RuntimeError("no model answered")


SORT_PROMPT = """You sort news headlines for a Malaysian semiconductor engineer and retail investor.
Priority: finance and business, then politics, then tech and AI. Skip sports, celebrity, crime,
lifestyle and near-duplicates.

Each headline below starts with its id in double brackets, then its feed section and outlet.
Pick the stories worth a busy reader's morning and return JSON only:
{{"stories": [{{"id": 12, "also": [40, 77], "section": "US & World", "topic": "markets",
   "rank": "must", "summary": "...", "why": "...", "tags": ["#Fed", "$NVDA"]}}]}}

Rules:
- id: the best headline for the story. also: ids of other outlets covering the SAME story (max 3),
  preferring outlets from other countries, so readers see several perspectives.
- section: one of {sections}. Choose by where the story happens, not by the feed.
- topic: one of {topics}.
- rank: "must" (max 3 per section) or "worth" (max 5 per section).
- summary: one plain sentence of facts, taken ONLY from the headline and snippet. No new facts or numbers.
- why: one short sentence on why it matters to this reader.
- tags: 1 to 3 short tags, #Topic for themes, $TICKER for listed companies.
- Never write URLs.

HEADLINES:
{headlines}"""

ANALYSIS_PROMPT = """You are a sharp, balanced chief of staff writing the analysis page of a morning brief for a
Malaysian semiconductor engineer and retail investor (holds US tech and local unit trust funds)
who wants to think like a CEO.

Style rules:
- Facts come ONLY from the stories below. Never invent facts, numbers or quotes.
- Exception for "dots" and "questions": you may link today's stories to EARLIER DAYS below
  (name them by date, e.g. "(Dec 11)") and to well-known background: past events, how an
  industry or policy works, long-running trends. Start such background with "Background:".
  Never present a background claim as today's news, and give no recent numbers that are not
  in the stories.
- Cite every fact with the story id in double brackets exactly as given, e.g. [[12]]. Never write
  outlet names as citations and never write URLs; the ids become linked outlet names.
- Keep facts and opinion apart: analysis goes in the fields meant for it; speculation only in "scenarios".
- Show multiple perspectives from different countries and sides; point out framing or bias
  differences between outlets when you see them.
- Give short historical or geopolitical context and historical parallels where they truly fit.
- Explain jargon in "glossary".
- Plain words, short sentences, no filler. Total under 1200 words.

Return JSON only, in this shape:
{{
 "top_line": "the single biggest story in one sentence [[n]]",
 "lead": {{"id": n, "context": "2-3 sentences of background",
           "perspectives": [{{"angle": "e.g. Washington / Beijing / markets", "text": "... [[n]]"}}],
           "questions": ["follow-up question", "..."]}},
 "regions": {{"US & World": "2-sentence overview [[n]]", "Asia & Malaysia": "...", "Tech & AI": "..."}},
 "dots": [{{"text": "4-6 sentences: (1) the two or three stories being linked, each in plain words [[n]] [[m]]; (2) the mechanism, step by step, of how one leads to the other (e.g. tariffs -> higher US chip prices -> orders shift to Malaysian OSATs); (3) the likely next effect and over what timeframe; (4) what would prove this view wrong", "parallel": "one or two sentences: the past event, the year, and what happened then; empty if none fits"}}],
 "framing": [{{"topic": "...", "text": "how outlets frame it differently [[n]] [[m]]"}}],
 "ceo": [{{"theme": "...", "opportunity": "...", "risk": "...", "decision": "one decision this quarter"}}],
 "for_you": ["what this means for a Malaysian investor holding US tech and local funds [[n]]"],
 "scenarios": [{{"text": "...", "horizon": "weeks | months | this quarter", "confidence": "low | medium | high"}}],
 "glossary": [{{"term": "...", "meaning": "a few plain words"}}],
 "questions": ["2-3 sentences each: the question; why it matters to this reader, naming the story it comes from in words (no [[n]] here); and what number, report or event would answer it"],
 "watch": ["what to watch next"]
}}
Counts: perspectives 2-3, dots 2-3, framing 1-2, ceo 1-2 (for a Malaysian semiconductor or
manufacturing firm), for_you 2, scenarios 2-3, glossary 2-5, questions 2-3, watch 2-3.

MARKETS (verified): {markets}

EARLIER DAYS (from this brief's own archive, for connections only):
{earlier}

STORIES:
{stories}"""


def sort_stories(items):
    lines = "\n".join(f"[[{i['id']}]] ({i['feed_section']}) {i['outlet']}: {i['title']} | {i['snippet'][:160]}"
                      for i in items[:220])
    out, used = gemini(LIGHT_MODEL, FALLBACK["light"],
                       SORT_PROMPT.format(sections=SECTIONS, topics=TOPICS, headlines=lines))
    by_id = {i["id"]: i for i in items}
    stories, count, done = [], {}, set()
    for s in out.get("stories", []):
        it = by_id.get(s.get("id")) if isinstance(s.get("id"), int) else None
        if not it or it["id"] in done:
            continue
        sec = s.get("section") if s.get("section") in SECTIONS else it["feed_section"]
        rank = "must" if s.get("rank") == "must" else "worth"
        if count.get((sec, rank), 0) >= (3 if rank == "must" else 5):
            continue
        count[(sec, rank)] = count.get((sec, rank), 0) + 1
        done.add(it["id"])
        stories.append({
            "id": it["id"], "section": sec, "rank": rank,
            "topic": s.get("topic") if s.get("topic") in TOPICS else "world",
            "headline": it["title"], "outlet": it["outlet"], "link": it["link"], "published": it["published"],
            "summary": clean(s.get("summary")) or it["snippet"], "why": clean(s.get("why")),
            "also": [a for a in s.get("also", []) if isinstance(a, int) and a in by_id and a != it["id"]][:3],
            "tags": [clean(t)[:24] for t in s.get("tags", []) if isinstance(t, str)][:3],
        })
    if not stories:
        raise ValueError("light model returned no usable stories")
    return stories, used


def fallback_stories(items):
    """If the light model fails, keep the first headlines of each section so the page still fills."""
    out = []
    for sec in SECTIONS:
        for n, it in enumerate([i for i in items if i["feed_section"] == sec][:6]):
            out.append({"id": it["id"], "section": sec, "rank": "must" if n < 2 else "worth", "topic": "world",
                        "headline": it["title"], "outlet": it["outlet"], "link": it["link"],
                        "published": it["published"], "summary": it["snippet"], "why": "", "also": [], "tags": []})
    return out


def analyse(stories, items, markets):
    by_id = {i["id"]: i for i in items}
    lines = []
    for s in stories:
        others = "; ".join(f"[[{a}]] {by_id[a]['outlet']}: {by_id[a]['title']}" for a in s["also"])
        lines.append(f"[[{s['id']}]] ({s['section']}, {s['rank']}) {s['outlet']}: {s['headline']} | "
                     f"{s['summary']}" + (f" | Also covered by: {others}" if others else ""))
    mk = " | ".join(f"{m['name']} {m['value']:,} ({m['change']:+.2f}%)" for m in markets) or "unavailable"
    out, used = gemini(MODEL, FALLBACK["analysis"], ANALYSIS_PROMPT.format(markets=mk, stories="\n".join(lines), earlier=earlier_days()))
    return scrub(out), used


def earlier_days(n=7):
    """Top stories from the last n archived briefs, so the analysis can link across days."""
    today = datetime.datetime.now(MYT).strftime("%Y-%m-%d")
    out = []
    for path in sorted(glob.glob("data/archive/*.json"), reverse=True):
        day = os.path.basename(path)[:-5]
        if day >= today:
            continue
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        label = datetime.date.fromisoformat(day).strftime("%b %d")
        top = (d.get("analysis") or {}).get("top_line", "")
        lines = [f"({label}) Top line: {REF.sub('', top).strip()}"] if top else []
        lines += [f"({label}) {s['headline']}" for s in d.get("stories", []) if s.get("rank") == "must"][:6]
        out += lines
        if len({l[:8] for l in out}) >= n:
            break
    return "\n".join(out) or "none yet"


def clean(s):
    """Plain text only: drop tags and any URL the model wrote."""
    if not isinstance(s, str):
        return ""
    s = re.sub(r"https?://\S+|www\.\S+", "", re.sub("<[^>]+>", "", s))
    return re.sub(r"\s+", " ", s).strip()


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return clean(x) if isinstance(x, str) else x


# ---------- 3. Save ----------

def build_data(items, failed, markets, stories, analysis, models):
    now = datetime.datetime.now(MYT)
    used_ids = {s["id"] for s in stories} | {a for s in stories for a in s["also"]}
    used_ids |= {int(n) for n in REF.findall(json.dumps(analysis))}
    sources = {str(i["id"]): {"outlet": i["outlet"], "link": i["link"], "title": i["title"]}
               for i in items if i["id"] in used_ids}
    return {
        "v": 1, "sample": False, "date": now.strftime("%Y-%m-%d"),
        "generated_at": now.isoformat(timespec="minutes"),
        "models": models, "markets": markets, "stories": stories, "analysis": analysis,
        "sources": sources, "feeds_failed": failed, "headline_count": len(items),
    }


def save(data):
    os.makedirs("data/archive", exist_ok=True)
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for path in ("data/latest.json", f"data/archive/{data['date']}.json"):
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
    days = sorted(f[:-5] for f in os.listdir("data/archive") if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.json", f))
    with open("data/archive/index.json", "w", encoding="utf-8") as f:
        json.dump(days, f)
    print(f"Saved data ({len(body.encode()) // 1024} KB, {len(data['stories'])} stories)")

# ---------- 4. Telegram (built from the same data) ----------

def tg_text(text, sources):
    """Escape model text, then turn [[n]] into linked outlet names."""
    def link(m):
        s = sources.get(m.group(1))
        if not s:
            return ""
        return f' (<a href="{html.escape(s["link"], quote=True)}">{html.escape(s["outlet"])}</a>)'
    return re.sub(r"\s*\[\[(\d+)\]\]", link, html.escape(text or "", quote=False))


def telegram_message(d):
    a, src, out = d["analysis"] or {}, d["sources"], []
    day = datetime.date.fromisoformat(d["date"]).strftime("%a %d %b")
    out.append(f"<b>Daily Brief · {day}</b>")
    if d["markets"]:
        out.append("<b>Markets</b>\n" + html.escape(" | ".join(
            f"{m['name']} {m['value']:,} ({m['change']:+.2f}%)" for m in d["markets"])))
    if a.get("top_line"):
        out.append("<b>Top line</b>\n" + tg_text(a["top_line"], src))
    for sec in SECTIONS:
        block = [f"<b>{html.escape(sec)}</b>"]
        for rank, label, cap in (("must", "Must read", 3), ("worth", "Worth knowing", 2)):
            rows = [s for s in d["stories"] if s["section"] == sec and s["rank"] == rank][:cap]
            if rows:
                block.append(f"<b>{label}</b>")
                for s in rows:
                    why = f" {html.escape(s['why'])}" if s["why"] else ""
                    block.append(f"• {html.escape(s['headline'])} "
                                 f"(<a href=\"{html.escape(s['link'], quote=True)}\">{html.escape(s['outlet'])}</a>).{why}")
        if len(block) > 1:
            out.append("\n".join(block))
    if a.get("dots"):
        out.append("<b>Connecting the dots</b>\n" + "\n".join(
            f"• <i>View:</i> {tg_text(x.get('text'), src)}"
            + (f" <i>Parallel: {html.escape(x['parallel'])}</i>" if x.get("parallel") else "")
            for x in a["dots"]))
    if a.get("ceo"):
        out.append("<b>CEO lens</b>\n" + "\n".join(
            f"• <b>{html.escape(x.get('theme', ''))}</b>: {html.escape(x.get('opportunity', ''))} "
            f"Risk: {html.escape(x.get('risk', ''))} Decision: {html.escape(x.get('decision', ''))}"
            for x in a["ceo"]))
    if a.get("for_you"):
        out.append("<b>For you</b>\n" + "\n".join(f"• {tg_text(x, src)}" for x in a["for_you"]))
    if a.get("scenarios"):
        out.append("<b>Scenarios</b>\n" + "\n".join(
            f"• <i>Scenario ({html.escape(x.get('horizon', ''))}):</i> {html.escape(x.get('text', ''))}"
            for x in a["scenarios"]))
    if a.get("questions"):
        out.append("<b>Dig deeper</b>\n" + "\n".join(f"• {html.escape(q)}" for q in a["questions"]))
    if d["feeds_failed"]:
        out.append("<i>Feeds that failed today: " + html.escape(", ".join(d["feeds_failed"])) + "</i>")
    return "\n\n".join(out)


def send_telegram(msg):
    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
    chunks, cur = [], ""
    for para in msg.split("\n\n"):  # split on paragraphs so tags are never cut in half
        if cur and len(cur) + len(para) + 2 > 3900:
            chunks.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        chunks.append(cur)
    chat = os.environ["TELEGRAM_CHAT_ID"]
    for c in chunks:
        r = post_retry(url, {"chat_id": chat, "text": c, "parse_mode": "HTML",
                             "disable_web_page_preview": "true"})
        if r.status_code == 400:  # bad HTML: fall back to plain text
            r = post_retry(url, {"chat_id": chat, "text": html.unescape(re.sub("<[^>]+>", "", c))})
        r.raise_for_status()


def post_retry(url, data, tries=4):
    for i in range(tries):  # Telegram sometimes resets the connection: wait and retry
        try:
            return requests.post(url, data=data, timeout=30)
        except requests.exceptions.RequestException as ex:
            if i == tries - 1:
                raise
            print("Telegram retry", i + 1, repr(ex))
            time.sleep(5 * (i + 1))


if __name__ == "__main__":
    items, failed = fetch_headlines()
    markets = fetch_markets()
    models = {"light": None, "analysis": None}
    try:
        stories, models["light"] = sort_stories(items)
    except Exception as ex:
        print("Sorting failed, using raw headlines:", repr(ex))
        stories = fallback_stories(items)
    try:
        analysis, models["analysis"] = analyse(stories, items, markets)
    except Exception as ex:
        print("Analysis failed:", repr(ex))
        analysis = {}
    data = build_data(items, failed, markets, stories, analysis, models)
    save(data)
    msg = telegram_message(data)
    if os.environ.get("TELEGRAM_TOKEN"):
        try:
            send_telegram(msg)
        except Exception as ex:  # never block the dashboard data because Telegram failed
            print("Telegram failed:", repr(ex))
    print(msg)
