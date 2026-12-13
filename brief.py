"""Daily news brief: RSS -> one Gemini call -> Telegram."""
import os, time, html, re, requests, feedparser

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
TICKERS = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Dow": "^DJI", "KLCI": "^KLSE",
           "USD/MYR": "MYR=X", "Brent": "BZ=F", "US 10Y": "^TNX"}
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
MAX_AGE_H = 24
SHORT_NAMES = {"cnbc.com": "CNBC", "bbci.co.uk": "BBC", "aljazeera.com": "Al Jazeera",
               "malaymail.com": "Malay Mail", "techcrunch.com": "TechCrunch",
               "theverge.com": "The Verge", "hnrss.org": "Hacker News"}


def fetch_headlines():
    out, failed, seen, links = {}, [], set(), {}
    cutoff = time.time() - MAX_AGE_H * 3600
    for section, urls in FEEDS.items():
        items = []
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
                if " - " in title and "news.google" in url:  # Google News: "Headline - Outlet"
                    title, src_item = title.rsplit(" - ", 1)
                else:
                    src_item = src
                key = re.sub(r"\W+", "", title.lower())[:60]
                if not title or key in seen:
                    continue
                seen.add(key)
                summary = re.sub("<[^>]+>", "", html.unescape(e.get("summary", "")))[:200]
                n = len(links) + 1
                links[n] = (src_item, e.get("link", ""))
                items.append(f"- [[{n}]] {src_item}: {title} | {summary}")
        out[section] = items
    return out, failed, links


def fetch_markets():
    lines = []
    try:
        import yfinance as yf
        for name, tic in TICKERS.items():
            h = yf.Ticker(tic).history(period="5d")["Close"].dropna()
            if len(h) >= 2:
                last, prev = h.iloc[-1], h.iloc[-2]
                lines.append(f"{name} {last:,.2f} ({(last/prev-1)*100:+.2f}%)")
    except Exception as ex:
        lines.append(f"(market data unavailable: {ex.__class__.__name__})")
    return " | ".join(lines)


PROMPT = """You are a sharp, balanced chief of staff writing a morning brief for a Malaysian
semiconductor engineer and retail investor who wants to think like a CEO.
Priority: finance and business, then politics, then tech and AI.

Rules:
- Facts come ONLY from the headlines below; never invent facts or numbers.
- Each headline starts with its number in double brackets, e.g. [[12]], then its outlet.
  After every fact, cite it with that number exactly as given, e.g. [[12]]. Do not write outlet
  names or URLs yourself; the numbers become linked outlet names.
- Where outlets from different countries or sides frame a story differently, say so in one line,
  citing both numbers.
- Label every analysis line "View:" and every forecast "Scenario:" so facts and opinion stay apart.
- Explain any jargon in a few words the first time it appears.

Format for Telegram HTML: use <b>...</b> for section headers and the labels "Must read" /
"Worth knowing", <i>...</i> for View: and Scenario: lines, and "• " to start each bullet.
Put an empty line between sections. Use no other tags and no markdown (no * or #).
Write & as &amp; and < as &lt; in normal text.

Write, in this order:
1. Top line: the single biggest story in one sentence.
2. Sections US & World, Asia & Malaysia, Tech & AI: "Must read" (max 3) and "Worth knowing" (max 2),
   one line each: what happened [[n]] + why it matters.
3. "Connecting the dots": 2 to 3 links between stories in different sections:
   A + B -> likely next effect, and over what timeframe. Add a historical parallel if a strong one exists.
4. "CEO lens": for the 1 or 2 biggest themes, what a CEO of a Malaysian semiconductor or
   manufacturing firm would do this quarter: opportunity, risk, one decision.
5. "For you": 2 bullets for a Malaysian investor holding US tech and local funds.
6. "Dig deeper": 2 follow-up questions worth exploring today.

The market numbers are already shown above your text: do not repeat them as a block.
Skip sports, celebrity, crime and duplicates. Max 550 words. Be direct; no filler.

MARKETS (verified numbers, copy as-is): {markets}

HEADLINES:
{headlines}"""


def ask_gemini(markets, headlines):
    text = "\n\n".join(f"[{s}]\n" + "\n".join(v[:40]) for s, v in headlines.items())
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        params={"key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"parts": [{"text": PROMPT.format(markets=markets, headlines=text)}]}]},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def add_links(text, links):
    def link(m):
        n = int(m.group(1))
        if n not in links:
            return ""
        name, url = links[n]
        if not url.startswith("http"):
            return f"({html.escape(name)})"
        return f'(<a href="{html.escape(url, quote=True)}">{html.escape(name)}</a>)'
    return re.sub(r"\s*\[\[(\d+)\]\]", lambda m: " " + link(m), text)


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
        r = requests.post(url, data={"chat_id": chat, "text": c, "parse_mode": "HTML",
                                     "disable_web_page_preview": "true"}, timeout=30)
        if r.status_code == 400:  # bad HTML from the model: fall back to plain text
            r = requests.post(url, data={"chat_id": chat, "text": html.unescape(re.sub("<[^>]+>", "", c))},
                              timeout=30)
        r.raise_for_status()


if __name__ == "__main__":
    headlines, failed, links = fetch_headlines()
    markets = fetch_markets()
    brief = add_links(ask_gemini(markets, headlines), links)
    msg = f"<b>Markets</b>\n{html.escape(markets)}\n\n{brief}"
    if failed:
        msg += "\n\n<i>Feeds that failed today: " + html.escape(", ".join(failed)) + "</i>"
    send_telegram(msg)
    print(msg)
