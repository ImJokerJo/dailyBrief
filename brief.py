"""Daily news brief: RSS -> one Gemini call -> Telegram."""
import os, time, html, re, requests, feedparser

FEEDS = {
    "US & World": [
        "https://www.cnbc.com/id/100003114/device/rss/rss.html",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
    ],
    "Malaysia": [
        "https://www.thestar.com.my/rss/business/business-news",
        "https://www.malaymail.com/feed/rss/money",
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


def fetch_headlines():
    out, failed, seen = {}, [], set()
    cutoff = time.time() - MAX_AGE_H * 3600
    for section, urls in FEEDS.items():
        items = []
        for url in urls:
            feed = feedparser.parse(url, agent="Mozilla/5.0 news-brief")
            if not feed.entries:
                failed.append(url)
                continue
            for e in feed.entries[:25]:
                t = e.get("published_parsed") or e.get("updated_parsed")
                if t and time.mktime(t) < cutoff:
                    continue
                title = e.get("title", "").strip()
                key = re.sub(r"\W+", "", title.lower())[:60]
                if not title or key in seen:
                    continue
                seen.add(key)
                summary = re.sub("<[^>]+>", "", html.unescape(e.get("summary", "")))[:200]
                items.append(f"- {title} | {summary}")
        out[section] = items
    return out, failed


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


PROMPT = """You are writing a morning news brief for a Malaysian engineer and retail investor.
Priority: finance and business, then politics, then tech and AI.
Using ONLY the headlines below (do not invent facts or numbers), write:
- First line: the single biggest story in one sentence.
- For each section (US & World, Malaysia, Tech & AI): "Must read" (max 3) and "Worth knowing" (max 3),
  one line each: what happened + why it matters to him.
- Skip sports, celebrity, crime and duplicates. Max 250 words. Plain text, no markdown tables.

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


def send_telegram(msg):
    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage"
    for i in range(0, len(msg), 4000):
        requests.post(url, data={"chat_id": os.environ["TELEGRAM_CHAT_ID"],
                                 "text": msg[i:i+4000]}, timeout=30).raise_for_status()


if __name__ == "__main__":
    headlines, failed = fetch_headlines()
    markets = fetch_markets()
    brief = ask_gemini(markets, headlines)
    msg = f"Markets: {markets}\n\n{brief}"
    if failed:
        msg += "\n\n(Feeds that failed today: " + ", ".join(failed) + ")"
    send_telegram(msg)
    print(msg)
