
import asyncio
import logging
import time
from typing import TypedDict, List, Dict, Any, Optional, Tuple
from langchain_community.document_loaders import RSSFeedLoader
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langgraph.graph import StateGraph, END

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

feeds = [
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://cricketaddictor.com/feed/"
]

class FeedState(TypedDict, total=False):
    url: str
    top_n: int
    docs: List[Any]
    labels: List[Optional[str]]
    sources: List[Optional[str]]
    finance: List[Dict[str, Any]]
    cricket: List[Dict[str, Any]]
    out: Any
    load_timeout_s: int
    llm_concurrency: int
    conf_thresh: float

llm = ChatOllama(model="llama3.1:8b", temperature=0)
parser = JsonOutputParser()

finance_prompt = ChatPromptTemplate.from_template(
    "You are a strict binary classifier. Answer if this news item is about equities/stock markets, specific companies, or mutual funds.\n"
    "Include: stocks/equities, indices (Nifty/Sensex/NSE/BSE/FTSE/S&P/Dow), listed companies, earnings/results, guidance, dividends, buybacks, IPOs/rights issues, SEBI/SEC actions, M&A/spin-offs, broker/ratings reports, AMCs, mutual funds, SIPs, NAVs, ETFs.\n"
    "Exclude: general geopolitics, protests, macroeconomics unless directly tied to a market move or a listed company.\n"
    "Return only JSON with keys: is, confidence, reason.\n"
    "Example: {{\"is\": true, \"confidence\": 0.83, \"reason\": \"Mentions company earnings and stock movement\"}}\n\n"
    "Title: {title}\nSummary: {summary}\nFull: {content}\nJSON:"
)

cricket_prompt = ChatPromptTemplate.from_template(
    "You are a strict binary classifier. Answer if this news item is about the sport of cricket.\n"
    "Include: matches, players, teams, series, ICC/BCCI, IPL/WPL, selections, injuries, stats, schedules, venues.\n"
    "Exclude: anything not about the sport of cricket.\n"
    "Return only JSON with keys: is, confidence, reason.\n"
    "Example: {{\"is\": true, \"confidence\": 0.91, \"reason\": \"Match preview with squads and venue\"}}\n\n"
    "Title: {title}\nSummary: {summary}\nFull: {content}\nJSON:"
)

finance_chain = finance_prompt | llm | parser
cricket_chain = cricket_prompt | llm | parser

def pretty(doc):
    m = doc.metadata or {}
    return {"title": m.get("title"), "link": m.get("link"), "published": m.get("published"), "summary": m.get("summary")}

async def llm_check(chain, doc) -> Tuple[bool, float, str]:
    m = doc.metadata or {}
    t0 = time.perf_counter()
    out = await chain.ainvoke({"title": m.get("title","") or "", "summary": m.get("summary","") or "", "content": doc.page_content or ""})
    is_flag = bool(out.get("is", False))
    conf = float(out.get("confidence", 0))
    reason = str(out.get("reason", "")).strip()
    elapsed = time.perf_counter() - t0
    logging.debug(f"llm_check elapsed={elapsed:.2f}s is={is_flag} conf={conf:.2f}")
    return is_flag, conf, reason

async def decide_label(doc, source: str, conf_thresh: float) -> Tuple[Optional[str], str, Dict[str, Any]]:
    m = doc.metadata or {}
    title = m.get("title","") or ""
    try:
        f_is, f_conf, f_reason = await llm_check(finance_chain, doc)
        c_is, c_conf, c_reason = await llm_check(cricket_chain, doc)
    except Exception as e:
        logging.warning(f"[{source}] llm:error '{title[:80]}' {e}")
        return None, "llm_fail_drop", {"f_conf": None, "c_conf": None}

    details = {"f_conf": f_conf, "c_conf": c_conf}

    f_pass = f_is and f_conf >= conf_thresh
    c_pass = c_is and c_conf >= conf_thresh

    if f_pass and not c_pass:
        logging.info(f"[{source}] classify:llm_finance | conf={f_conf:.2f} | {title[:80]}")
        return "finance", "llm_finance", details
    if c_pass and not f_pass:
        logging.info(f"[{source}] classify:llm_cricket | conf={c_conf:.2f} | {title[:80]}")
        return "cricket", "llm_cricket", details
    if f_pass and c_pass:
        if f_conf != c_conf:
            label = "finance" if f_conf > c_conf else "cricket"
            logging.info(f"[{source}] classify:llm_tie_break_conf -> {label} | f={f_conf:.2f} c={c_conf:.2f} | {title[:80]}")
            return label, "llm_tie_break", details
        label = "finance" if "ft.com" in source else "cricket"
        logging.info(f"[{source}] classify:llm_tie_break_domain -> {label} | {title[:80]}")
        return label, "llm_tie_break", details

    logging.info(f"[{source}] drop:llm_fail | f={f_is}({f_conf:.2f}) c={c_is}({c_conf:.2f}) | {title[:80]}")
    return None, "llm_fail_drop", details

async def load_node(state: FeedState) -> FeedState:
    url = state["url"]
    top_n = state.get("top_n", 5)
    timeout_s = state.get("load_timeout_s", 60)
    logging.info(f"[{url}] load:start")
    t0 = time.perf_counter()
    loader = RSSFeedLoader(urls=[url], nlp=True)
    try:
        loop = asyncio.get_running_loop()
        docs = await asyncio.wait_for(loop.run_in_executor(None, loader.load), timeout=timeout_s)
        docs = docs[:top_n]
        elapsed = time.perf_counter() - t0
        logging.info(f"[{url}] load:done items={len(docs)} time={elapsed:.2f}s top_n={top_n}")
        return {**state, "docs": docs}
    except asyncio.TimeoutError:
        elapsed = time.perf_counter() - t0
        logging.error(f"[{url}] load:timeout after {elapsed:.2f}s")
        return {**state, "docs": []}
    except Exception as e:
        elapsed = time.perf_counter() - t0
        logging.error(f"[{url}] load:error {e} after {elapsed:.2f}s")
        return {**state, "docs": []}

async def classify_node(state: FeedState) -> FeedState:
    url = state["url"]
    docs = state.get("docs", [])
    if not docs:
        logging.warning(f"[{url}] classify:skip no docs")
        return {**state, "labels": [], "sources": []}

    concurrency = state.get("llm_concurrency", 4)
    conf_thresh = state.get("conf_thresh", 0.6)
    logging.info(f"[{url}] classify:start count={len(docs)} concurrency={concurrency} policy=llm_only")
    t0 = time.perf_counter()
    labels: List[Optional[str]] = [None] * len(docs)
    sources: List[Optional[str]] = [None] * len(docs)
    sem = asyncio.Semaphore(concurrency)
    out_q = state.get("out", None)

    async def worker(i, d):
        async with sem:
            label, by, details = await decide_label(d, url, conf_thresh)
            labels[i] = label
            sources[i] = by
            if label:
                item = pretty(d)
                if out_q:
                    await out_q.put({"feed": url, "label": label, "by": by, "signals": details, "item": item})
            else:
                title = (d.metadata or {}).get("title","")
                logging.debug(f"[{url}] drop:unqualified by={by} | {details} | '{title[:80]}'")

    tasks = [asyncio.create_task(worker(i, d)) for i, d in enumerate(docs)]
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - t0
    logging.info(f"[{url}] classify:done time={elapsed:.2f}s")
    return {**state, "labels": labels, "sources": sources}

async def aggregate_node(state: FeedState) -> FeedState:
    url = state["url"]
    docs = state.get("docs", [])
    labels = state.get("labels", [])
    finance_docs = [pretty(d) for d, l in zip(docs, labels) if l == "finance"]
    cricket_docs = [pretty(d) for d, l in zip(docs, labels) if l == "cricket"]
    seen = set()
    finance = []
    for x in finance_docs:
        key = x.get("link") or x.get("title")
        if key and key not in seen:
            seen.add(key)
            finance.append(x)
    seen = set()
    cricket = []
    for x in cricket_docs:
        key = x.get("link") or x.get("title")
        if key and key not in seen:
            seen.add(key)
            cricket.append(x)
    logging.info(f"[{url}] aggregate: finance={len(finance)} cricket={len(cricket)}")
    return {**state, "finance": finance, "cricket": cricket}

def build_graph():
    g = StateGraph(FeedState)
    g.add_node("load", load_node)
    g.add_node("classify", classify_node)
    g.add_node("aggregate", aggregate_node)
    g.set_entry_point("load")
    g.add_edge("load", "classify")
    g.add_edge("classify", "aggregate")
    g.add_edge("aggregate", END)
    return g.compile()

async def stream_consumer(q: asyncio.Queue):
    try:
        while True:
            msg = await q.get()
            if msg is None:
                break
            feed = msg.get("feed")
            label = msg.get("label")
            by = msg.get("by")
            signals = msg.get("signals", {})
            item = msg.get("item", {})
            title = item.get("title")
            link = item.get("link")
            f_conf = signals.get("f_conf")
            c_conf = signals.get("c_conf")
            print(f"[STREAM] {label.upper():7s} by={by:14s} | f_conf={f_conf} c_conf={c_conf} | {feed} | {title} | {link}")
    except asyncio.CancelledError:
        pass

async def run_agent(url: str, out_q: asyncio.Queue, top_n: int = 5, load_timeout_s: int = 60, llm_concurrency: int = 4, conf_thresh: float = 0.6) -> Dict[str, List[Dict]]:
    graph = build_graph()
    result = await graph.ainvoke({
        "url": url,
        "top_n": top_n,
        "docs": [],
        "labels": [],
        "sources": [],
        "finance": [],
        "cricket": [],
        "out": out_q,
        "load_timeout_s": load_timeout_s,
        "llm_concurrency": llm_concurrency,
        "conf_thresh": conf_thresh
    })
    return {"finance": result.get("finance", []), "cricket": result.get("cricket", [])}

async def main():
    q = asyncio.Queue()
    consumer_task = asyncio.create_task(stream_consumer(q))
    tasks = [
        run_agent(u, q, top_n=5, load_timeout_s=60, llm_concurrency=4, conf_thresh=0.6)
        for u in feeds
    ]
    results = await asyncio.gather(*tasks)
    await q.put(None)
    await consumer_task
    finance = [x for r in results for x in r["finance"]]
    cricket = [x for r in results for x in r["cricket"]]
    print("Finance:", len(finance))
    for x in finance[:5]:
        print(x)
    print("Cricket:", len(cricket))
    for x in cricket[:5]:
        print(x)

if __name__ == "__main__":
    asyncio.run(main())
