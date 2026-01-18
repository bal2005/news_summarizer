from ollama import chat
from ollama import ChatResponse

response: ChatResponse = chat(model='llama3.1', messages=[
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
])
print(response['message']['content'])
# or access fields directly from the response object
print(response.message.content)

# from langchain_community.document_loaders import RSSFeedLoader
# urls = ["https://news.ycombinator.com/rss"]
# loader = RSSFeedLoader(urls=urls)
# data = loader.load()
# print(data[0].page_content)
# #print(data[0].page_content)


# from langchain_community.document_loaders import RSSFeedLoader
# from pprint import pprint

# import nltk
# # nltk.download('punkt_tab')

# urls = ["https://timesofindia.indiatimes.com/rssfeedstopstories.cms","https://www.indiatoday.in/rss/1206578","https://www.thehindu.com/news/national/?service=rss","https://www.business-standard.com/rss/latest.rss"]
# loader = RSSFeedLoader(urls=urls,nlp=True)
# docs = loader.load()

# print(type(docs), len(docs))          # list of Documents
# print(type(docs[1]))                  # <class 'langchain_core.documents.base.Document'>

# # Show first Document fields
# print("=== First Document ===")
# print("page_content (truncated):")
# print(docs[1].page_content, "...\n")   # avoid dumping everything

# print("metadata keys:", list(docs[0].metadata.keys()))
# print("metadata:")
# pprint(docs[1].metadata)

# pprint(docs[1].metadata["keywords"])

# pprint(docs[1].metadata["summary"])






# import asyncio
# import logging
# import time
# from typing import List, Dict
# from langchain_community.document_loaders import RSSFeedLoader
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import JsonOutputParser

# logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

# feeds = [
#     "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
#     "https://www.indiatoday.in/rss/1206578",
#     "https://www.thehindu.com/news/national/?service=rss"
# ]

# llm = ChatOllama(model="llama3.1:8b", temperature=0)
# parser = JsonOutputParser()
# prompt = ChatPromptTemplate.from_template(
#     "Classify the news item into one of: finance, cricket, other.\n"
#     "Only label as finance if the primary topic is about markets, banking, monetary policy, earnings, investments, or macroeconomics.\n"
#     "Do not label as finance if economics is incidental to politics, conflict, or protests.\n"
#     "Only label as cricket if the primary topic is the sport of cricket (matches, players, teams, series, ICC/BCCI, IPL/WPL), not metaphors of 'cricket'.\n"
#     "Return JSON with keys: label, reason.\n\n"
#     "Title: {title}\nSummary: {summary}\nFull: {content}\n"
#     "JSON:"
# )
# chain = prompt | llm | parser

# def pretty(doc):
#     m = doc.metadata or {}
#     return {
#         "title": m.get("title"),
#         "link": m.get("link"),
#         "published": m.get("published"),
#         "summary": m.get("summary")
#     }

# async def classify_doc(doc):
#     m = doc.metadata or {}
#     title = m.get("title", "")
#     summary = m.get("summary", "")
#     content = doc.page_content or ""
#     t0 = time.perf_counter()
#     try:
#         out = await chain.ainvoke({"title": title, "summary": summary, "content": content})
#         label = str(out.get("label", "other")).lower().strip()
#         if label not in {"finance", "cricket"}:
#             label = "other"
#         elapsed = time.perf_counter() - t0
#         logging.debug(f"LLM classified '{title[:80]}' -> {label} in {elapsed:.2f}s")
#         return label
#     except Exception as e:
#         elapsed = time.perf_counter() - t0
#         logging.warning(f"LLM classification failed for '{title[:80]}' after {elapsed:.2f}s: {e}")
#         return "other"

# async def feed_agent(url: str, top_n: int = 5, max_concurrency: int = 4, load_timeout_s: int = 60) -> Dict[str, List[Dict]]:
#     logging.info(f"[{url}] load:start")
#     t0 = time.perf_counter()
#     loader = RSSFeedLoader(urls=[url], nlp=True)
#     try:
#         loop = asyncio.get_running_loop()
#         docs = await asyncio.wait_for(loop.run_in_executor(None, loader.load), timeout=load_timeout_s)
#     except asyncio.TimeoutError:
#         logging.error(f"[{url}] load:timeout after {load_timeout_s}s")
#         return {"finance": [], "cricket": []}
#     except Exception as e:
#         logging.error(f"[{url}] load:error {e}")
#         return {"finance": [], "cricket": []}
#     load_elapsed = time.perf_counter() - t0
#     if not docs:
#         logging.warning(f"[{url}] load:empty in {load_elapsed:.2f}s")
#         return {"finance": [], "cricket": []}
#     docs = docs[:top_n]
#     logging.info(f"[{url}] load:done items_total={len(docs)} time={load_elapsed:.2f}s top_n={top_n}")

#     logging.info(f"[{url}] classify:start count={len(docs)}")
#     t1 = time.perf_counter()
#     sem = asyncio.Semaphore(max_concurrency)
#     async def guarded(d):
#         async with sem:
#             return await classify_doc(d)
#     try:
#         labels = await asyncio.gather(*[guarded(d) for d in docs])
#     except Exception as e:
#         logging.error(f"[{url}] classify:error {e}")
#         labels = ["other"] * len(docs)
#     classify_elapsed = time.perf_counter() - t1
#     logging.info(f"[{url}] classify:done time={classify_elapsed:.2f}s")

#     finance_docs = [pretty(d) for d, l in zip(docs, labels) if l == "finance"]
#     cricket_docs = [pretty(d) for d, l in zip(docs, labels) if l == "cricket"]

#     seen = set()
#     finance = []
#     for x in finance_docs:
#         key = x.get("link") or x.get("title")
#         if key and key not in seen:
#             seen.add(key)
#             finance.append(x)

#     seen = set()
#     cricket = []
#     for x in cricket_docs:
#         key = x.get("link") or x.get("title")
#         if key and key not in seen:
#             seen.add(key)
#             cricket.append(x)

#     logging.info(f"[{url}] aggregate: finance={len(finance)} cricket={len(cricket)} total_labels={len(labels)}")
#     return {"finance": finance, "cricket": cricket}

# async def main():
#     logging.info("orchestrator:start")
#     t0 = time.perf_counter()
#     tasks = [feed_agent(u, top_n=5, max_concurrency=4, load_timeout_s=60) for u in feeds]
#     results = await asyncio.gather(*tasks)
#     finance = [item for r in results for item in r["finance"]]
#     cricket = [item for r in results for item in r["cricket"]]
#     elapsed = time.perf_counter() - t0
#     logging.info(f"orchestrator:done time={elapsed:.2f}s finance_total={len(finance)} cricket_total={len(cricket)}")

#     print("Finance:", len(finance))
#     for x in finance[:5]:
#         print(x)
#     print("Cricket:", len(cricket))
#     for x in cricket[:5]:
#         print(x)

# if __name__ == "__main__":
#     asyncio.run(main())




