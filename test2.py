# import os
# from dotenv import load_dotenv
# from newsapi import NewsApiClient

# # Load environment variables from .env
# load_dotenv()

# # Get API key from environment
# api_key = os.getenv("NEWS_API_KEY")

# # Init client
# newsapi = NewsApiClient(api_key=api_key)

# # Example request
# top_headlines = newsapi.get_top_headlines(
#     q='finance',
#     sources='bbc-news,the-verge',
#     language='en'
# )
# print(top_headlines)

# sources = newsapi.get_sources()

# for s in sources['sources']:
#     print(s['id'], "-", s['name'], "|", s['category'], "|", s['country'])

### Run 2 ###

# import os
# from dotenv import load_dotenv
# from newsapi import NewsApiClient
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser

# # --- Load API key from .env ---
# load_dotenv()
# api_key = os.getenv("NEWS_API_KEY")

# # --- Init NewsAPI client ---
# newsapi = NewsApiClient(api_key=api_key)

# # --- Fetch headlines from ESPN CricInfo ---
# headlines = newsapi.get_top_headlines(
#     sources="espn-cric-info",
#     language="en"
# )

# articles = headlines.get("articles", [])

# # --- Setup LangChain summarizer with Ollama ---
# llm = ChatOllama(model="llama3.1", temperature=0)
# parser = StrOutputParser()

# prompt = ChatPromptTemplate.from_template(
#     "You are a sports news summarizer.\n"
#     "If the headline or content is about Team India cricket, summarize it in 3-4 sentences.\n"
#     "If not, respond with 'Not related to Team India'.\n\n"
#     "Headline: {title}\n"
#     "Content: {content}\n"
#     "Summary:"
# )

# chain = prompt | llm | parser

# # --- Process articles ---
# for art in articles:
#     title = art.get("title", "")
#     content = art.get("content", "") or art.get("description", "")
#     summary = chain.invoke({"title": title, "content": content})
#     print(f"\n📰 {title}\n➡️ {summary}")

import os
import smtplib
import logging
from email.mime.text import MIMEText
from dotenv import load_dotenv
from newsapi import NewsApiClient
from apscheduler.schedulers.blocking import BlockingScheduler
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- Configure logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

# --- Load environment variables ---
load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
EMAIL_TO   = os.getenv("EMAIL_TO")

# --- Init NewsAPI client ---
newsapi = NewsApiClient(api_key=NEWS_API_KEY)

# --- Setup LangChain summarizer ---
llm = ChatOllama(model="llama3.1", temperature=0)
parser = StrOutputParser()
prompt = ChatPromptTemplate.from_template(
    "Summarize in 3-4 sentences if the article is about Team India cricket.\n"
    "If not, respond 'Not related to Team India'.\n\n"
    "Headline: {title}\nContent: {content}\nSummary:"
)
chain = prompt | llm | parser

def fetch_and_summarize():
    logging.info("Fetching headlines from ESPN CricInfo...")
    headlines = newsapi.get_top_headlines(sources="espn-cric-info", language="en")
    articles = headlines.get("articles", [])
    logging.info(f"Retrieved {len(articles)} articles")

    summaries = []
    for art in articles:
        title = art.get("title", "")
        content = art.get("content", "") or art.get("description", "")
        logging.info(f"Processing article: {title[:80]}...")
        summary = chain.invoke({"title": title, "content": content})
        if "Not related" not in summary:
            summaries.append(f"📰 {title}\n➡️ {summary}")
            logging.info("✔ Relevant to Team India, summary generated")
        else:
            logging.info("✘ Not related to Team India")

    if summaries:
        logging.info("Sending email with summaries...")
        send_email("\n\n".join(summaries))
        logging.info("Email sent successfully ✅")
    else:
        logging.info("No Team India articles found this cycle")

def send_email(body: str):
    msg = MIMEText(body, "plain")
    msg["Subject"] = "Team India News Update"
    msg["From"] = EMAIL_USER
    msg["To"] = EMAIL_TO

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            logging.info("Connecting to SMTP server...")
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)
    except Exception as e:
        logging.error(f"❌ Failed to send email: {e}")

# --- Scheduler: run every 5 minutes ---
scheduler = BlockingScheduler()
scheduler.add_job(fetch_and_summarize, "interval", minutes=5)

if __name__ == "__main__":
    logging.info("📡 Team India News Agent started... running every 5 minutes")
    scheduler.start()