import os
import datetime
from dotenv import load_dotenv
from newsapi import NewsApiClient

# --- Load environment variables ---
load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# --- Init NewsAPI client ---
newsapi = NewsApiClient(api_key=NEWS_API_KEY)

# --- Calculate last 1 hour window ---
now = datetime.datetime.utcnow()
one_hour_ago = now - datetime.timedelta(hours=24)

print(now)
# Format dates correctly (YYYY-MM-DDTHH:MM:SS)
from_param = one_hour_ago.strftime("%Y-%m-%dT%H:%M:%S")
to_param   = now.strftime("%Y-%m-%dT%H:%M:%S")

# --- Fetch recent Team India cricket news ---
headlines = newsapi.get_everything(
    q="cricket",
    language="en",
    sort_by="publishedAt"
)

articles = headlines.get("articles", [])

print(f"Fetched {len(articles)} Team India articles in the last 1 hour\n")

for art in articles:
    print("📰", art.get("title", "No title"))
    print("➡️", art.get("description", "No description"))
    print("Published at:", art.get("publishedAt", "Unknown"))
    print("-" * 80)