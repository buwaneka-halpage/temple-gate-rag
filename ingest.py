import os
import re
import time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
BASE_URL = "https://temple-gate-solicitors.vercel.app"


def get_embedding(text: str) -> list:
    resp = requests.post(
        "https://router.huggingface.co/hf-inference/models/microsoft/harrier-oss-v1-0.6b",
        headers={"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"},
        json={"inputs": text},
        timeout=30,
    )
    resp.raise_for_status()
    result = resp.json()
    return result[0] if isinstance(result[0], list) else result


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def scrape(max_pages: int = 15) -> list:
    visited, to_visit, pages = set(), [BASE_URL], []

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            for tag in soup(["nav", "footer", "script", "style", "header"]):
                tag.decompose()

            text = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True)).strip()
            if len(text) > 200:
                pages.append({"url": url, "text": text})

            visited.add(url)

            for a in soup.find_all("a", href=True):
                href = urljoin(BASE_URL, a["href"]).split("?")[0].split("#")[0]
                if href.startswith(BASE_URL) and href not in visited:
                    to_visit.append(href)

            time.sleep(0.5)
        except Exception as e:
            print(f"  Skipping {url}: {e}")

    return pages


def ingest():
    print(f"Scraping {BASE_URL}...")
    pages = scrape()
    print(f"Scraped {len(pages)} pages")

    # Clear existing documents
    supabase.table("documents").delete().neq("id", 0).execute()
    print("Cleared existing documents")

    total = 0
    for page in pages:
        chunks = chunk_text(page["text"])
        for i, chunk in enumerate(chunks):
            try:
                embedding = get_embedding(chunk)
                supabase.table("documents").insert({
                    "content": chunk,
                    "metadata": {"url": page["url"]},
                    "embedding": embedding,
                }).execute()
                total += 1
                print(f"  [{total}] {page['url']} chunk {i + 1}/{len(chunks)}")
                time.sleep(0.3)
            except Exception as e:
                print(f"  Error: {e}")

    print(f"\nDone! Ingested {total} chunks.")


if __name__ == "__main__":
    ingest()
