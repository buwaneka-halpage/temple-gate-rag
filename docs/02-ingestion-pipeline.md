# The Ingestion Pipeline — `ingest.py` walkthrough

This document walks through every part of `ingest.py`. Run this script once to populate your vector database with the website's content. Re-run it any time the site content changes.

---

## Overview

```
scrape()  →  chunk_text()  →  get_embedding()  →  Supabase insert
```

Three functions, one `ingest()` orchestrator that calls them all.

---

## Step 1 — Scraping the website

```python
BASE_URL = "https://temple-gate-solicitors.vercel.app"

def scrape(max_pages: int = 15) -> list:
    visited, to_visit, pages = set(), [BASE_URL], []

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        ...
```

This is a **BFS (breadth-first) web crawler**. It starts at the homepage, fetches it, collects all links, adds them to `to_visit`, and keeps going until it has visited `max_pages` pages.

`visited` is a set so we never fetch the same URL twice. `to_visit` is a queue (we use `.pop(0)` to take from the front — FIFO order, which gives breadth-first traversal).

### Cleaning the HTML

```python
for tag in soup(["nav", "footer", "script", "style", "header"]):
    tag.decompose()

text = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True)).strip()
```

We strip navigation, footer, scripts, and styles before extracting text. These elements are noise — they don't contain the useful content you want in your vector database. `re.sub(r"\s+", " ", ...)` collapses multiple spaces/newlines into a single space.

### Filtering short pages

```python
if len(text) > 200:
    pages.append({"url": url, "text": text})
```

Pages with fewer than 200 characters are skipped — they're probably redirects, empty pages, or error pages.

### Staying within the same domain

```python
href = urljoin(BASE_URL, a["href"]).split("?")[0].split("#")[0]
if href.startswith(BASE_URL) and href not in visited:
    to_visit.append(href)
```

`urljoin` converts relative URLs (`/about`) to absolute ones (`https://temple-gate-solicitors.vercel.app/about`). We strip query strings and fragment anchors (the `?` and `#` parts) to avoid duplicates. We only follow links that stay on the same domain.

### Polite crawling

```python
time.sleep(0.5)
```

Half a second between requests. This is basic web scraping etiquette — don't hammer the server.

---

## Step 2 — Chunking

```python
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks
```

This splits a long page into overlapping windows of words.

### Why chunk?

Embedding models work best on short, focused texts. A 5,000-word page produces a single average vector that captures everything and therefore captures nothing specifically. Chunking lets each vector represent a narrower topic, which improves retrieval precision.

### Why overlap?

If a sentence happens to fall at a chunk boundary, its meaning gets split between two chunks. Overlap (150 words here) ensures that no important sentence is cut in half — the same words appear in two consecutive chunks.

```
Chunk 1: words 0–799
Chunk 2: words 650–1449   ← 150 words of overlap with chunk 1
Chunk 3: words 1300–2099  ← 150 words of overlap with chunk 2
```

### Choosing chunk size

800 words is a reasonable default. Smaller chunks (300–400 words) give more precise retrieval but more noise. Larger chunks (1500+ words) give more context per result but are harder to embed accurately. For most use cases, 500–1000 words works well.

---

## Step 3 — Embedding

```python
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
```

We send each chunk to the HuggingFace Inference API and get back a 1024-dimensional vector.

### Why `result[0] if isinstance(result[0], list) else result`?

The HuggingFace API can return the embedding in two shapes depending on the model:
- `[[0.1, 0.2, ...]]` — a list wrapping the vector (batch of 1)
- `[0.1, 0.2, ...]` — the vector directly

This line handles both: if the first element is a list, unwrap it; otherwise use the response as-is.

### The 30-second timeout

HuggingFace Inference API uses free shared infrastructure. On a cold start, the model may need up to 30 seconds to load. If ingestion fails with a timeout on the first run, wait a minute and try again.

---

## Step 4 — Storing in Supabase

```python
# Clear existing documents
supabase.table("documents").delete().neq("id", 0).execute()

# Insert each chunk
supabase.table("documents").insert({
    "content": chunk,
    "metadata": {"url": page["url"]},
    "embedding": embedding,
}).execute()
```

### Why delete first?

This gives you a clean rebuild. If you re-ingest after a website update, you don't end up with stale content mixed with new content. The `.neq("id", 0)` is a trick — Supabase requires a filter on delete operations, so we use "delete where id != 0" which matches everything.

### The metadata field

`metadata` is a JSON column. We store the source URL so that when the chatbot retrieves a chunk, it can show the user which page the information came from. You could store other things here too: page title, section heading, scrape date, etc.

---

## The full `ingest()` orchestrator

```python
def ingest():
    pages = scrape()
    supabase.table("documents").delete().neq("id", 0).execute()

    total = 0
    for page in pages:
        chunks = chunk_text(page["text"])
        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            supabase.table("documents").insert({
                "content": chunk,
                "metadata": {"url": page["url"]},
                "embedding": embedding,
            }).execute()
            total += 1
            time.sleep(0.3)  # avoid hammering HuggingFace API

    print(f"Done! Ingested {total} chunks.")
```

`time.sleep(0.3)` between embeddings avoids hitting HuggingFace's rate limits on free-tier accounts.

---

## Supabase schema recap

The SQL you ran during setup creates:

| Component | Purpose |
|---|---|
| `vector` extension | Adds the `vector` data type to PostgreSQL |
| `documents` table | Stores `content`, `metadata`, and `embedding` |
| `ivfflat` index | Approximate nearest-neighbour index for fast similarity search |
| `match_documents` function | SQL function that runs the cosine similarity query |

The `ivfflat` index (Inverted File Flat) organises vectors into clusters so Postgres doesn't have to compare every single stored vector — it only compares vectors in nearby clusters. The `lists = 100` means 100 clusters; increase this for larger datasets.

---

## Next

Read [03-query-pipeline.md](03-query-pipeline.md) to see how `main.py` retrieves and answers at chat time.
