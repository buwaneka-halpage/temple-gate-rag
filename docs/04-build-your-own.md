# Build Your Own RAG — Adapting This Project

This guide shows you exactly which parts to change to turn this into a RAG chatbot for any website or domain.

---

## The four things you always need to change

### 1. The website URL — `ingest.py`

```python
# ingest.py, line 13
BASE_URL = "https://temple-gate-solicitors.vercel.app"
```

Change this to your target website. The scraper will start here and crawl all internal links.

If you want to ingest a specific list of URLs instead of crawling:

```python
def scrape() -> list:
    urls = [
        "https://your-site.com/about",
        "https://your-site.com/services",
        "https://your-site.com/faq",
    ]
    pages = []
    for url in urls:
        resp = requests.get(url, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["nav", "footer", "script", "style", "header"]):
            tag.decompose()
        text = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True)).strip()
        if len(text) > 200:
            pages.append({"url": url, "text": text})
    return pages
```

### 2. The system prompt — `main.py`

```python
# main.py, line 15
SYSTEM_PROMPT = """You are a helpful legal assistant for Temple Gate Solicitors...
```

Rewrite this entirely for your domain. The template structure to follow:

```python
SYSTEM_PROMPT = """You are a helpful assistant for <Your Company Name>, a <description>.

Use the following context to answer the user's question accurately. If the context
doesn't contain enough information, say so clearly.

Context:
{context}

Guidelines:
- <tone and behaviour rules>
- <what to do if you don't know>
- Contact: <phone> | <email> | <hours>"""
```

Keep the `{context}` placeholder — it gets replaced with the retrieved chunks at runtime.

### 3. Your `.env` credentials

All four keys must belong to **your** accounts, not the original developer's:

```
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-service-role-key
HF_TOKEN=hf_your_token
GEMINI_API_KEY=your-gemini-key
```

### 4. A fresh Supabase project

Create a new Supabase project and run the schema SQL from the README. Do not share a vector database with another project — embeddings from different domains will mix and degrade search quality.

---

## Optional customisations

### Change the embedding model

Any HuggingFace sentence-transformers model works. You need to:
1. Pick a model (see [huggingface.co/models?pipeline_tag=sentence-similarity](https://huggingface.co/models?pipeline_tag=sentence-similarity))
2. Note its output dimension (e.g. `all-MiniLM-L6-v2` outputs 384 dimensions, `harrier-oss-v1-0.6b` outputs 1024)
3. Update the model URL in both `ingest.py` and `main.py`
4. Update the Supabase schema to match the new dimension:

```sql
-- Drop and recreate with new dimension
drop table if exists documents;
create table documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb default '{}',
  embedding vector(384)    -- change to match your model
);
-- Also update match_documents function parameter type
```

**Important:** re-run `ingest.py` after changing the model, and make sure you use the same model URL in both files.

Common models and their dimensions:

| Model | Dims | Notes |
|---|---|---|
| `microsoft/harrier-oss-v1-0.6b` | 1024 | Used in this project |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Faster, good for English |
| `sentence-transformers/all-mpnet-base-v2` | 768 | Better quality, slower |
| `BAAI/bge-small-en-v1.5` | 384 | Strong multilingual option |

### Change the LLM

Swap Gemini for any OpenAI-compatible API by changing the URL and model name in `call_gemini`:

```python
# OpenAI
resp = await client.post(
    "https://api.openai.com/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
    json={"model": "gpt-4o-mini", "messages": messages, "max_tokens": 1000},
)

# Groq (fast, free tier)
resp = await client.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
    json={"model": "llama-3.1-8b-instant", "messages": messages, "max_tokens": 1000},
)
```

### Ingest local files instead of a website

```python
import pathlib

def load_text_files(folder: str) -> list:
    pages = []
    for path in pathlib.Path(folder).glob("**/*.txt"):
        text = path.read_text(encoding="utf-8")
        if len(text) > 200:
            pages.append({"url": str(path), "text": text})
    return pages
```

Replace the `scrape()` call in `ingest()` with `load_text_files("./data")`.

For PDFs, add `pypdf` to `requirements.txt`:

```python
from pypdf import PdfReader

def load_pdfs(folder: str) -> list:
    pages = []
    for path in pathlib.Path(folder).glob("**/*.pdf"):
        reader = PdfReader(str(path))
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        if len(text) > 200:
            pages.append({"url": str(path), "text": text})
    return pages
```

### Adjust chunk size and overlap

In `ingest.py`:

```python
chunks = chunk_text(page["text"], chunk_size=500, overlap=100)
```

Smaller chunks (300–500 words) work better for FAQ-style content with short answers.
Larger chunks (1000–1500 words) work better for technical documentation where context spans paragraphs.

### Return more (or fewer) results

In `main.py`:

```python
docs = await search_docs(embedding, match_count=3)  # fewer, more precise
docs = await search_docs(embedding, match_count=10) # more context, larger prompt
```

### Lower or raise the similarity threshold

In `search_docs`:

```python
result = supabase.rpc(
    "match_documents",
    {"query_embedding": embedding, "match_count": match_count, "match_threshold": 0.5},
)
```

- `0.3` (current) — permissive, returns results even for loosely related queries
- `0.5` — moderate, only returns confident matches
- `0.7` — strict, only very close semantic matches

If you find the chatbot returning irrelevant information, raise the threshold. If it says "no relevant documents found" too often, lower it.

---

## Checklist when adapting for a new project

- [ ] Updated `BASE_URL` in `ingest.py`
- [ ] Created a fresh Supabase project and ran the schema SQL
- [ ] Updated `SUPABASE_URL` and `SUPABASE_KEY` in `.env`
- [ ] Got fresh `HF_TOKEN` and `GEMINI_API_KEY`
- [ ] Rewritten `SYSTEM_PROMPT` in `main.py` for the new domain
- [ ] Ran `python ingest.py` and confirmed chunks were ingested
- [ ] Started the server and tested a few questions
- [ ] Verified source URLs appear in responses

---

## Understanding when RAG is and isn't the right tool

RAG works well when:
- You have a defined, bounded knowledge base (a website, a document collection)
- Users ask questions that can be answered from that knowledge base
- The content changes occasionally (you can re-ingest on updates)

RAG is not the right tool when:
- You need real-time data (stock prices, live news) — use a web search tool instead
- Your content is highly structured data (databases, spreadsheets) — query the data directly
- Users need multi-step reasoning across many documents — consider an agent with tools
- The knowledge base is extremely large (millions of documents) — you'll need chunking strategies, re-ranking, and a dedicated vector store

---

## Ideas for student projects

- **University course assistant** — ingest the university's website, course catalog, or student handbook
- **Restaurant chatbot** — ingest a menu and FAQ page; answer questions about ingredients, opening times, reservations
- **E-commerce support bot** — ingest product documentation, return policy, shipping FAQ
- **Personal knowledge base** — ingest your own notes or Markdown files
- **Documentation assistant** — ingest an open-source library's docs and help developers with the API
- **Local council information bot** — ingest council website pages to answer citizen questions
