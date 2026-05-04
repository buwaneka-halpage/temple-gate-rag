# Temple Gate RAG Chatbot — Learning Guide

A real-world **Retrieval-Augmented Generation (RAG)** chatbot built for a UK law firm. The app scrapes a website, stores the content as semantic embeddings in a vector database, and uses an LLM to answer questions grounded in that content.

This repo is designed as a teaching project. Read through it to understand how RAG works end to end — then adapt it for any domain you like.

---

## What you will learn

- What RAG is and why it exists
- How to scrape and chunk a website into a vector database
- How semantic search (embeddings + cosine similarity) works
- How to wire an LLM to retrieved context to get grounded answers
- How to build a minimal chat API with FastAPI
- How to deploy the whole thing to a VPS

---

## The stack

| Layer | Tool | Why |
|---|---|---|
| Web framework | FastAPI | Async, fast, minimal boilerplate |
| Vector database | Supabase + pgvector | Free tier, Postgres-native, SQL you already know |
| Embeddings | HuggingFace Inference API | No local GPU needed, free tier available |
| LLM | Google Gemini 2.5 Flash | Fast, free quota, OpenAI-compatible API |
| Scraping | requests + BeautifulSoup | Standard, no overhead |

---

## High-level architecture

```
INGESTION (run once / on content change)
─────────────────────────────────────────────────────────
Website → Scraper → Text Chunks → HuggingFace Embeddings → Supabase


QUERY (every chat message)
─────────────────────────────────────────────────────────
User Question
    │
    ▼
HuggingFace (embed the question)
    │
    ▼
Supabase pgvector (find the most similar chunks)
    │
    ▼
Gemini LLM (answer the question using those chunks as context)
    │
    ▼
Response + source URLs → Browser
```

---

## Project structure

```
temple-gate-rag/
├── ingest.py          # Pipeline 1: scrape → chunk → embed → store
├── main.py            # Pipeline 2: embed query → search → generate
├── requirements.txt
├── .env               # Your secret keys (never commit this)
├── .env.example       # Template showing which keys are needed
├── static/
│   └── index.html     # Vanilla JS chat UI
└── docs/
    ├── 01-what-is-rag.md          # RAG concepts explained
    ├── 02-ingestion-pipeline.md   # ingest.py walkthrough
    ├── 03-query-pipeline.md       # main.py walkthrough
    └── 04-build-your-own.md       # Adapt this for your own project
```

---

## Quick start

### 1. Clone and install

```bash
git clone <repo-url> temple-gate-rag
cd temple-gate-rag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up Supabase

1. Create a free project at [supabase.com](https://supabase.com)
2. Open **SQL Editor** and run this schema:

```sql
create extension if not exists vector;

create table if not exists documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb default '{}',
  embedding vector(1024)
);

create index documents_embedding_idx
  on documents using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

alter table documents enable row level security;
create policy "service role full access" on documents
  using (true) with check (true);

create or replace function match_documents(
  query_embedding vector(1024),
  match_count int default 5,
  match_threshold float default 0.3
)
returns table (id bigint, content text, metadata jsonb, similarity float)
language sql stable as $$
  select id, content, metadata,
         1 - (embedding <=> query_embedding) as similarity
  from documents
  where 1 - (embedding <=> query_embedding) >= match_threshold
  order by embedding <=> query_embedding
  limit match_count;
$$;
```

### 3. Get API keys

| Key | Where |
|---|---|
| `SUPABASE_URL` | Supabase Dashboard → Settings → API → Project URL |
| `SUPABASE_KEY` | Supabase Dashboard → Settings → API → `service_role` secret |
| `HF_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → New token (Read) |
| `GEMINI_API_KEY` | [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) → Create API key |

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in the four keys above
```

### 5. Ingest the website

```bash
python ingest.py
```

This takes ~2–3 minutes on a cold start (the HuggingFace model needs to warm up). You should see it printing chunk numbers as it goes.

### 6. Start the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000) and start chatting.

---

## Learning path

If you are new to RAG, read the docs in order:

1. **[What is RAG?](docs/01-what-is-rag.md)** — the concept, the problem it solves, how embeddings work
2. **[Ingestion pipeline](docs/02-ingestion-pipeline.md)** — `ingest.py` explained line by line
3. **[Query pipeline](docs/03-query-pipeline.md)** — `main.py` explained line by line
4. **[Build your own](docs/04-build-your-own.md)** — how to adapt this for any website or domain

---

## Common errors

| Error | Cause | Fix |
|---|---|---|
| `Ingested 0 chunks` | HuggingFace model cold-start | Wait 30 s and re-run `ingest.py` |
| `502` on `/chat` | HF or Gemini API key issue | Check key validity and quotas |
| Empty responses, no sources | Nothing in Supabase | Run `select count(*) from documents;` to verify |
| `address already in use` | Old server process still running | `kill $(lsof -ti:8000)` |
| Gemini `404 model not found` | Model name changed | Update model string in `main.py` to latest `gemini-2.5-*` |
