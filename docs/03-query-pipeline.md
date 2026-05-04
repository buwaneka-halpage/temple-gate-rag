# The Query Pipeline — `main.py` walkthrough

This document walks through `main.py`. This is the live server — it handles every chat message from the browser.

---

## Overview

```
POST /chat  →  get_embedding()  →  search_docs()  →  call_gemini()  →  JSON response
```

Three async functions, one endpoint.

---

## The FastAPI app

```python
app = FastAPI()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
```

Both `app` and `supabase` are created once at module load and reused across all requests. Creating a Supabase client is lightweight, but you still don't want to do it on every request.

### Serving the frontend

```python
app.mount("/", StaticFiles(directory="static", html=True), name="static")
```

This line is at the **bottom** of the file — order matters in FastAPI. The `/chat` route is defined before this, so the API route takes priority. If this mount came first, FastAPI would try to serve `index.html` for every request including `/chat`.

`html=True` tells FastAPI to serve `index.html` for bare directory requests (i.e., visiting `/` returns `static/index.html`).

---

## The system prompt

```python
SYSTEM_PROMPT = """You are a helpful legal assistant for Temple Gate Solicitors...

Context:
{context}

Guidelines:
- Be professional, accurate, and empathetic
- For complex matters, recommend a free 30-minute consultation
- Never give definitive legal advice — individual cases vary
- Firm contact: 0121 288 000 | info@templegatesolicitors.com | Mon–Fri 9am–6pm"""
```

This is the key to grounding the LLM. The `{context}` placeholder gets filled in at request time with the retrieved chunks. Everything after it shapes tone and behaviour.

A good system prompt:
- Tells the LLM who it is and what domain it's in
- Explicitly places the retrieved context where the LLM will use it
- Sets guardrails (here: don't give definitive legal advice)
- Adds useful static information (contact details, opening hours)

---

## Step 1 — Embedding the question

```python
async def get_embedding(text: str) -> list:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://router.huggingface.co/hf-inference/models/microsoft/harrier-oss-v1-0.6b",
            headers={"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"},
            json={"inputs": text},
            timeout=30.0,
        )
        resp.raise_for_status()
        result = resp.json()
        return result[0] if isinstance(result[0], list) else result
```

This is the same logic as in `ingest.py`, but uses `httpx.AsyncClient` instead of `requests`. FastAPI is async — using `requests` (a blocking library) inside an async route handler would block the entire event loop. `httpx` is the async-native equivalent.

The model, URL, and response parsing are identical to ingestion. **This is intentional** — the query vector must live in the same embedding space as the stored vectors.

---

## Step 2 — Semantic search

```python
async def search_docs(embedding: list, match_count: int = 5) -> list:
    result = supabase.rpc(
        "match_documents",
        {"query_embedding": embedding, "match_count": match_count, "match_threshold": 0.3},
    ).execute()
    return result.data or []
```

`.rpc("match_documents", {...})` calls the PostgreSQL function we created during setup. The function runs this SQL internally:

```sql
select id, content, metadata,
       1 - (embedding <=> query_embedding) as similarity
from documents
where 1 - (embedding <=> query_embedding) >= match_threshold
order by embedding <=> query_embedding
limit match_count;
```

`<=>` is pgvector's cosine distance operator. `1 - cosine_distance = cosine_similarity`. We filter to chunks with similarity >= 0.3 and return the top 5.

The result is a list of dicts like:
```python
[
  {"id": 1, "content": "To apply for ILR you need...", "metadata": {"url": "https://..."}, "similarity": 0.82},
  ...
]
```

---

## Step 3 — Building the prompt

```python
context = "\n\n".join(d["content"] for d in docs) if docs else "No relevant documents found."

messages = [
    {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
    {"role": "user", "content": req.message},
]
```

We join all retrieved chunks into a single context string, separated by blank lines. Then we fill in the system prompt template and assemble the messages list.

This is the standard OpenAI/Gemini chat format:
- `system` — instructions and context (not shown to the user)
- `user` — what the user actually asked

If no relevant documents were found (all similarities below 0.3), we pass `"No relevant documents found."` as context. The LLM will fall back to its general knowledge and make clear it lacks specific context.

---

## Step 4 — Calling Gemini

```python
async def call_gemini(messages: list) -> str:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('GEMINI_API_KEY')}"},
            json={"model": "gemini-2.5-flash", "messages": messages, "max_tokens": 1000},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
```

Google provides an **OpenAI-compatible endpoint** for Gemini, which means the request/response format is exactly the same as the OpenAI Chat API. The only differences are the base URL and the API key header.

`max_tokens: 1000` caps the response length. Increase this if you want longer answers, but longer responses also cost more and take more time.

The 60-second timeout is generous because Gemini can occasionally take time on longer responses.

---

## The `/chat` endpoint

```python
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        embedding = await get_embedding(req.message)
        docs = await search_docs(embedding)
        context = "\n\n".join(d["content"] for d in docs) if docs else "No relevant documents found."

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
            {"role": "user", "content": req.message},
        ]

        response = await call_gemini(messages)
        sources = list({d["metadata"].get("url", "") for d in docs if d["metadata"].get("url")})

        return {"response": response, "sources": sources}
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Upstream error: {e.response.status_code}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### The sources deduplication

```python
sources = list({d["metadata"].get("url", "") for d in docs if d["metadata"].get("url")})
```

This is a **set comprehension** — curly braces `{}` create a set, which automatically removes duplicates. Multiple chunks from the same page would all have the same URL, so without this you'd show the same link three times. Converting back to `list` makes it JSON-serialisable.

### Error handling

`httpx.HTTPStatusError` is raised by `resp.raise_for_status()` when the upstream API (HuggingFace or Gemini) returns a 4xx or 5xx status. We catch it specifically and return 502 (Bad Gateway) to tell the client the problem is upstream, not in our code.

The broad `except Exception` catches anything else (network timeout, unexpected JSON shape, etc.) and returns 500.

---

## The request model

```python
class ChatRequest(BaseModel):
    message: str
```

FastAPI uses Pydantic models for request validation. If the client sends a request without a `message` field, FastAPI automatically returns a 422 Unprocessable Entity error — no manual validation code needed.

---

## The complete request lifecycle

```
Browser  POST /chat  {"message": "What is ILR?"}
    │
    ▼  FastAPI validates request against ChatRequest
    │
    ▼  get_embedding("What is ILR?")
    │   └─ HuggingFace API → [0.23, -0.41, ...] (1024 floats)
    │
    ▼  search_docs([0.23, -0.41, ...])
    │   └─ Supabase RPC → 5 matching chunks with similarity scores
    │
    ▼  build messages (system prompt + context + user message)
    │
    ▼  call_gemini(messages)
    │   └─ Gemini API → "Indefinite Leave to Remain (ILR) is..."
    │
    ▼  deduplicate source URLs
    │
    ▼  return {"response": "...", "sources": ["https://..."]}
    │
Browser renders the response and clickable source links
```

---

## Next

Read [04-build-your-own.md](04-build-your-own.md) to learn how to adapt this project for any website or domain.
