# What is RAG?

## The problem with plain LLMs

A large language model like Gemini or GPT has a lot of general knowledge baked in during training, but it has no idea what is on your company's website, your internal documents, or any information published after its training cutoff.

If you ask a plain LLM "What services does Temple Gate Solicitors offer?", it might hallucinate an answer, say it doesn't know, or give you irrelevant generic legal information. None of those are useful.

You could try putting all your content directly into the prompt ("here are all our web pages, now answer the question"), but LLMs have a context limit and sending thousands of words on every single request is slow and expensive.

---

## The RAG solution

**Retrieval-Augmented Generation (RAG)** solves this by splitting the problem into two steps:

1. **Retrieve** — find the specific pieces of your content that are relevant to the user's question
2. **Generate** — pass only those pieces to the LLM as context, then ask it to answer

Instead of dumping everything into the prompt, you fetch just the few paragraphs that actually matter. The LLM gets focused, relevant context and gives a much better answer.

```
Without RAG:  User question → LLM (no context) → hallucinated or generic answer

With RAG:     User question → search your docs → relevant chunks
                                                       │
                                                       ▼
                                              LLM (with context) → grounded answer
```

---

## How does "retrieval" work? — Embeddings

The clever part is how you find relevant content. You can't just search for keywords — the user might ask "how do I move to the UK?" and your document says "Skilled Worker Visa application process", with no word overlap at all.

The solution is **semantic search** using embeddings.

### What is an embedding?

An embedding is a list of numbers (a vector) that represents the *meaning* of a piece of text. Similar-meaning texts get similar vectors. You can measure the distance between two vectors to determine how semantically related they are.

For example:
- "immigration visa application" → `[0.12, -0.45, 0.88, ...]`
- "how to move to the UK" → `[0.11, -0.43, 0.85, ...]` ← very close!
- "chocolate cake recipe" → `[0.91, 0.22, -0.67, ...]` ← far away

The embedding model we use (`microsoft/harrier-oss-v1-0.6b`) produces **1024-dimensional vectors** — each piece of text becomes a list of 1024 numbers.

### Cosine similarity

To find relevant chunks, we compute the **cosine similarity** between the query embedding and every stored embedding. Cosine similarity gives a score between -1 and 1, where 1 means identical direction (very similar meaning) and 0 means unrelated.

```
similarity = cos(angle between two vectors)
           = (A · B) / (|A| × |B|)
```

In practice, scores above ~0.3 indicate relevant content. This project uses 0.3 as the threshold.

---

## The two pipelines

RAG has two distinct phases. It helps to think of them separately.

### Pipeline 1: Ingestion (run once)

This is the setup phase. You run it once (or whenever your content changes).

```
Website pages
    │
    ▼  scrape
Raw text
    │
    ▼  chunk (split into ~800-word pieces)
Text chunks
    │
    ▼  embed (call HuggingFace API for each chunk)
Vectors (lists of 1024 numbers)
    │
    ▼  store
Supabase database (content + vector for each chunk)
```

Why chunk instead of storing the whole page? Because:
- Embeddings work best on focused, short texts
- You want to retrieve just the relevant paragraph, not the whole page
- Smaller chunks give the LLM cleaner context

### Pipeline 2: Query (every chat message)

This runs every time a user sends a message.

```
User question: "What documents do I need for ILR?"
    │
    ▼  embed (same model as ingestion)
Query vector: [0.23, -0.41, 0.77, ...]
    │
    ▼  cosine similarity search in Supabase
Top 5 matching chunks from the database
    │
    ▼  assemble context
"To apply for Indefinite Leave to Remain you will need..."
    │
    ▼  LLM prompt
System: "Answer using this context: {chunks}"
User:   "What documents do I need for ILR?"
    │
    ▼
Final answer with source URLs
```

---

## Key insight: same model for ingestion and query

This is important. You **must** use the same embedding model when you ingest your content and when you embed the user's query. If you switch models, all your stored vectors become incompatible with new query vectors and search will return garbage.

In this project, `microsoft/harrier-oss-v1-0.6b` is used in both `ingest.py` and `main.py`.

---

## Why pgvector instead of a dedicated vector database?

Dedicated vector databases (Pinecone, Weaviate, Qdrant) exist, but for most projects you don't need them. Supabase's `pgvector` extension adds vector similarity search to regular PostgreSQL. This means:

- You already know SQL
- Your content and metadata live in the same place
- The free tier is enough for most small-to-medium sites
- You can join vector search results with other tables if needed

The tradeoff: at massive scale (tens of millions of vectors) dedicated vector databases are faster. For a law firm website with a few hundred chunks, pgvector is more than sufficient.

---

## Next

Read [02-ingestion-pipeline.md](02-ingestion-pipeline.md) to see how `ingest.py` implements Pipeline 1.
