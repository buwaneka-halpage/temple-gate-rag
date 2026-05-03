# Temple Gate RAG Chatbot

A lightweight retrieval-augmented generation (RAG) chatbot for Temple Gate Solicitors, a Birmingham-based immigration and family law firm. Built with FastAPI, Supabase (pgvector), HuggingFace embeddings, and Google Gemini.

## Architecture

```
Browser → FastAPI (/chat) → HuggingFace (embed query)
                          → Supabase pgvector (semantic search)
                          → Gemini 2.5 Flash (generate answer)
                          ← JSON { response, sources }
```

- **Embedding model**: `microsoft/harrier-oss-v1-0.6b` via HuggingFace Inference API (1024 dims)
- **Vector store**: Supabase free tier (PostgreSQL + pgvector)
- **LLM**: `gemini-2.5-flash` via Google AI OpenAI-compatible endpoint
- **Web content**: Scraped from `https://temple-gate-solicitors.vercel.app` (15 pages)

---

## Project Structure

```
temple-gate-rag/
├── main.py          # FastAPI server — /chat endpoint + static file serving
├── ingest.py        # Scraper + embedder — populates Supabase with site content
├── requirements.txt
├── .env             # Secret credentials (never commit)
├── .env.example     # Template for credentials
└── static/
    └── index.html   # Chat UI (navy/gold law firm theme)
```

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ | Tested on 3.12.3 |
| pip / venv | Standard library |
| Supabase account | Free tier is sufficient |
| HuggingFace account | Free — needs a Read token |
| Google AI Studio account | Free — needs an API key with Gemini access |

---

## First-Time Setup

### 1. Clone the repo

```bash
git clone <repo-url> temple-gate-rag
cd temple-gate-rag
```

### 2. Create a Python virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 3. Create a Supabase project

1. Go to [supabase.com](https://supabase.com) → New project
2. Choose a region close to your users (e.g. West Europe / London for UK clients)
3. Note down: **Project URL** and **service_role key** (Settings → API)

Run this SQL in the Supabase SQL Editor (Dashboard → SQL Editor):

```sql
-- Enable pgvector
create extension if not exists vector;

-- Documents table
create table if not exists documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb default '{}',
  embedding vector(1024)
);

-- Index for fast cosine similarity search
create index documents_embedding_idx
  on documents using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- Enable Row Level Security
alter table documents enable row level security;

create policy "service role full access" on documents
  using (true)
  with check (true);

-- Semantic search function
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

### 4. Get API keys

| Key | Where to get it |
|---|---|
| `SUPABASE_URL` | Supabase Dashboard → Settings → API → Project URL |
| `SUPABASE_KEY` | Supabase Dashboard → Settings → API → `service_role` secret |
| `HF_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → New token (Read) |
| `GEMINI_API_KEY` | [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) → Create API key |

### 5. Configure environment

```bash
cp .env.example .env
nano .env   # fill in the four keys above
```

`.env` format:
```
SUPABASE_URL=https://xxxxxxxxxxxx.supabase.co
SUPABASE_KEY=eyJhbGci...
GEMINI_API_KEY=AIza...
HF_TOKEN=hf_...
PORT=8000
```

### 6. Ingest the website content

```bash
python ingest.py
```

This scrapes the client website, chunks the text, embeds each chunk via HuggingFace, and stores it in Supabase. Takes ~2–3 minutes on first run (model cold-start). Re-run any time the website content changes — it clears and rebuilds the vector store.

### 7. Start the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` to use the chat UI.

---

## Deploying to a VPS (Production)

### Minimum specs

- 1 GB RAM, 1 vCPU (the app itself uses ~50 MB RAM)
- Ubuntu 22.04 or 24.04
- Python 3.10+
- Ports 80/443 open (nginx), port 8000 internal only

### Steps

**1. Copy the project to the VPS**

```bash
# From your local machine or dev VPS:
scp -r temple-gate-rag/ user@<vps-ip>:~/temple-gate-rag

# Or clone directly on the VPS if the repo is on GitHub:
git clone <repo-url> ~/temple-gate-rag
```

**2. Install dependencies on the VPS**

```bash
cd ~/temple-gate-rag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**3. Create the `.env` file** (same keys as above — do not copy `.env` over the network in plaintext; paste values manually)

**4. Run ingest on the VPS**

```bash
source venv/bin/activate
python ingest.py
```

**5. Run the server as a background service**

Create a systemd unit file:

```bash
sudo nano /etc/systemd/system/temple-gate.service
```

```ini
[Unit]
Description=Temple Gate RAG Chatbot
After=network.target

[Service]
User=<your-unix-user>
WorkingDirectory=/home/<your-unix-user>/temple-gate-rag
ExecStart=/home/<your-unix-user>/temple-gate-rag/venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=5
EnvironmentFile=/home/<your-unix-user>/temple-gate-rag/.env

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable temple-gate
sudo systemctl start temple-gate
sudo systemctl status temple-gate    # should show "active (running)"
```

**6. Configure nginx reverse proxy**

```bash
sudo nano /etc/nginx/sites-available/temple-gate
```

```nginx
server {
    listen 80;
    server_name your-domain.com;      # or the VPS IP

    client_max_body_size 10m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 120s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/temple-gate /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

**7. (Optional) Add HTTPS with Let's Encrypt**

```bash
sudo apt install certbot python3-certbot-nginx -y
sudo certbot --nginx -d your-domain.com
```

---

## Handing Off to a Client

When deploying for a new client or transferring ownership:

1. **Create fresh API keys** — the client should own all keys under their own accounts (Supabase, Google AI Studio, HuggingFace). Do not share your personal tokens.

2. **Create a new Supabase project** under the client's account and re-run the SQL schema above.

3. **Update the website URL** in `ingest.py`:
   ```python
   BASE_URL = "https://your-client-website.com"
   ```

4. **Update the system prompt** in `main.py` (`SYSTEM_PROMPT`) with the client's firm name, practice areas, contact details, and opening hours.

5. **Re-run `python ingest.py`** to populate the new Supabase project with the client's site content.

6. **Transfer the VPS** or provision a new one in the client's DigitalOcean (or other) account and follow the deployment steps above.

7. Hand over:
   - Git repository access
   - Supabase project credentials
   - VPS SSH access
   - DNS configuration (point domain to VPS IP)

---

## Re-ingesting Content

Run this any time the client updates their website:

```bash
source venv/bin/activate
python ingest.py
```

The script clears the existing vector store and rebuilds from scratch. It scrapes up to 15 pages by default — increase `max_pages` in `ingest.py` if the site grows.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `502 Bad Gateway` from `/chat` | Upstream API error (HF or Gemini) | Check API key validity and account credits |
| `Ingested 0 chunks` | HuggingFace model cold-start timeout | Wait 30s and re-run `ingest.py` |
| Empty responses with no sources | Vector search returning nothing | Check Supabase has rows: `select count(*) from documents;` |
| `address already in use` on port 8000 | Previous server still running | `kill $(lsof -ti:8000)` |
| Gemini `403 PERMISSION_DENIED` | Wrong API key or project lacks access | Regenerate key at aistudio.google.com |
| Gemini `404 model not found` | Model name changed/deprecated | Update model in `main.py` to latest `gemini-2.5-*` |
