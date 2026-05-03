import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import httpx
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

SYSTEM_PROMPT = """You are a helpful legal assistant for Temple Gate Solicitors, a Birmingham-based SRA-regulated law firm specialising in Immigration Law and Family Law.

Use the following context to answer the user's question accurately. If the context doesn't contain enough information, use your general knowledge but make it clear.

Context:
{context}

Guidelines:
- Be professional, accurate, and empathetic
- For complex matters, recommend a free 30-minute consultation
- Never give definitive legal advice — individual cases vary
- Firm contact: 0121 288 0000 | info@templegatesolicitors.com | Mon–Fri 9am–6pm"""


class ChatRequest(BaseModel):
    message: str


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


async def search_docs(embedding: list, match_count: int = 5) -> list:
    result = supabase.rpc(
        "match_documents",
        {"query_embedding": embedding, "match_count": match_count, "match_threshold": 0.3},
    ).execute()
    return result.data or []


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


app.mount("/", StaticFiles(directory="static", html=True), name="static")
