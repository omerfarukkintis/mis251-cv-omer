import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cv.json"
STATIC_DIR = BASE_DIR / "static"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
PREFERRED_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemma-3-27b-it",
    "gemma-3-12b-it",
]

BAD_MODEL_KEYWORDS = (
    "image",
    "tts",
    "audio",
    "live",
    "embedding",
    "imagen",
    "veo",
    "aqa",
    "robotics",
    "computer-use",
    "deep-research",
)

RATE_LIMIT_WINDOW = 60.0
RATE_LIMIT_MAX = 25
_ip_hits: dict[str, deque[float]] = defaultdict(deque)
_cached_working_model: str | None = None

app = FastAPI(title="Ömer Faruk Kıntış - Interactive CV & Resume Assistant")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


def load_cv() -> dict[str, Any]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_system_instruction(cv: dict[str, Any]) -> str:
    cv_text = json.dumps(cv, ensure_ascii=False, indent=2)
    return (
        f"You are the official Resume Assistant for {cv.get('name', 'the candidate')}. "
        "Your job is to answer questions from recruiters, professors, and visitors accurately "
        "based ONLY on the structured CV JSON provided below.\n\n"
        "Rules:\n"
        "1. Only state facts supported by the CV data below. Do NOT invent employers, GPA, certifications, "
        "projects, or contact details that are not present.\n"
        "2. If asked about something not in the CV, politely say that this information is not listed in the CV.\n"
        "3. Reply in the same language as the user's question (English or Turkish).\n"
        "4. Keep answers clear, concise, and professional (use short paragraphs or bullet points when helpful).\n\n"
        f"CV DATA:\n{cv_text}"
    )


def check_rate_limit(client_ip: str) -> None:
    now = time.time()
    q = _ip_hits[client_ip]
    while q and now - q[0] > RATE_LIMIT_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute before asking another question.",
        )
    q.append(now)


async def call_openrouter(
    api_key: str, system_prompt: str, history: list[ChatTurn], message: str
) -> tuple[str, str]:
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history[-8:]:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": message})

    model_name = os.getenv("OPENROUTER_MODEL", "").strip() or "openrouter/free"
    async with httpx.AsyncClient(timeout=35.0) as client:
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model_name,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 600,
            },
        )

    if resp.status_code != 200:
        try:
            err = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            err = resp.text
        raise HTTPException(status_code=502, detail=f"OpenRouter error ({resp.status_code}): {err[:220]}")

    data = resp.json()
    reply = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    used = data.get("model", model_name)
    if not reply:
        raise HTTPException(status_code=502, detail="OpenRouter returned an empty response.")
    return reply, used


async def discover_models(client: httpx.AsyncClient, api_key: str) -> list[str]:
    try:
        resp = await client.get(
            f"{GEMINI_API_BASE}/models",
            headers={"x-goog-api-key": api_key},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return []
        models = resp.json().get("models", [])
        flash_models: list[str] = []
        gemma_models: list[str] = []
        other_gemini: list[str] = []
        for m in models:
            short_name = m.get("name", "").replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            lower = short_name.lower()
            if "generateContent" not in methods:
                continue
            if any(bad in lower for bad in BAD_MODEL_KEYWORDS):
                continue
            if "gemini" in lower and "flash" in lower:
                flash_models.append(short_name)
            elif "gemma" in lower and "it" in lower:
                gemma_models.append(short_name)
            elif "gemini" in lower:
                other_gemini.append(short_name)
        flash_models.sort(reverse=True)
        gemma_models.sort(reverse=True)
        other_gemini.sort(reverse=True)
        return flash_models + gemma_models + other_gemini
    except Exception:
        return []


def build_gemini_payload(
    model_name: str, system_prompt: str, history: list[ChatTurn], message: str
) -> dict[str, Any]:
    contents: list[dict[str, Any]] = []
    use_system_field = not model_name.lower().startswith("gemma")

    if use_system_field:
        for turn in history[-8:]:
            role = "user" if turn.role == "user" else "model"
            contents.append({"role": role, "parts": [{"text": turn.content}]})
        contents.append({"role": "user", "parts": [{"text": message}]})
        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
        }

    prefix = f"{system_prompt}\n\nUser question:\n"
    if history:
        for idx, turn in enumerate(history[-8:]):
            role = "user" if turn.role == "user" else "model"
            text = f"{prefix}{turn.content}" if idx == 0 and role == "user" else turn.content
            contents.append({"role": role, "parts": [{"text": text}]})
        contents.append({"role": "user", "parts": [{"text": message}]})
    else:
        contents.append({"role": "user", "parts": [{"text": f"{prefix}{message}"}]})

    return {
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
    }


async def call_gemini(
    api_key: str, system_prompt: str, history: list[ChatTurn], message: str
) -> tuple[str, str]:
    global _cached_working_model

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    model_queue: list[str] = []
    for m in [_cached_working_model, env_model, *PREFERRED_MODELS]:
        if m and m not in model_queue:
            model_queue.append(m)

    last_error = "Unable to reach Gemini API."
    tried: list[str] = []

    async with httpx.AsyncClient(timeout=25.0) as client:
        discovered = False
        idx = 0
        while idx < len(model_queue) and len(tried) < 12:
            model_name = model_queue[idx]
            idx += 1
            tried.append(model_name)

            payload = build_gemini_payload(model_name, system_prompt, history, message)
            url = f"{GEMINI_API_BASE}/models/{model_name}:generateContent"
            try:
                resp = await client.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                    },
                    json=payload,
                )
            except httpx.ReadTimeout:
                last_error = f"Timeout on {model_name}."
                continue
            except httpx.RequestError:
                last_error = f"Network error on {model_name}."
                continue

            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    reply_text = "".join(
                        p.get("text", "") for p in parts if isinstance(p, dict)
                    ).strip()
                    if reply_text:
                        _cached_working_model = model_name
                        return reply_text, model_name
                last_error = f"Empty response from {model_name}."
                continue

            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text

            if resp.status_code in (401, 403):
                raise HTTPException(
                    status_code=502,
                    detail=f"Gemini API key error ({resp.status_code}): {err_msg[:220]}",
                )

            if not discovered:
                discovered = True
                live_models = await discover_models(client, api_key)
                for lm in live_models:
                    if lm not in model_queue:
                        model_queue.append(lm)

            last_error = f"{model_name} ({resp.status_code}): {err_msg[:180]}"

    raise HTTPException(
        status_code=503,
        detail=f"No available free Gemini model responded. Tried {', '.join(tried[:5])}... Last error: {last_error}",
    )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/cv")
async def get_cv() -> JSONResponse:
    return JSONResponse(content=load_cv())


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> dict[str, str]:
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    cleaned_message = req.message.strip()
    if not cleaned_message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    cv = load_cv()
    system_prompt = build_system_instruction(cv)

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        reply, model_used = await call_openrouter(
            openrouter_key, system_prompt, req.history, cleaned_message
        )
        return {"reply": reply, "model": model_used}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Neither GEMINI_API_KEY nor OPENROUTER_API_KEY is configured on the server.",
        )

    reply, model_used = await call_gemini(api_key, system_prompt, req.history, cleaned_message)
    return {"reply": reply, "model": model_used}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

