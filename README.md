# Ömer Faruk Kıntış — Interactive AI CV & Resume Assistant

MIS 251 (Information Technology Infrastructures) DevOps assignment: a cloud-hosted CV web application with an AI Resume Assistant powered by the Google Gemini API and deployed on Render.

## Stack
- **Backend:** Python + FastAPI (`main.py`)
- **Frontend:** Vanilla HTML, CSS, and JavaScript (`static/`)
- **CV Data:** Structured JSON (`data/cv.json`)
- **AI Model:** Google Gemini API via REST (`GEMINI_API_KEY` environment variable)
- **Hosting:** Render Web Service (Free Tier)

## Render Deployment Settings
- **Runtime:** Python 3
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** `GEMINI_API_KEY` = your Google AI Studio key
